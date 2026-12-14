"""Soft-NRRS calibration, NRRD training, and evaluation."""

from __future__ import annotations

import csv
import json
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.nn import functional as F

from de_resnet import de_wide_resnet50_2
from fun import CosineLoss
from model import StochasticNormalityBottleneckStudent
from orthopedic import IMAGENET_MEAN, IMAGENET_STD, PREPROCESSING_MODE
from orthopedic.checkpointing import load_model_weights, save_model_weights
from orthopedic.datasets import OrthopedicManifestDataset, build_orthopedic_dataloader
from orthopedic.manifest import (
    build_manifest,
    load_manifest,
    resolve_manifest_image_path,
    save_manifest_bundle,
    validate_manifest,
)
from orthopedic.metrics import aggregate_study_scores, compute_graz_metrics, compute_mura_metrics
from orthopedic.transforms import read_orthopedic_grayscale
from resnet import wide_resnet50_2


IMAGE_FIELDS = (
    "image_path",
    "patient_id",
    "study_id",
    "image_id",
    "body_part",
    "label",
    "anomaly_score",
    "source_split",
    "dataset",
    "split_mode",
    "pathology_types",
    "has_bbox",
)
STUDY_FIELDS = (
    "study_id",
    "patient_id",
    "body_part",
    "label",
    "num_views",
    "view_count",
    "aggregation",
    "study_score",
    "image_ids",
    "image_paths",
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_anomaly_map(
    outputs: Sequence[torch.Tensor],
    inputs: Sequence[torch.Tensor],
    height: int,
    width: int,
) -> torch.Tensor:
    maps = []
    for output, teacher in zip(outputs[:3], inputs[:3]):
        anomaly = 1 - F.cosine_similarity(output, teacher)
        maps.append(
            F.interpolate(
                anomaly.unsqueeze(1),
                size=(height, width),
                mode="bilinear",
                align_corners=True,
            )
        )
    return sum(maps) / len(maps)


def _image_scores_from_map(anomaly_map: torch.Tensor) -> list[float]:
    scores = []
    for anomaly in anomaly_map.squeeze(1).detach().cpu().numpy():
        score = float(np.max(gaussian_filter(anomaly, sigma=4)))
        if not np.isfinite(score):
            raise ValueError("Anomaly score contains NaN/Inf")
        scores.append(score)
    return scores


def _device(requested: str = "auto", gpu: int = 0) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if torch.cuda.is_available():
        if gpu >= torch.cuda.device_count():
            raise ValueError(f"GPU {gpu} is unavailable")
        return torch.device(f"cuda:{gpu}")
    return torch.device("cpu")


def _create_models(
    device: torch.device,
    num_prototypes: int,
    prototype_momentum: float,
    latent_mask_min_ratio: float,
    latent_mask_max_ratio: float,
    prototype_extrapolation_min: float,
    prototype_extrapolation_max: float,
    pgld_mode: str = "prototype",
) -> tuple[torch.nn.Module, torch.nn.Module]:
    encoder, _ = wide_resnet50_2(pretrained=True)
    encoder = encoder.to(device).eval()
    encoder.requires_grad_(False)
    decoder = StochasticNormalityBottleneckStudent(
        de_wide_resnet50_2(pretrained=False),
        num_prototypes=num_prototypes,
        prototype_momentum=prototype_momentum,
        latent_mask_min_ratio=latent_mask_min_ratio,
        latent_mask_max_ratio=latent_mask_max_ratio,
        prototype_extrapolation_min=prototype_extrapolation_min,
        prototype_extrapolation_max=prototype_extrapolation_max,
        pgld_mode=pgld_mode,
    ).to(device)
    return encoder, decoder


def _forward_train_loss(
    batch: Mapping[str, Any],
    *,
    encoder: torch.nn.Module,
    decoder: torch.nn.Module,
    device: torch.device,
    kl_beta: float,
    denoise_loss_weight: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    if torch.any(batch["label"] != 0):
        raise ValueError("Training batch contains abnormal labels")
    normal = batch["image"].to(device)
    with torch.no_grad():
        clean_features = encoder(normal)
    (
        student_features,
        denoising_features,
        mu,
        logvar,
        _,
        _,
        _,
        _,
        normalized_tokens,
        assignment,
        _,
    ) = decoder(clean_features[:3])
    cosine = CosineLoss()
    kd_loss = sum(cosine(student_features[index], clean_features[index]) for index in range(3))
    kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    if denoising_features is None:
        denoise_loss = kd_loss.new_zeros(())
        total_loss = kd_loss + kl_beta * kl_loss
    else:
        denoise_loss = sum(
            cosine(denoising_features[index], clean_features[index]) for index in range(3)
        )
        total_loss = (
            kd_loss
            + kl_beta * kl_loss
            + denoise_loss_weight * denoise_loss
        )
    return (
        total_loss,
        kd_loss,
        kl_loss,
        denoise_loss,
        normalized_tokens,
        assignment,
    )


def _score_loader(
    loader: torch.utils.data.DataLoader,
    *,
    encoder: torch.nn.Module,
    decoder: torch.nn.Module,
    device: torch.device,
) -> list[dict[str, Any]]:
    decoder.eval()
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in loader:
            data = batch["image"].to(device)
            _, _, height, width = data.shape
            teacher = encoder(data)
            student, _, _ = decoder(teacher[:3])
            scores = _image_scores_from_map(build_anomaly_map(student, teacher, height, width))
            for label, metadata, score in zip(batch["label"].tolist(), batch["metadata"], scores):
                pathology_types = list(metadata.get("pathology_types") or [])
                rows.append(
                    {
                        "image_path": metadata["image_path"],
                        "patient_id": metadata["patient_id"],
                        "study_id": metadata["study_id"],
                        "image_id": metadata["image_id"],
                        "body_part": metadata["body_part"],
                        "label": int(label),
                        "anomaly_score": score,
                        "source_split": metadata["source_split"],
                        "dataset": metadata["dataset"],
                        "split_mode": loader.dataset.split_mode,
                        "pathology_types": json.dumps(pathology_types, ensure_ascii=False)
                        if pathology_types
                        else "",
                        "pathology_types_list": pathology_types,
                        "has_bbox": metadata.get("has_bbox", ""),
                    }
                )
    return rows


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _run_dir(args: Any, manifest: Mapping[str, Any]) -> Path:
    if args.output_dir:
        return Path(args.output_dir).expanduser().resolve()
    return (
        Path(args.output_root).expanduser().resolve()
        / manifest["split_mode"]
        / f"seed_{int(args.seed)}"
    )


def _copy_split_files(manifest_path: Path, manifest: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "split_manifest.json"
    if manifest_path.resolve() != target.resolve():
        shutil.copy2(manifest_path, target)
    _write_json(output_dir / "split_statistics.json", manifest["statistics"])


def _used_config(args: Any, manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "dataset": manifest["dataset"],
        "split_mode": manifest["split_mode"],
        "manifest": str(Path(args.split_json).expanduser().resolve()),
        "data_root": str(Path(args.data_root).expanduser().resolve()),
        "input_size": int(args.img_size),
        "normalization_mean": list(IMAGENET_MEAN),
        "normalization_std": list(IMAGENET_STD),
        "preprocessing_mode": PREPROCESSING_MODE,
        "batch_size": int(args.batch_size),
        "epochs": int(args.epochs),
        "proj_lr": float(args.proj_lr),
        "distill_lr": float(args.distill_lr),
        "kl_beta": float(args.kl_beta),
        "num_prototypes": int(args.num_prototypes),
        "prototype_momentum": float(args.prototype_momentum),
        "denoise_loss_weight": float(args.denoise_loss_weight),
        "latent_mask_min_ratio": float(args.latent_mask_min_ratio),
        "latent_mask_max_ratio": float(args.latent_mask_max_ratio),
        "prototype_extrapolation_min": float(args.prototype_extrapolation_min),
        "prototype_extrapolation_max": float(args.prototype_extrapolation_max),
        "pgld_mode": str(getattr(args, "pgld_mode", "prototype")),
        "seed": int(args.seed),
        "device": args.device,
        "gpu": int(args.gpu),
        "checkpoint_selection": "last_epoch",
        "aggregation": "mean" if manifest["dataset"] == "mura" else None,
        "use_nrrs": bool(args.use_nrrs),
        "nrrs_stats_path": args.nrrs_stats_path,
        "nrrs_eps": float(args.nrrs_eps),
        "nrrs_gamma": float(args.nrrs_gamma),
    }


def _load_and_validate(args: Any) -> tuple[Path, dict[str, Any]]:
    manifest_path = Path(args.split_json).expanduser().resolve()
    manifest = load_manifest(manifest_path)
    if manifest["split_mode"] != args.dataset:
        raise ValueError(
            f"dataset={args.dataset} does not match manifest={manifest['split_mode']}"
        )
    validate_manifest(
        manifest,
        args.data_root,
        strict=True,
        verify_source_files=not args.skip_source_fingerprint,
    )
    return manifest_path, manifest


def _nrrs_stats_path(args: Any, output_dir: Path) -> Path:
    if args.nrrs_stats_path:
        return Path(args.nrrs_stats_path).expanduser().resolve()
    return output_dir / "nrrs_stats.pt"


def _load_nrrs_stats(
    path: str | Path,
    *,
    manifest: Mapping[str, Any],
    expected_eps: float,
) -> dict[str, Any]:
    stats_path = Path(path).expanduser().resolve()
    try:
        stats = torch.load(stats_path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch < 2.6
        stats = torch.load(stats_path, map_location="cpu")
    required = {"reference_mean", "reference_std", "num_images", "eps"}
    if not isinstance(stats, dict) or not required.issubset(stats):
        raise ValueError(f"Invalid NRRS statistics file: {stats_path}")
    reference_mean = float(stats["reference_mean"])
    reference_std = float(stats["reference_std"])
    eps = float(stats["eps"])
    if not np.isfinite(reference_mean) or not 0.0 <= reference_mean <= 1.0:
        raise ValueError(f"Invalid NRRS reference_mean: {reference_mean}")
    if not np.isfinite(reference_std) or reference_std <= 0.0:
        raise ValueError(f"Invalid NRRS reference_std: {reference_std}")
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"Invalid NRRS epsilon: {eps}")
    if not np.isclose(eps, float(expected_eps), rtol=0.0, atol=0.0):
        raise ValueError(f"NRRS stats epsilon={eps} does not match configured {expected_eps}")
    if int(stats["num_images"]) <= 0:
        raise ValueError("NRRS num_images must be positive")
    if stats.get("split_mode") not in {None, manifest["split_mode"]}:
        raise ValueError(
            f"NRRS stats split_mode={stats.get('split_mode')} does not match "
            f"manifest={manifest['split_mode']}"
        )
    return stats


def _nrrs_for_run(args: Any, manifest: Mapping[str, Any]) -> dict[str, Any] | None:
    if not args.use_nrrs:
        return None
    stats_path = Path(args.nrrs_stats_path).expanduser().resolve()
    stats = _load_nrrs_stats(
        stats_path,
        manifest=manifest,
        expected_eps=args.nrrs_eps,
    )
    print("Soft-NRRS enabled")
    print(f"nrrs_gamma: {float(args.nrrs_gamma):g}")
    print(f"reference_mean: {float(stats['reference_mean']):.10g}")
    print(f"reference_std: {float(stats['reference_std']):.10g}")
    print(f"eps: {float(stats['eps']):g}")
    print(f"stats_path: {stats_path}")
    print(f"prototype_momentum: {float(args.prototype_momentum):g}")
    return stats


def compute_nrrs_reference(
    manifest: Mapping[str, Any],
    data_root: str | Path,
    *,
    eps: float,
) -> dict[str, Any]:
    """Average per-image mean/std over the normal training split with equal weights."""
    mean_sum = 0.0
    std_sum = 0.0
    num_images = 0
    for record in manifest["train"]:
        if int(record["label"]) != 0:
            raise ValueError("NRRS calibration received an abnormal training image")
        path = resolve_manifest_image_path(record, data_root, must_exist=True)
        grayscale, _ = read_orthopedic_grayscale(path, str(manifest["dataset"]))
        mean_sum += float(np.mean(grayscale, dtype=np.float64))
        std_sum += float(np.std(grayscale, dtype=np.float64))
        num_images += 1
    if num_images == 0:
        raise ValueError("NRRS calibration received no normal training images")
    reference_mean = mean_sum / num_images
    reference_std = std_sum / num_images
    if not np.isfinite(reference_mean) or not np.isfinite(reference_std):
        raise ValueError("NRRS calibration produced non-finite statistics")
    if reference_std <= 0.0:
        raise ValueError("NRRS calibration produced a non-positive reference std")
    return {
        "reference_mean": float(reference_mean),
        "reference_std": float(reference_std),
        "num_images": num_images,
        "eps": float(eps),
        "dataset": manifest["dataset"],
        "split_mode": manifest["split_mode"],
        "body_parts": sorted({str(record["body_part"]) for record in manifest["train"]}),
        "aggregation": "equal_mean_of_per_image_statistics",
    }


def nrrs_calibrate(args: Any) -> Path:
    set_all_seeds(args.seed)
    manifest_path, manifest = _load_and_validate(args)
    output_dir = _run_dir(args, manifest)
    _copy_split_files(manifest_path, manifest, output_dir)
    stats = compute_nrrs_reference(manifest, args.data_root, eps=args.nrrs_eps)
    stats_path = _nrrs_stats_path(args, output_dir)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stats, stats_path)

    print("NRRS reference statistics completed")
    print(f"dataset: {manifest['split_mode']}")
    print(f"number of normal training images: {stats['num_images']}")
    print(f"reference_mean: {stats['reference_mean']:.10g}")
    print(f"reference_std: {stats['reference_std']:.10g}")
    print(f"stats saved to: {stats_path}")
    return stats_path


def prepare(args: Any) -> Path:
    output = (
        Path(args.split_json).expanduser().resolve()
        if args.split_json
        else Path(__file__).resolve().parents[1]
        / "splits"
        / "orthopedic"
        / args.dataset
        / "split_manifest.json"
    )
    manifest = build_manifest(args.dataset, args.data_root, split_seed=args.split_seed)
    manifest_path, statistics_path = save_manifest_bundle(manifest, output)
    print(f"Saved manifest: {manifest_path}")
    print(f"Saved statistics: {statistics_path}")
    return manifest_path


def check(args: Any) -> dict[str, Any]:
    manifest_path, _ = _load_and_validate(args)
    report = {"ok": True}
    print(f"Manifest validation PASS: {manifest_path}")
    return report


def _evaluate(
    loader: torch.utils.data.DataLoader,
    manifest: Mapping[str, Any],
    *,
    encoder: torch.nn.Module,
    decoder: torch.nn.Module,
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    image_rows = _score_loader(
        loader,
        encoder=encoder,
        decoder=decoder,
        device=device,
    )
    if len(image_rows) != len(loader.dataset):
        raise ValueError("Evaluation did not score every test image")
    if manifest["dataset"] == "mura":
        study_rows = aggregate_study_scores(image_rows, aggregation="mean")
        metric_values = compute_mura_metrics(
            image_rows, study_rows, split_mode=manifest["split_mode"]
        )
    else:
        study_rows = []
        metric_values = compute_graz_metrics(image_rows)
    return image_rows, study_rows, metric_values


def _metrics_document(
    manifest: Mapping[str, Any], metric_values: Mapping[str, Any], epoch: int | None
) -> dict[str, Any]:
    return {
        "dataset": manifest["dataset"],
        "split_mode": manifest["split_mode"],
        "checkpoint_selection": "last_epoch",
        "checkpoint_epoch": epoch,
        "aggregation": "mean" if manifest["dataset"] == "mura" else None,
        **metric_values,
    }


def _write_evaluation(
    output_dir: Path,
    image_rows: Sequence[Mapping[str, Any]],
    study_rows: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, Any],
) -> None:
    _write_csv(output_dir / "image_scores.csv", image_rows, IMAGE_FIELDS)
    if study_rows:
        _write_csv(output_dir / "study_scores.csv", study_rows, STUDY_FIELDS)
    _write_json(output_dir / "metrics.json", metrics)


def train(args: Any) -> Path:
    set_all_seeds(args.seed)
    manifest_path, manifest = _load_and_validate(args)
    output_dir = _run_dir(args, manifest)
    _copy_split_files(manifest_path, manifest, output_dir)
    config = _used_config(args, manifest)
    _write_json(output_dir / "used_config.json", config)
    nrrs_stats = _nrrs_for_run(args, manifest)

    train_dataset = OrthopedicManifestDataset(
        manifest_path,
        args.data_root,
        "train",
        img_size=args.img_size,
        nrrs_stats=nrrs_stats,
        nrrs_gamma=args.nrrs_gamma,
    )
    train_loader = build_orthopedic_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    device = _device(args.device, args.gpu)
    encoder, decoder = _create_models(
        device,
        num_prototypes=args.num_prototypes,
        prototype_momentum=args.prototype_momentum,
        latent_mask_min_ratio=args.latent_mask_min_ratio,
        latent_mask_max_ratio=args.latent_mask_max_ratio,
        prototype_extrapolation_min=args.prototype_extrapolation_min,
        prototype_extrapolation_max=args.prototype_extrapolation_max,
        pgld_mode=getattr(args, "pgld_mode", "prototype"),
    )
    optimizer_distill = torch.optim.Adam(decoder.parameters(), lr=args.distill_lr, betas=(0.5, 0.999))

    with (output_dir / "training.log").open("w", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            decoder.train()
            total_loss = 0.0
            total_kd_loss = 0.0
            total_kl_loss = 0.0
            total_denoise_loss = 0.0
            samples = 0
            started = time.time()
            for batch in train_loader:
                optimizer_distill.zero_grad()
                (
                    loss,
                    kd_loss,
                    kl_loss,
                    denoise_loss,
                    normalized_tokens,
                    assignment,
                ) = _forward_train_loss(
                    batch,
                    encoder=encoder,
                    decoder=decoder,
                    device=device,
                    kl_beta=args.kl_beta,
                    denoise_loss_weight=args.denoise_loss_weight,
                )
                loss.backward()
                optimizer_distill.step()
                if normalized_tokens is not None and assignment is not None:
                    decoder.prototype_memory.update(normalized_tokens, assignment)
                count = int(batch["image"].shape[0])
                total_loss += loss.item() * count
                total_kd_loss += kd_loss.item() * count
                total_kl_loss += kl_loss.item() * count
                total_denoise_loss += denoise_loss.item() * count
                samples += count
            record = {
                "epoch": epoch,
                "total_loss": float(total_loss / samples),
                "kd_loss": float(total_kd_loss / samples),
                "kl_loss": float(total_kl_loss / samples),
                "denoise_loss": float(total_denoise_loss / samples),
                "elapsed_seconds": time.time() - started,
            }
            print(json.dumps(record, ensure_ascii=False))
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()

    final_path = save_model_weights(
        output_dir / "checkpoint_epoch.pth",
        decoder=decoder,
        epoch=int(args.epochs),
    )

    test_dataset = OrthopedicManifestDataset(
        manifest_path,
        args.data_root,
        "test",
        img_size=args.img_size,
        nrrs_stats=nrrs_stats,
        nrrs_gamma=args.nrrs_gamma,
    )
    test_loader = build_orthopedic_dataloader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    image_rows, study_rows, metric_values = _evaluate(
        test_loader,
        manifest,
        encoder=encoder,
        decoder=decoder,
        device=device,
    )
    metrics = _metrics_document(manifest, metric_values, int(args.epochs))
    _write_evaluation(output_dir, image_rows, study_rows, metrics)
    print(f"Training complete. Final checkpoint: {final_path}")
    return final_path


def _epoch_from_checkpoint(path: Path) -> int | None:
    match = re.search(r"checkpoint_epoch_(\d+)", path.stem)
    return int(match.group(1)) if match else None


def test(args: Any) -> dict[str, Any]:
    set_all_seeds(args.seed)
    manifest_path, manifest = _load_and_validate(args)
    output_dir = _run_dir(args, manifest)
    _copy_split_files(manifest_path, manifest, output_dir)
    config = _used_config(args, manifest)
    config["checkpoint"] = str(Path(args.checkpoint_dir).expanduser().resolve())
    _write_json(output_dir / "used_config.json", config)
    nrrs_stats = _nrrs_for_run(args, manifest)

    dataset = OrthopedicManifestDataset(
        manifest_path,
        args.data_root,
        "test",
        img_size=args.img_size,
        nrrs_stats=nrrs_stats,
        nrrs_gamma=args.nrrs_gamma,
    )
    loader = build_orthopedic_dataloader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    device = _device(args.device, args.gpu)
    encoder, decoder = _create_models(
        device,
        num_prototypes=args.num_prototypes,
        prototype_momentum=args.prototype_momentum,
        latent_mask_min_ratio=args.latent_mask_min_ratio,
        latent_mask_max_ratio=args.latent_mask_max_ratio,
        prototype_extrapolation_min=args.prototype_extrapolation_min,
        prototype_extrapolation_max=args.prototype_extrapolation_max,
        pgld_mode=getattr(args, "pgld_mode", "prototype"),
    )
    checkpoint = Path(args.checkpoint_dir).expanduser().resolve()
    weights = load_model_weights(
        checkpoint,
        decoder=decoder,
        map_location=device,
    )
    image_rows, study_rows, metric_values = _evaluate(
        loader,
        manifest,
        encoder=encoder,
        decoder=decoder,
        device=device,
    )
    checkpoint_epoch = (
        int(weights["epoch"])
        if weights.get("epoch") is not None
        else _epoch_from_checkpoint(checkpoint)
    )
    metrics = _metrics_document(manifest, metric_values, checkpoint_epoch)
    _write_evaluation(output_dir, image_rows, study_rows, metrics)
    print(f"Saved evaluation results: {output_dir}")
    return metrics


def run_from_namespace(args: Any) -> Any:
    if args.phase == "prepare":
        return prepare(args)
    if args.phase == "check":
        return check(args)
    if args.phase == "train":
        return train(args)
    if args.phase == "nrrs_calibrate":
        return nrrs_calibrate(args)
    if args.phase == "test":
        return test(args)
    raise ValueError(f"Unsupported phase: {args.phase}")
