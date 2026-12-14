from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate_graz_localization import (
    evaluate_localization_map,
    rasterize_boxes,
    restore_anomaly_map,
    summarize_by_projection,
)
from model import PGLD_MODES, StochasticNormalityBottleneckStudent
from orthopedic import ORTHOPEDIC_MODES, PREPROCESSING_MODE, SCHEMA_VERSION
from orthopedic.checkpointing import load_model_weights, save_model_weights
from orthopedic.datasets import OrthopedicManifestDataset
from orthopedic.manifest import (
    ManifestValidationError,
    compute_statistics,
    manifest_fingerprint,
    validate_manifest,
)
from orthopedic.metrics import (
    aggregate_study_scores,
    compute_binary_metrics,
    compute_mura_metrics,
)
from orthopedic.runner import (
    _load_nrrs_stats,
    build_anomaly_map,
    compute_nrrs_reference,
    test as run_test,
    train as run_train,
)
from orthopedic.transforms import apply_nrrs, preprocess_orthopedic_image
from run import parse_args


class _TinyTeacher(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        b = x.shape[0]
        base = x.mean(dim=(1, 2, 3), keepdim=True)
        return [
            base.expand(b, 256, 32, 32).clone(),
            base.expand(b, 512, 16, 16).clone(),
            base.expand(b, 1024, 8, 8).clone(),
        ]


class _TinyReverseDecoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj1 = torch.nn.Conv2d(2048, 256, kernel_size=1)
        self.proj2 = torch.nn.Conv2d(2048, 512, kernel_size=1)
        self.proj3 = torch.nn.Conv2d(2048, 1024, kernel_size=1)

    def forward(self, z: torch.Tensor) -> list[torch.Tensor]:
        return [
            F.interpolate(self.proj1(z), size=(32, 32), mode="bilinear", align_corners=False),
            F.interpolate(self.proj2(z), size=(16, 16), mode="bilinear", align_corners=False),
            F.interpolate(self.proj3(z), size=(8, 8), mode="bilinear", align_corners=False),
        ]


class OrthopedicSupportTests(unittest.TestCase):
    def test_only_three_modes_are_registered(self) -> None:
        self.assertEqual(
            ORTHOPEDIC_MODES,
            ("grazpedwri_ra", "mura_all_uad", "mura_wrist_uad"),
        )

    def test_config_cli_and_invalid_dataset(self) -> None:
        args = parse_args(
            [
                "--phase",
                "check",
                "--config",
                str(PROJECT_ROOT / "configs" / "mura_wrist_uad.json"),
                "--data_root",
                "unused",
            ]
        )
        self.assertEqual(args.phase, "check")
        self.assertEqual(args.dataset, "mura_wrist_uad")
        self.assertTrue(args.use_nrrs)
        self.assertEqual(args.nrrs_eps, 1e-6)
        self.assertEqual(args.nrrs_gamma, 0.45)
        self.assertEqual(args.pgld_mode, "prototype")
        self.assertEqual(args.prototype_momentum, 0.99)
        for mode in ("mmrp", "clar", "none"):
            ablation_args = parse_args(
                [
                    "--phase",
                    "check",
                    "--config",
                    str(PROJECT_ROOT / "configs" / "mura_wrist_uad.json"),
                    "--data_root",
                    "unused",
                    "--pgld_mode",
                    mode,
                ]
            )
            self.assertEqual(ablation_args.pgld_mode, mode)
        with self.assertRaises(SystemExit):
            parse_args(
                [
                    "--phase",
                    "check",
                    "--dataset",
                    "unsupported_mode",
                    "--data_root",
                    "unused",
                ]
            )

    def test_graz_uint16_transform_preserves_grayscale_detail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.png"
            raw = np.linspace(0, 65535, 32 * 48, dtype=np.uint16).reshape(32, 48)
            Image.fromarray(raw, mode="I;16").save(path)
            output = preprocess_orthopedic_image(path, "grazpedwri_dx", output_size=64)
            source = output["cutpaste_source"][:, :, 0]
            self.assertEqual(output["image"].shape, (3, 64, 64))
            self.assertEqual(output["cutpaste_source"].shape, (64, 64, 3))
            self.assertEqual(output["image"].dtype, torch.float32)
            self.assertGreater(torch.unique(source).numel(), 100)
            self.assertGreaterEqual(float(source.min()), 0.0)
            self.assertLessEqual(float(source.max()), 1.0)
            self.assertEqual(output["geometry"]["clipped_pixel_count"], 0)

    def test_mura_rgb_transform_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.png"
            raw = np.zeros((21, 37, 3), dtype=np.uint8)
            raw[:, :, 0] = 10
            raw[:, :, 1] = 80
            raw[:, :, 2] = 200
            Image.fromarray(raw, mode="RGB").save(path)
            first = preprocess_orthopedic_image(path, "mura", output_size=32)
            second = preprocess_orthopedic_image(path, "mura", output_size=32)
            self.assertTrue(torch.equal(first["image"], second["image"]))
            self.assertEqual(first["geometry"], second["geometry"])

    def test_nrrs_formula_range_and_pre_letterbox_statistics(self) -> None:
        raw = np.linspace(0.1, 0.9, 15 * 27, dtype=np.float32).reshape(15, 27)
        reference_mean = 0.42
        reference_std = 0.18
        full_raw = (
            (raw - float(np.mean(raw))) / (float(np.std(raw)) + 1e-6)
            * reference_std
            + reference_mean
        )
        actual = apply_nrrs(
            raw, reference_mean, reference_std, eps=1e-6, nrrs_gamma=0.5
        )
        expected = np.clip(0.5 * raw + 0.5 * full_raw, 0.0, 1.0)
        self.assertEqual(actual.shape, raw.shape)
        self.assertTrue(np.allclose(actual, expected, atol=1e-6))
        self.assertGreaterEqual(float(actual.min()), 0.0)
        self.assertLessEqual(float(actual.max()), 1.0)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.png"
            encoded = np.round(raw * 255.0).astype(np.uint8)
            Image.fromarray(encoded, mode="L").save(path)
            stats = {
                "reference_mean": reference_mean,
                "reference_std": reference_std,
                "eps": 1e-6,
            }
            output = preprocess_orthopedic_image(
                path,
                "mura",
                output_size=32,
                nrrs_stats=stats,
                nrrs_gamma=0.5,
            )
        decoded = encoded.astype(np.float32) / 255.0
        self.assertAlmostEqual(
            output["geometry"]["nrrs_original_mean"],
            float(np.mean(decoded)),
            places=7,
        )
        self.assertEqual(output["geometry"]["original_height"], 15)
        self.assertEqual(output["geometry"]["original_width"], 27)
        self.assertEqual(output["geometry"]["nrrs_gamma"], 0.5)
        mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
        recovered = output["image"] * std + mean
        source = output["cutpaste_source"].permute(2, 0, 1)
        self.assertTrue(torch.allclose(recovered, source, atol=1e-6))

    def test_soft_nrrs_gamma_special_values_and_single_final_clamp(self) -> None:
        raw = np.array([[0.0, 0.2, 0.8, 1.0]], dtype=np.float32)
        reference_mean = 0.5
        reference_std = 1.0
        eps = 1e-6
        full_raw = (
            (raw - float(np.mean(raw))) / (float(np.std(raw)) + eps)
            * reference_std
            + reference_mean
        )

        gamma_zero = apply_nrrs(
            raw, reference_mean, reference_std, eps=eps, nrrs_gamma=0.0
        )
        gamma_half = apply_nrrs(
            raw, reference_mean, reference_std, eps=eps, nrrs_gamma=0.5
        )
        gamma_one = apply_nrrs(
            raw, reference_mean, reference_std, eps=eps, nrrs_gamma=1.0
        )

        expected_half = np.clip(0.5 * raw + 0.5 * full_raw, 0.0, 1.0)
        preclamped_half = 0.5 * raw + 0.5 * np.clip(full_raw, 0.0, 1.0)
        self.assertTrue(np.allclose(gamma_zero, raw, atol=1e-7))
        self.assertTrue(np.allclose(gamma_half, expected_half, atol=1e-6))
        self.assertTrue(np.allclose(gamma_one, np.clip(full_raw, 0.0, 1.0), atol=1e-6))
        self.assertFalse(np.allclose(gamma_half, preclamped_half, atol=1e-6))
        self.assertEqual(gamma_half.shape, raw.shape)
        self.assertGreaterEqual(float(gamma_half.min()), 0.0)
        self.assertLessEqual(float(gamma_half.max()), 1.0)

    def test_nrrs_reference_is_equal_weighted_per_image_and_shared_across_parts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = np.arange(8 * 12, dtype=np.uint8).reshape(8, 12)
            second = np.linspace(80, 240, 20 * 30, dtype=np.uint8).reshape(20, 30)
            Image.fromarray(first, mode="L").save(root / "first.png")
            Image.fromarray(second, mode="L").save(root / "second.png")
            manifest = {
                "dataset": "mura",
                "split_mode": "mura_all_uad",
                "train": [
                    {"image_path": "first.png", "label": 0, "body_part": "XR_WRIST"},
                    {"image_path": "second.png", "label": 0, "body_part": "XR_ELBOW"},
                ],
            }
            stats = compute_nrrs_reference(manifest, root, eps=1e-6)
        images = [first.astype(np.float32) / 255.0, second.astype(np.float32) / 255.0]
        expected_mean = float(np.mean([np.mean(image) for image in images]))
        expected_std = float(np.mean([np.std(image) for image in images]))
        self.assertAlmostEqual(stats["reference_mean"], expected_mean, places=7)
        self.assertAlmostEqual(stats["reference_std"], expected_std, places=7)
        self.assertEqual(stats["num_images"], 2)
        self.assertEqual(stats["body_parts"], ["XR_ELBOW", "XR_WRIST"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nrrs_stats.pt"
            torch.save(stats, path)
            loaded = _load_nrrs_stats(
                path,
                manifest={"split_mode": "mura_all_uad"},
                expected_eps=1e-6,
            )
            self.assertEqual(loaded, stats)
            with self.assertRaises(ValueError):
                _load_nrrs_stats(
                    path,
                    manifest={"split_mode": "mura_wrist_uad"},
                    expected_eps=1e-6,
                )

    def test_anomaly_map_matches_frozen_definition(self) -> None:
        torch.manual_seed(123)
        inputs = [
            torch.randn(2, 8, 16, 16),
            torch.randn(2, 16, 8, 8),
            torch.randn(2, 32, 4, 4),
        ]
        outputs = [tensor + 0.01 * torch.randn_like(tensor) for tensor in inputs]
        expected_maps = []
        for output, teacher in zip(outputs, inputs):
            anomaly = torch.ones_like(F.cosine_similarity(output, teacher)) - F.cosine_similarity(
                output, teacher
            )
            expected_maps.append(
                F.interpolate(
                    anomaly.unsqueeze(1),
                    size=(32, 32),
                    mode="bilinear",
                    align_corners=True,
                )
            )
        expected = sum(expected_maps) / 3
        actual = build_anomaly_map(outputs, inputs, 32, 32)
        self.assertTrue(torch.equal(expected, actual))

    def test_study_mean_aggregation_and_metrics(self) -> None:
        rows = [
            {
                "image_path": "a.png",
                "patient_id": "p1",
                "study_id": "s1",
                "image_id": "i1",
                "body_part": "XR_WRIST",
                "label": 0,
                "anomaly_score": 0.1,
            },
            {
                "image_path": "b.png",
                "patient_id": "p1",
                "study_id": "s1",
                "image_id": "i2",
                "body_part": "XR_WRIST",
                "label": 0,
                "anomaly_score": 0.3,
            },
            {
                "image_path": "c.png",
                "patient_id": "p2",
                "study_id": "s2",
                "image_id": "i3",
                "body_part": "XR_WRIST",
                "label": 1,
                "anomaly_score": 0.9,
            },
        ]
        studies = aggregate_study_scores(rows)
        self.assertEqual(len(studies), 2)
        self.assertAlmostEqual(studies[0]["study_score"], 0.2)
        self.assertEqual(sum(int(row["num_views"]) for row in studies), len(rows))
        metrics = compute_mura_metrics(rows, studies, split_mode="mura_wrist_uad")
        self.assertEqual(metrics["study"]["auroc"], 1.0)
        self.assertEqual(metrics["study"]["ap"], 1.0)

    def test_per_part_single_class_returns_structured_null(self) -> None:
        result = compute_binary_metrics(
            [0, 0], [0.1, 0.2], context="single", strict_single_class=False
        )
        self.assertIsNone(result["auroc"])
        self.assertIsNone(result["ap"])
        self.assertIn("require both classes", result["reason"])
        empty = compute_binary_metrics([], [], context="empty", strict_single_class=False)
        self.assertIsNone(empty["auroc"])
        self.assertIn("empty", empty["reason"])

    def _write_synthetic_manifest(self, root: Path) -> Path:
        records = []
        definitions = [
            ("train/a.png", "p1", "s1", "i1", 0, "official_train"),
            ("valid/n.png", "p2", "s2", "i2", 0, "official_valid"),
            ("valid/a.png", "p3", "s3", "i3", 1, "official_valid"),
        ]
        for relative, patient, study, image_id, label, source in definitions:
            image_path = root / Path(relative)
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((8, 12), 32 + label, dtype=np.uint8)).save(image_path)
            records.append(
                {
                    "image_path": Path(relative).as_posix(),
                    "patient_id": patient,
                    "study_id": study,
                    "image_id": image_id,
                    "body_part": "XR_WRIST",
                    "label": label,
                    "label_source": "inherited_from_official_study_label",
                    "source_split": source,
                    "dataset": "mura",
                }
            )
        train, test = records[:1], records[1:]
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "dataset": "mura",
            "split_mode": "mura_wrist_uad",
            "protocol_name": "test",
            "protocol_status": "test",
            "preprocessing_mode": PREPROCESSING_MODE,
            "path_storage": "relative_posix",
            "dataset_root_at_creation": None,
            "source_files": [],
            "train": train,
            "test": test,
            "statistics": compute_statistics(train, test),
        }
        manifest["split_fingerprint_sha256"] = manifest_fingerprint(manifest)
        path = root / "split_manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

    def test_manifest_root_remap_lazy_dataset_and_leakage_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = self._write_synthetic_manifest(root)
            report = validate_manifest(
                manifest_path, root, strict=True, verify_source_files=False
            )
            self.assertTrue(report["ok"])
            self.assertEqual(report["counts"]["patient_overlap"], 0)
            dataset = OrthopedicManifestDataset(manifest_path, root, "test", img_size=32)
            self.assertEqual(len(dataset), 2)
            sample = dataset[0]
            self.assertEqual(sample["image"].shape, (3, 32, 32))
            self.assertEqual(sample["metadata"]["patient_id"], "p2")

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["test"][0]["patient_id"] = "p1"
            manifest["statistics"] = compute_statistics(
                manifest["train"], manifest["test"]
            )
            manifest["split_fingerprint_sha256"] = manifest_fingerprint(manifest)
            with self.assertRaises(ManifestValidationError):
                validate_manifest(manifest, root, strict=True, verify_source_files=False)

    def test_model_weights_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            decoder = torch.nn.Linear(4, 4)
            path = Path(directory) / "checkpoint_epoch.pth"
            save_model_weights(
                path,
                decoder=decoder,
                epoch=80,
            )
            decoder_copy = torch.nn.Linear(4, 4)
            weights = load_model_weights(
                path,
                decoder=decoder_copy,
                map_location="cpu",
            )
            self.assertEqual(set(weights), {"decoder", "epoch"})
            self.assertEqual(weights["epoch"], 80)
            for original, restored in zip(decoder.parameters(), decoder_copy.parameters()):
                self.assertTrue(torch.equal(original, restored))

            # Backward-compatible load for legacy checkpoints without "epoch".
            legacy_path = Path(directory) / "checkpoint_legacy.pth"
            save_model_weights(legacy_path, decoder=decoder)
            legacy_copy = torch.nn.Linear(4, 4)
            legacy_weights = load_model_weights(
                legacy_path,
                decoder=legacy_copy,
                map_location="cpu",
            )
            self.assertEqual(set(legacy_weights), {"decoder"})

    def test_train_saves_last_epoch_without_test_selection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = self._write_synthetic_manifest(root)
            output_dir = root / "run_out"

            def fake_create_models(device, **kwargs):
                encoder = _TinyTeacher().to(device).eval()
                decoder = StochasticNormalityBottleneckStudent(
                    _TinyReverseDecoder(),
                    num_prototypes=kwargs["num_prototypes"],
                    prototype_momentum=kwargs["prototype_momentum"],
                    latent_mask_min_ratio=kwargs["latent_mask_min_ratio"],
                    latent_mask_max_ratio=kwargs["latent_mask_max_ratio"],
                    prototype_extrapolation_min=kwargs["prototype_extrapolation_min"],
                    prototype_extrapolation_max=kwargs["prototype_extrapolation_max"],
                    pgld_mode=kwargs.get("pgld_mode", "prototype"),
                ).to(device)
                return encoder, decoder

            train_args = parse_args(
                [
                    "--phase",
                    "train",
                    "--dataset",
                    "mura_wrist_uad",
                    "--manifest",
                    str(manifest_path),
                    "--data_root",
                    str(root),
                    "--no-use_nrrs",
                    "--epochs",
                    "2",
                    "--batch_size",
                    "1",
                    "--img_size",
                    "32",
                    "--device",
                    "cpu",
                    "--output_dir",
                    str(output_dir),
                    "--skip_source_fingerprint",
                ]
            )
            with patch("orthopedic.runner._create_models", side_effect=fake_create_models):
                final_ckpt = run_train(train_args)

            self.assertEqual(final_ckpt.name, "checkpoint_epoch.pth")
            self.assertTrue(final_ckpt.is_file())
            self.assertFalse((output_dir / "checkpoint_ranking.json").exists())
            self.assertFalse((output_dir / "evaluation_history.json").exists())
            self.assertEqual(list(output_dir.glob("checkpoint_epoch_*.pth")), [])
            saved = torch.load(final_ckpt, map_location="cpu", weights_only=False)
            self.assertEqual(saved["epoch"], 2)

            used_config = json.loads((output_dir / "used_config.json").read_text(encoding="utf-8"))
            self.assertEqual(used_config["checkpoint_selection"], "last_epoch")
            self.assertEqual(used_config["pgld_mode"], "prototype")
            self.assertTrue((output_dir / "image_scores.csv").is_file())
            self.assertTrue((output_dir / "study_scores.csv").is_file())
            metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["checkpoint_selection"], "last_epoch")
            self.assertEqual(metrics["checkpoint_epoch"], 2)

            test_out = root / "eval_out"
            test_args = parse_args(
                [
                    "--phase",
                    "test",
                    "--dataset",
                    "mura_wrist_uad",
                    "--manifest",
                    str(manifest_path),
                    "--data_root",
                    str(root),
                    "--no-use_nrrs",
                    "--checkpoint",
                    str(final_ckpt),
                    "--batch_size",
                    "1",
                    "--img_size",
                    "32",
                    "--device",
                    "cpu",
                    "--output_dir",
                    str(test_out),
                    "--skip_source_fingerprint",
                ]
            )
            with patch("orthopedic.runner._create_models", side_effect=fake_create_models):
                test_metrics = run_test(test_args)
            self.assertEqual(test_metrics["checkpoint_selection"], "last_epoch")
            self.assertEqual(test_metrics["checkpoint_epoch"], 2)

    def test_pgld_modes_forward_backward_and_eval(self) -> None:
        torch.manual_seed(42)
        features = [
            torch.randn(2, 256, 32, 32),
            torch.randn(2, 512, 16, 16),
            torch.randn(2, 1024, 8, 8),
        ]
        for mode in PGLD_MODES:
            student = StochasticNormalityBottleneckStudent(
                _TinyReverseDecoder(),
                num_prototypes=4,
                prototype_momentum=0.99,
                latent_mask_min_ratio=0.05,
                latent_mask_max_ratio=0.25,
                prototype_extrapolation_min=1.5,
                prototype_extrapolation_max=2.5,
                pgld_mode=mode,
            )
            student.train()
            out = student(features)
            (
                clean_feat,
                denoise_feat,
                mu,
                logvar,
                latent,
                mask,
                extrapolated_mu,
                pseudo_latent,
                norm_tokens,
                assignment,
                rho,
            ) = out
            loss = sum(f.pow(2).mean() for f in clean_feat) + mu.pow(2).mean() + logvar.pow(2).mean()
            if mode == "none":
                self.assertIsNone(denoise_feat)
                self.assertIsNone(norm_tokens)
                self.assertIsNone(assignment)
            else:
                self.assertIsNotNone(denoise_feat)
                self.assertIsNotNone(mask)
                loss = loss + sum(f.pow(2).mean() for f in denoise_feat)
                if mode == "clar":
                    self.assertTrue(torch.equal(pseudo_latent, latent))
                    self.assertTrue(torch.all(rho == 1.0))
                else:
                    expected_pseudo = (1.0 - mask) * latent + mask * extrapolated_mu
                    self.assertTrue(torch.allclose(pseudo_latent, expected_pseudo))
            loss.backward()
            if norm_tokens is not None and assignment is not None:
                student.prototype_memory.update(norm_tokens, assignment)

            student.eval()
            with torch.no_grad():
                eval_first = student(features)
                eval_second = student(features)
            self.assertEqual(len(eval_first), 3)
            for t1, t2 in zip(eval_first[0], eval_second[0]):
                self.assertTrue(torch.equal(t1, t2))

    def test_graz_localization_metrics_and_projection_summary(self) -> None:
        # Check inverse letterbox restoration preserves constant values and shape
        constant_restored = restore_anomaly_map(np.full((16, 16), 0.4, dtype=np.float32), width=12, height=20)
        self.assertEqual(constant_restored.shape, (20, 12))
        self.assertTrue(np.allclose(constant_restored, 0.4, atol=1e-6))

        # Check rasterize_boxes and evaluate_localization_map
        boxes = [{"class": "fracture", "xyxy": [4, 4, 12, 12]}]
        mask = rasterize_boxes(boxes, width=16, height=16)
        self.assertEqual(mask.shape, (16, 16))
        self.assertEqual(int(mask.sum()), 64)

        hit_map = np.zeros((16, 16), dtype=np.float32)
        hit_map[4:12, 4:12] = 1.0
        hit_metrics = evaluate_localization_map(hit_map, boxes, width=16, height=16)
        self.assertEqual(hit_metrics["pg_hit"], 1)
        self.assertAlmostEqual(hit_metrics["box_pixel_ap"], 1.0, places=6)

        miss_map = np.zeros((16, 16), dtype=np.float32)
        miss_map[0:2, 0:2] = 1.0
        miss_metrics = evaluate_localization_map(miss_map, boxes, width=16, height=16)
        self.assertEqual(miss_metrics["pg_hit"], 0)

        rows = [
            {"projection": "Frontal", "label": 0, "eligible": 0, "image_score": 0.1, "pg_hit": "", "box_pixel_ap": ""},
            {"projection": "Frontal", "label": 1, "eligible": 1, "image_score": 0.9, "pg_hit": 1, "box_pixel_ap": 0.8},
            {"projection": "Lateral", "label": 0, "eligible": 0, "image_score": 0.2, "pg_hit": "", "box_pixel_ap": ""},
            {"projection": "Lateral", "label": 1, "eligible": 1, "image_score": 0.8, "pg_hit": 0, "box_pixel_ap": 0.4},
            {"projection": "Oblique", "label": 1, "eligible": 1, "image_score": 0.7, "pg_hit": 1, "box_pixel_ap": 0.6},
        ]
        summary_metrics, _ = summarize_by_projection(rows)
        self.assertAlmostEqual(summary_metrics["Overall"]["pg_acc"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(summary_metrics["Overall"]["box_pixel_ap"], 0.6, places=6)
        self.assertEqual(summary_metrics["Frontal"]["auroc"], 1.0)
        self.assertIsNone(summary_metrics["Oblique"]["auroc"])


if __name__ == "__main__":
    unittest.main()
