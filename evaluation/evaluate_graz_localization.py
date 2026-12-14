"""Quantitative anomaly localization and projection-stratified evaluation on GRAZPEDWRI-DX."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orthopedic import PREPROCESSING_MODE
from orthopedic.checkpointing import load_model_weights
from orthopedic.manifest import load_manifest, resolve_manifest_image_path
from orthopedic.runner import _create_models, _device, _load_nrrs_stats, build_anomaly_map, set_all_seeds
from orthopedic.transforms import preprocess_orthopedic_image

PATHOLOGY_CLASSES = frozenset(
    {
        "boneanomaly",
        "bonelesion",
        "foreignbody",
        "fracture",
        "metal",
        "periostealreaction",
        "pronatorsign",
        "softtissue",
    }
)
PROJECTION_MAP = {
    "1": "Frontal",
    "2": "Lateral",
    "3": "Oblique",
}
PROJECTION_ORDER = ("Overall", "Frontal", "Lateral", "Oblique")


def restore_anomaly_map(smoothed_map: np.ndarray, width: int, height: int) -> np.ndarray:
    """Restore a model-grid anomaly map to original radiograph coordinates without letterbox padding."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Expected positive original dimensions, got ({width}, {height})")
    square_size = max(int(width), int(height))
    tensor = torch.from_numpy(np.asarray(smoothed_map, dtype=np.float32).copy())[None, None]
    square = F.interpolate(
        tensor,
        size=(square_size, square_size),
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()
    top = (square_size - int(height)) // 2
    left = (square_size - int(width)) // 2
    restored = square[top : top + int(height), left : left + int(width)]
    if restored.shape != (int(height), int(width)):
        raise ValueError(
            f"Restored anomaly map shape {restored.shape} != expected {(int(height), int(width))}"
        )
    return restored


def rasterize_boxes(
    boxes: Sequence[Mapping[str, Any]],
    width: int,
    height: int,
) -> np.ndarray:
    """Rasterize half-open [xmin, xmax) x [ymin, ymax) pathology bounding boxes."""
    mask = np.zeros((int(height), int(width)), dtype=bool)
    for box in boxes:
        box_class = str(box.get("class", "")).strip().lower()
        if box_class in {"text", "axis"}:
            continue
        if box_class and box_class not in PATHOLOGY_CLASSES:
            raise ValueError(f"Unexpected annotation class in box: {box_class!r}")
        xmin, ymin, xmax, ymax = (int(v) for v in box["xyxy"])
        if not (0 <= xmin < xmax <= int(width) and 0 <= ymin < ymax <= int(height)):
            raise ValueError(
                f"Box coordinates {(xmin, ymin, xmax, ymax)} out of bounds for {(width, height)}"
            )
        mask[ymin:ymax, xmin:xmax] = True
    return mask


def evaluate_localization_map(
    smoothed_map: np.ndarray,
    boxes: Sequence[Mapping[str, Any]],
    width: int,
    height: int,
) -> dict[str, Any]:
    """Compute Pointing-Game hit and per-image Box-Pixel AP on restored coordinates."""
    if not np.isfinite(smoothed_map).all():
        raise ValueError("Smoothed anomaly map contains non-finite values")
    aligned = restore_anomaly_map(smoothed_map, width=width, height=height)
    peak_y, peak_x = (int(v) for v in np.unravel_index(np.argmax(aligned), aligned.shape))
    mask = rasterize_boxes(boxes, width=width, height=height)
    area_fraction = float(mask.mean())
    if not (0.0 < area_fraction < 1.0):
        raise ValueError(
            f"Mask must contain both positive and negative pixels; got area_fraction={area_fraction}"
        )
    box_ap = float(average_precision_score(mask.ravel(), aligned.ravel()))
    return {
        "peak_x": peak_x,
        "peak_y": peak_y,
        "peak_value": float(aligned[peak_y, peak_x]),
        "pg_hit": int(mask[peak_y, peak_x]),
        "box_pixel_ap": box_ap,
        "model_grid_max": float(np.max(smoothed_map)),
        "area_fraction": area_fraction,
    }


def summarize_by_projection(
    per_image_rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Aggregate detection (AUROC/AP) and localization (PG-Acc/Box-Pixel AP) across projections."""
    metrics: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []

    for projection in PROJECTION_ORDER:
        subset = [
            row
            for row in per_image_rows
            if projection == "Overall" or row["projection"] == projection
        ]
        eligible = [row for row in subset if int(row["eligible"]) == 1]
        labels = [int(row["label"]) for row in subset]
        scores = [float(row["image_score"]) for row in subset]
        if len(set(labels)) == 2 and projection != "Oblique":
            auroc: float | None = float(roc_auc_score(labels, scores))
            ap: float | None = float(average_precision_score(labels, scores))
        else:
            auroc = None
            ap = None

        hits = sum(int(row["pg_hit"]) for row in eligible)
        pg_acc = float(np.mean([int(row["pg_hit"]) for row in eligible])) if eligible else None
        box_ap = (
            float(np.mean([float(row["box_pixel_ap"]) for row in eligible])) if eligible else None
        )

        metrics[projection] = {
            "n_images": len(subset),
            "n_normal": sum(1 for y in labels if y == 0),
            "n_abnormal": sum(1 for y in labels if y == 1),
            "n_localization": len(eligible),
            "pg_hits": hits,
            "pg_acc": pg_acc,
            "box_pixel_ap": box_ap,
            "auroc": auroc,
            "ap": ap,
        }
        summary_rows.append(
            {
                "Projection": projection,
                "Images": len(subset),
                "Normal": metrics[projection]["n_normal"],
                "Abnormal": metrics[projection]["n_abnormal"],
                "Localization Eligible": len(eligible),
                "AUROC (%)": "" if auroc is None else f"{100.0 * auroc:.2f}",
                "AP (%)": "" if ap is None else f"{100.0 * ap:.2f}",
                "PG-Acc (%)": "" if pg_acc is None else f"{100.0 * pg_acc:.2f}",
                "Box-Pixel AP (%)": "" if box_ap is None else f"{100.0 * box_ap:.2f}",
            }
        )

    return metrics, summary_rows


def _parse_pascal_boxes(xml_path: Path, width: int, height: int) -> list[dict[str, Any]]:
    root = ET.parse(xml_path).getroot()
    xml_w = root.findtext("size/width")
    xml_h = root.findtext("size/height")
    if xml_w and xml_h and (int(xml_w), int(xml_h)) != (width, height):
        raise ValueError(
            f"XML size {(int(xml_w), int(xml_h))} != PNG size {(width, height)} in {xml_path}"
        )
    boxes: list[dict[str, Any]] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        if name in {"text", "axis"}:
            continue
        if name not in PATHOLOGY_CLASSES:
            raise ValueError(f"Unknown Pascal VOC class {name!r} in {xml_path}")
        bnd = obj.find("bndbox")
        if bnd is None:
            raise ValueError(f"Missing bndbox in {xml_path}")
        rect = [int(float(bnd.findtext(tag))) for tag in ("xmin", "ymin", "xmax", "ymax")]
        xmin, ymin, xmax, ymax = rect
        if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
            raise ValueError(f"Invalid box {rect} for {(width, height)} in {xml_path}")
        boxes.append({"class": name, "xyxy": rect})
    return boxes


def _load_projection_lookup(data_root: Path) -> dict[str, str]:
    csv_path = data_root / "dataset.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing GRAZ metadata CSV: {csv_path}")
    lookup: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            filestem = (row.get("filestem") or "").strip()
            proj_code = (row.get("projection") or "").strip()
            if filestem:
                lookup[filestem] = PROJECTION_MAP.get(proj_code, "Unknown")
    return lookup


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    headers = list(rows[0].keys())
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="GRAZPEDWRI-DX archive directory")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained NRRD checkpoint (.pth)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for reports")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "grazpedwri_ra.json",
        help="NRRD JSON config (default: configs/grazpedwri_ra.json)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "splits" / "orthopedic" / "grazpedwri_ra" / "split_manifest.json",
        help="GRAZPEDWRI-DX split manifest JSON",
    )
    parser.add_argument("--nrrs-stats", type=Path, default=None, help="Training-split nrrs_stats.pt")
    parser.add_argument("--no-nrrs", action="store_true", help="Disable Soft-NRRS preprocessing")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--save-maps", action="store_true", help="Save 256x256 smoothed anomaly maps (.npy)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.batch_size <= 0 or args.gpu < 0:
        raise ValueError("--batch-size must be positive and --gpu must be non-negative")

    data_root = args.data_root.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not data_root.is_dir():
        raise FileNotFoundError(f"Data root does not exist: {data_root}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("dataset") != "grazpedwri_ra":
        raise ValueError(f"Expected grazpedwri_ra config, got {config.get('dataset')!r}")
    manifest = load_manifest(manifest_path)
    if manifest.get("dataset") != "grazpedwri_dx":
        raise ValueError(f"Expected grazpedwri_dx manifest, got {manifest.get('dataset')!r}")

    use_nrrs = (not args.no_nrrs) and bool(config.get("use_nrrs", True))
    nrrs_stats = None
    if use_nrrs:
        if args.nrrs_stats is None:
            raise ValueError("--nrrs-stats is required unless --no-nrrs is passed")
        nrrs_stats = _load_nrrs_stats(
            args.nrrs_stats.expanduser().resolve(),
            manifest=manifest,
            expected_eps=float(config.get("nrrs_eps", 1e-6)),
        )

    set_all_seeds(int(config.get("seed", 42)))
    device = _device(args.device, args.gpu)
    encoder, decoder = _create_models(
        device,
        num_prototypes=int(config.get("num_prototypes", 16)),
        prototype_momentum=float(config.get("prototype_momentum", 0.99)),
        latent_mask_min_ratio=float(config.get("latent_mask_min_ratio", 0.05)),
        latent_mask_max_ratio=float(config.get("latent_mask_max_ratio", 0.25)),
        prototype_extrapolation_min=float(config.get("prototype_extrapolation_min", 1.5)),
        prototype_extrapolation_max=float(config.get("prototype_extrapolation_max", 2.5)),
        pgld_mode=str(config.get("pgld_mode", "prototype")),
    )
    load_model_weights(checkpoint_path, decoder=decoder, map_location=device)
    encoder.eval()
    decoder.eval()

    projections = _load_projection_lookup(data_root)
    xml_dir = data_root / "folder_structure" / "pascalvoc"
    test_records = list(manifest["test"])
    prepared_records: list[dict[str, Any]] = []
    for record in test_records:
        image_id = str(record["image_id"])
        img_path = resolve_manifest_image_path(record, data_root, must_exist=True)
        with Image.open(img_path) as image:
            width, height = image.size
        boxes = _parse_pascal_boxes(xml_dir / f"{image_id}.xml", width=width, height=height)
        manifest_boxes = record.get("bounding_boxes")
        if manifest_boxes is not None and boxes != manifest_boxes:
            raise ValueError(f"XML boxes do not match manifest boxes for {image_id}")
        eligible = int(bool(boxes) and int(record["label"]) == 1)
        prepared_records.append(
            {
                "record": record,
                "image_id": image_id,
                "image_path": img_path,
                "width": width,
                "height": height,
                "boxes": boxes,
                "eligible": eligible,
                "projection": projections.get(image_id, "Unknown"),
            }
        )

    img_size = int(config.get("img_size", 256))
    nrrs_gamma = float(config.get("nrrs_gamma", 0.45))
    maps_dir = output_dir / "maps"
    if args.save_maps:
        maps_dir.mkdir(parents=True, exist_ok=True)

    per_image_rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for start in range(0, len(prepared_records), args.batch_size):
            batch = prepared_records[start : start + args.batch_size]
            tensors = torch.stack(
                [
                    preprocess_orthopedic_image(
                        item["image_path"],
                        "grazpedwri_dx",
                        output_size=img_size,
                        nrrs_stats=nrrs_stats,
                        nrrs_gamma=nrrs_gamma,
                    )["image"]
                    for item in batch
                ]
            ).to(device)
            teacher = encoder(tensors)
            student, _, _ = decoder(teacher[:3])
            raw_maps = build_anomaly_map(student, teacher, img_size, img_size)[:, 0].cpu().numpy()

            for item, raw_map in zip(batch, raw_maps):
                smoothed = gaussian_filter(raw_map, sigma=4)
                if not np.isfinite(smoothed).all():
                    raise ValueError(f"Non-finite smoothed anomaly map for {item['image_id']}")
                image_score = float(np.max(smoothed))
                if args.save_maps:
                    np.save(maps_dir / f"{item['image_id']}.npy", smoothed)

                row: dict[str, Any] = {
                    "image_id": item["image_id"],
                    "label": int(item["record"]["label"]),
                    "projection": item["projection"],
                    "eligible": item["eligible"],
                    "width": item["width"],
                    "height": item["height"],
                    "categories": "|".join(sorted({b["class"] for b in item["boxes"]})),
                    "image_score": image_score,
                    "peak_x": "",
                    "peak_y": "",
                    "peak_value": "",
                    "pg_hit": "",
                    "box_pixel_ap": "",
                    "model_grid_max": image_score,
                    "area_fraction": "",
                }
                if item["eligible"]:
                    loc = evaluate_localization_map(
                        smoothed,
                        item["boxes"],
                        width=item["width"],
                        height=item["height"],
                    )
                    row.update(loc)
                per_image_rows.append(row)

    metrics, summary_rows = summarize_by_projection(per_image_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "per_image_localization.csv", per_image_rows)
    _write_csv(output_dir / "localization_summary.csv", summary_rows)
    _write_markdown(output_dir / "localization_summary.md", summary_rows)
    (output_dir / "localization_metrics.json").write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint_path),
                "config": str(config_path),
                "manifest": str(manifest_path),
                "preprocessing_mode": PREPROCESSING_MODE,
                "use_nrrs": use_nrrs,
                "nrrs_gamma": nrrs_gamma if use_nrrs else None,
                "projections": metrics,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved GRAZ localization evaluation results to: {output_dir}")
    for row in summary_rows:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
