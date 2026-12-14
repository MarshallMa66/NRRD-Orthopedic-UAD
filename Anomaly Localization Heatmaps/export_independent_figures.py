"""Export original-resolution PNG panels (radiograph, boxes, anomaly map, overlay) from saved heatmap outputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def restore_map(score_map, geometry):
    import numpy as np
    import torch
    from torch.nn import functional as F
    square = int(geometry["square_size"])
    tensor = torch.from_numpy(np.asarray(score_map, dtype=np.float32).copy())[None, None]
    restored = F.interpolate(
        tensor, size=(square, square), mode="bilinear", align_corners=False
    )[0, 0].numpy()
    top = int(geometry["padding"]["top"])
    left = int(geometry["padding"]["left"])
    height = int(geometry["original_height"])
    width = int(geometry["original_width"])
    output = restored[top:top + height, left:left + width]
    if output.shape != (height, width):
        raise ValueError(f"Restored map has shape {output.shape}, expected {(height, width)}")
    return output


def read_radiograph(path):
    import numpy as np
    from PIL import Image
    with Image.open(path) as image:
        raw = np.asarray(image)
    if raw.ndim != 2 or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"Expected integer grayscale GRAZ image: {path}")
    maximum = int(raw.max())
    divisor = 65535.0 if raw.dtype == np.uint16 or maximum > 255 else 255.0
    return np.clip(raw.astype(np.float32) / divisor, 0.0, 1.0)


def rgb_uint8(values):
    import numpy as np
    return np.rint(np.clip(values, 0.0, 1.0) * 255.0).astype(np.uint8)


def draw_boxes(rgb, boxes, width):
    from PIL import Image, ImageDraw
    output = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(output)
    height, image_width = rgb.shape[:2]
    # Dark outer stroke plus cyan inner stroke remains visible on X-rays and heatmaps.
    for x1, y1, x2, y2 in boxes:
        xy = (
            max(0.0, min(float(x1), image_width - 1.0)),
            max(0.0, min(float(y1), height - 1.0)),
            max(0.0, min(float(x2), image_width - 1.0)),
            max(0.0, min(float(y2), height - 1.0)),
        )
        draw.rectangle(xy, outline=(23, 37, 42), width=width + 2)
        draw.rectangle(xy, outline=(89, 225, 232), width=width)
    return output


def save_png(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", compress_level=4)


def export(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib as mpl
    import numpy as np
    from PIL import Image

    run_dir = args.run_dir.resolve()
    target = (args.output_dir or run_dir / "Independent figure").resolve()
    if run_dir not in target.parents:
        raise ValueError("Independent figures must remain below the selected run directory")
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"Output directory is nonempty: {target}")
    target.mkdir(parents=True, exist_ok=True)
    selection = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
    scale = json.loads((run_dir / "color_scale.json").read_text(encoding="utf-8"))
    vmin, vmax = float(scale["vmin"]), float(scale["vmax"])
    alpha, cmap_name = float(scale["overlay_alpha"]), str(scale["colormap"])
    if not np.isfinite([vmin, vmax, alpha]).all() or vmax <= vmin or not 0 <= alpha <= 1:
        raise ValueError(f"Invalid frozen color scale: {scale}")
    cmap = mpl.colormaps[cmap_name]
    records = {record["image_id"]: record for record in selection["records"]}
    rows = []
    total = sum(len(ids) for ids in selection["groups"].values())
    for class_name, image_ids in selection["groups"].items():
        class_dir = target / class_name
        class_dir.mkdir()
        for rank, image_id in enumerate(image_ids, 1):
            record = records[image_id]
            radiograph = read_radiograph(record["image_path"])
            with np.load(run_dir / "maps" / f"{image_id}.npz", allow_pickle=False) as stored:
                geometry = json.loads(str(stored["geometry_json"].item()))
                anomaly = restore_map(stored["smoothed_model_map"], geometry)
                image_score = float(stored["image_score"])
            if anomaly.shape != radiograph.shape or not np.isfinite(anomaly).all():
                raise ValueError(f"Invalid restored anomaly map for {image_id}: {anomaly.shape}")
            normalized = np.clip((anomaly - vmin) / (vmax - vmin), 0.0, 1.0)
            heat_rgb = cmap(normalized, bytes=True)[..., :3]
            gray_rgb = rgb_uint8(np.repeat(radiograph[..., None], 3, axis=2))
            overlay_rgb = rgb_uint8(
                (1.0 - alpha) * (gray_rgb.astype(np.float32) / 255.0)
                + alpha * (heat_rgb.astype(np.float32) / 255.0)
            )
            boxes = [box["xyxy"] for box in record["boxes"] if box["class"] == class_name]
            line_width = max(2, int(round(min(radiograph.shape) * 0.003)))
            prefix = f"{rank:03d}_{image_id}"
            paths = {
                "radiograph": class_dir / f"{prefix}_a_radiograph.png",
                "reference_boxes": class_dir / f"{prefix}_b_reference_boxes.png",
                "anomaly_map": class_dir / f"{prefix}_c_anomaly_map.png",
                "overlay_boxes": class_dir / f"{prefix}_d_overlay_boxes.png",
            }
            save_png(Image.fromarray(gray_rgb, mode="RGB"), paths["radiograph"])
            save_png(draw_boxes(gray_rgb, boxes, line_width), paths["reference_boxes"])
            save_png(Image.fromarray(heat_rgb, mode="RGB"), paths["anomaly_map"])
            save_png(draw_boxes(overlay_rgb, boxes, line_width), paths["overlay_boxes"])
            for version, path in paths.items():
                rows.append({
                    "class": class_name, "rank": rank, "image_id": image_id,
                    "version": version, "width": radiograph.shape[1],
                    "height": radiograph.shape[0], "box_count": len(boxes),
                    "image_score": image_score,
                    "path": str(path.relative_to(run_dir)),
                })
            completed = sum(len(ids) for name, ids in selection["groups"].items()
                            if list(selection["groups"]).index(name) < list(selection["groups"]).index(class_name)) + rank
            if completed % 50 == 0 or completed == total:
                print(f"Exported {completed}/{total} four-panel sets", flush=True)
    with (target / "independent_figure_index.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "complete",
        "source_run": str(run_dir),
        "sets": total,
        "files": len(rows),
        "versions": ["radiograph", "reference_boxes", "anomaly_map", "overlay_boxes"],
        "format": "PNG RGB without title, axes, colorbar, caption, margins, or resizing",
        "resolution": "original source radiograph pixels",
        "class_counts": {name: len(ids) for name, ids in selection["groups"].items()},
        "frozen_color_scale": scale,
    }
    (target / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Done: {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed heatmap output directory containing maps/ and selection.json")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    required = ("selection.json", "color_scale.json")
    missing = [name for name in required if not (args.run_dir / name).is_file()]
    if missing or not (args.run_dir / "maps").is_dir():
        raise FileNotFoundError(f"Incomplete source run {args.run_dir}; missing {missing or ['maps/']}")
    export(args)


if __name__ == "__main__":
    main()
