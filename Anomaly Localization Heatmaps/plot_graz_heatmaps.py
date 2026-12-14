"""Generate GRAZPEDWRI-DX anomaly localization heatmap figures."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
METHOD = HERE.parent
sys.path.insert(0, str(METHOD))
CLASSES = ("boneanomaly", "bonelesion", "foreignbody", "fracture", "metal",
           "periostealreaction", "pronatorsign", "softtissue", "text")
TITLES = {"boneanomaly": "Bone anomaly", "bonelesion": "Bone lesion",
          "foreignbody": "Foreign body", "fracture": "Fracture", "metal": "Metal",
          "periostealreaction": "Periosteal reaction", "pronatorsign": "Pronator sign",
          "softtissue": "Soft tissue", "text": "Text"}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_annotation(path):
    root = ET.parse(path).getroot()
    boxes = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        box = obj.find("bndbox")
        if name not in CLASSES or box is None:
            continue
        xyxy = [float(box.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax")]
        import math
        if not all(math.isfinite(v) for v in xyxy) or xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1]:
            raise ValueError(f"Invalid bounding box in {path}: {xyxy}")
        boxes.append({"class": name, "xyxy": xyxy})
    return {"image_id": path.stem, "annotation_path": str(path), "boxes": boxes}


def choose_records(records, classes, limit):
    """Each image counts once per class; preserve all of its boxes."""
    selected = {name: [] for name in classes}
    available = Counter()
    for record in sorted(records, key=lambda r: r["image_id"]):
        present = {box["class"] for box in record["boxes"]}
        for name in classes:
            if name in present:
                available[name] += 1
                if len(selected[name]) < limit:
                    selected[name].append(record["image_id"])
    chosen = {image_id for group in selected.values() for image_id in group}
    return [r for r in sorted(records, key=lambda r: r["image_id"]) if r["image_id"] in chosen], selected, available


def collect_selection(args):
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("dataset") != "grazpedwri_dx":
        raise ValueError("This utility only accepts a GRAZ manifest")
    split_lookup = {}
    for split in ("train", "val", "test"):
        for record in manifest.get(split, []):
            split_lookup[record["image_id"]] = split
    paths = sorted((args.data_root / "folder_structure/pascalvoc").glob("*.xml"))
    if not paths:
        raise FileNotFoundError("No Pascal VOC XML files below --data-root/folder_structure/pascalvoc")
    if args.split != "all":
        paths = [p for p in paths if split_lookup.get(p.stem) == args.split]
    print(f"Reading {len(paths):,} XML annotations...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(parse_annotation, paths))
    chosen, groups, available = choose_records(records, args.classes, args.max_per_class)
    images = {}
    for part in sorted(args.data_root.glob("images_part*")):
        for path in part.glob("*.png"):
            if path.stem in images:
                raise ValueError(f"Duplicate image ID: {path.stem}")
            images[path.stem] = path
    for record in chosen:
        if record["image_id"] not in images:
            raise FileNotFoundError(f"Missing image: {record['image_id']}")
        record["image_path"] = str(images[record["image_id"]])
        record["split"] = split_lookup.get(record["image_id"], "unassigned")
    if not chosen:
        raise ValueError("No images selected")
    result = {"scope": args.split, "order": "image_id ascending (filename stem)",
              "max_per_class": args.max_per_class, "unique_images": len(chosen),
              "class_counts": {k: {"available": available[k], "selected": len(groups[k])} for k in args.classes},
              "groups": groups, "records": chosen}
    write_json(args.output_dir / "selection.json", result)
    with (args.output_dir / "selection.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", "rank", "image_id", "split", "image_path", "annotation_path", "boxes_xyxy"])
        by_id = {r["image_id"]: r for r in chosen}
        for name, ids in groups.items():
            for rank, image_id in enumerate(ids, 1):
                r = by_id[image_id]
                writer.writerow([name, rank, image_id, r["split"], r["image_path"], r["annotation_path"],
                                 json.dumps([b["xyxy"] for b in r["boxes"] if b["class"] == name])])
    print(json.dumps(result["class_counts"], indent=2), flush=True)
    print(f"Selected {len(chosen)} unique images / {sum(map(len, groups.values()))} class figures", flush=True)
    return result


def restore_map(score_map, geometry):
    """Undo the original square padding and align_corners=False input resize."""
    import numpy as np
    import torch
    from torch.nn import functional as F
    square = int(geometry["square_size"])
    tensor = torch.from_numpy(np.asarray(score_map, dtype=np.float32).copy())[None, None]
    restored = F.interpolate(tensor, size=(square, square), mode="bilinear", align_corners=False)[0, 0].numpy()
    top, left = geometry["padding"]["top"], geometry["padding"]["left"]
    return restored[top:top + geometry["original_height"], left:left + geometry["original_width"]]


def content_values(score_map, geometry):
    """Select model-grid pixel centres inside the unpadded image for color scaling."""
    import numpy as np
    h, w = score_map.shape
    xs = (np.arange(w) + 0.5) * geometry["square_size"] / w - 0.5
    ys = (np.arange(h) + 0.5) * geometry["square_size"] / h - 0.5
    left, top = geometry["padding"]["left"], geometry["padding"]["top"]
    xm = (xs >= left) & (xs < left + geometry["original_width"])
    ym = (ys >= top) & (ys < top + geometry["original_height"])
    return score_map[np.ix_(ym, xm)].ravel()


def resolve_checkpoint(args):
    if args.checkpoint:
        return args.checkpoint.resolve()
    for name in ("checkpoint_epoch.pth", "checkpoint_last.pth"):
        candidate = args.run_dir / name
        if candidate.is_file():
            return candidate.resolve()
    ranking_path = args.run_dir / "checkpoint_ranking.json"
    if ranking_path.is_file():
        ranking = json.loads(ranking_path.read_text(encoding="utf-8"))
        best = min(ranking, key=lambda row: row["rank"])
        candidate = args.run_dir / best["checkpoint"]
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"No checkpoint found in {args.run_dir}: expected checkpoint_epoch.pth or --checkpoint"
    )


def infer(args, selection):
    import numpy as np
    import torch
    from scipy.ndimage import gaussian_filter
    from orthopedic.runner import _create_models, _device, _load_nrrs_stats, build_anomaly_map, set_all_seeds
    from orthopedic.checkpointing import load_model_weights
    from orthopedic.transforms import preprocess_orthopedic_image
    from orthopedic import PREPROCESSING_MODE
    from resnet import model_urls

    config_path = args.run_dir / "used_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("dataset") != "grazpedwri_dx" or config.get("preprocessing_mode") != PREPROCESSING_MODE:
        raise ValueError("Run configuration does not match the GRAZ preprocessing protocol")
    checkpoint = resolve_checkpoint(args)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    # Verify cached ImageNet-pretrained teacher weights before model initialization.
    teacher_path = Path(torch.hub.get_dir()) / "checkpoints" / model_urls["wide_resnet50_2"].rsplit("/", 1)[1]
    if not teacher_path.is_file():
        raise FileNotFoundError(f"Pretrained teacher weights not found: {teacher_path}")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    stats_path = args.nrrs_stats or args.run_dir.parent / "nrrs_stats.pt"
    stats = _load_nrrs_stats(stats_path, manifest=manifest, expected_eps=config["nrrs_eps"]) if config["use_nrrs"] else None
    set_all_seeds(config["seed"])
    torch.set_num_threads(args.cpu_threads)
    device = _device(args.device, args.gpu)
    keys = ("num_prototypes", "prototype_momentum", "latent_mask_min_ratio", "latent_mask_max_ratio",
            "prototype_extrapolation_min", "prototype_extrapolation_max")
    encoder, decoder = _create_models(
        device,
        pgld_mode=config.get("pgld_mode", "prototype"),
        **{k: config[k] for k in keys},
    )
    load_model_weights(checkpoint, decoder=decoder, map_location=device)
    encoder.eval()
    decoder.eval()
    provenance = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
                  "teacher": str(teacher_path), "teacher_sha256": sha256(teacher_path),
                  "run_config": config, "manifest_sha256": sha256(args.manifest),
                  "nrrs_stats": str(stats_path) if stats else None,
                  "nrrs_stats_sha256": sha256(stats_path) if stats else None,
                  "device": str(device), "torch_version": torch.__version__,
                  "map_definition": "mean of 3 interpolated cosine-distance feature maps; existing build_anomaly_map",
                  "gaussian_sigma_model_pixels": 4,
                  "image_score": "max of sigma=4 smoothed map including padding, same as runner",
                  "geometry": "inverse letterbox to original pixels; boxes in original XML coordinates"}
    write_json(args.output_dir / "inference_config.json", provenance)
    map_dir = args.output_dir / "maps"
    map_dir.mkdir()
    records = selection["records"]
    sample_values, results = [], {}
    print(f"Inference: {device}, checkpoint={checkpoint.name}, NRRS gamma={config['nrrs_gamma']}", flush=True)
    with torch.inference_mode():
        for start in range(0, len(records), args.batch_size):
            batch = records[start:start + args.batch_size]
            prepared = [preprocess_orthopedic_image(r["image_path"], "grazpedwri_dx", config["input_size"],
                        nrrs_stats=stats, nrrs_gamma=config["nrrs_gamma"]) for r in batch]
            tensors = torch.stack([p["image"] for p in prepared]).to(device)
            teacher = encoder(tensors)
            student, _, _ = decoder(teacher[:3])
            raw_maps = build_anomaly_map(student, teacher, *tensors.shape[-2:])[:, 0].cpu().numpy()
            for record, prep, raw in zip(batch, prepared, raw_maps):
                if not np.isfinite(raw).all():
                    raise ValueError(f"Nonfinite anomaly map: {record['image_id']}")
                smooth = gaussian_filter(raw, sigma=4)
                geometry = prep["geometry"]
                # A deterministic <=4096 pixel sample per image keeps global scale memory bounded.
                values = content_values(smooth, geometry)
                sample_values.append(values[::max(1, int(np.ceil(len(values) / 4096)))])
                image_id = record["image_id"]
                score = float(smooth.max())
                np.savez_compressed(map_dir / f"{image_id}.npz", raw_model_map=raw,
                                    smoothed_model_map=smooth, geometry_json=json.dumps(geometry), image_score=score)
                results[image_id] = {"image_score": score, "geometry": geometry}
            print(f"Inference {min(start + args.batch_size, len(records))}/{len(records)}", flush=True)
    vmax = args.vmax if args.vmax is not None else float(np.percentile(np.concatenate(sample_values), args.percentile))
    vmax = max(vmax, 1e-8)
    write_json(args.output_dir / "color_scale.json", {"mode": "shared across every class and image", "vmin": 0.0,
               "vmax": vmax, "percentile": args.percentile if args.vmax is None else None,
               "population": "deterministic samples of selected unique images, padding excluded",
               "colormap": args.cmap, "overlay_alpha": args.alpha,
               "note": "Scores above vmax saturate in display only. NPZ arrays are unchanged; scores are not probabilities."})
    return results, vmax


def make_figure(image, anomaly, boxes, *, title, subtitle, vmax, cmap, alpha):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle
    import matplotlib.patheffects as pe
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.titleweight": "medium"})
    fig = plt.figure(figsize=(11.8, 4.8), facecolor="white")
    grid = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.045],
                           left=0.022, right=0.949, bottom=0.14, top=0.82, wspace=0.065)
    axes = [fig.add_subplot(grid[0, i]) for i in range(4)]
    norm = Normalize(0, vmax, clip=True)
    for ax in axes:
        ax.set_axis_off()
    for i in (0, 1, 3):
        axes[i].imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    heat = axes[2].imshow(anomaly, cmap=cmap, norm=norm, interpolation="nearest")
    axes[3].imshow(anomaly, cmap=cmap, norm=norm, alpha=alpha, interpolation="nearest")
    for ax in (axes[1], axes[3]):
        for x1, y1, x2, y2 in boxes:
            patch = Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="#59E1E8", linewidth=1.05)
            patch.set_path_effects([pe.Stroke(linewidth=1.8, foreground="#17252A"), pe.Normal()])
            ax.add_patch(patch)
        # Out-of-frame annotations must never change the image extent.
        ax.set_xlim(-0.5, image.shape[1] - 0.5)
        ax.set_ylim(image.shape[0] - 0.5, -0.5)
    for ax, label in zip(axes, ("(a) Radiograph", "(b) Reference boxes", "(c) Anomaly map", "(d) Overlay + boxes")):
        ax.set_title(label, fontsize=10, pad=9)
    bar = fig.colorbar(heat, cax=fig.add_subplot(grid[0, 4]), extend="max")
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, width=0.5, length=2)
    bar.set_label("Anomaly score", fontsize=9, labelpad=7)
    fig.text(0.022, 0.945, title, fontsize=14, weight="semibold", color="#202A35")
    fig.text(0.022, 0.893, subtitle, fontsize=8, color="#566270")
    fig.text(0.022, 0.065, "Cyan: current annotation class  |  Shared color scale  |  Original image coordinates",
             fontsize=8, color="#566270")
    return fig


def render(args, selection, results, vmax):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from orthopedic.transforms import read_orthopedic_grayscale
    by_id = {r["image_id"]: r for r in selection["records"]}
    rows = []
    total = sum(map(len, selection["groups"].values()))
    for name, ids in selection["groups"].items():
        folder = args.output_dir / "figures" / name
        folder.mkdir(parents=True)
        for rank, image_id in enumerate(ids, 1):
            record, result = by_id[image_id], results[image_id]
            image, _ = read_orthopedic_grayscale(record["image_path"], "grazpedwri_dx")
            with np.load(args.output_dir / "maps" / f"{image_id}.npz", allow_pickle=False) as stored:
                anomaly = restore_map(stored["smoothed_model_map"], result["geometry"])
            boxes = [b["xyxy"] for b in record["boxes"] if b["class"] == name]
            tag = "  /  auxiliary annotation" if name in ("text", "metal") else ""
            fig = make_figure(image, anomaly, boxes, title=f"GRAZPEDWRI-DX  /  {TITLES[name]}{tag}",
                              subtitle=f"{image_id}   |   Split: {record['split']}   |   Image score: {result['image_score']:.4f}",
                              vmax=vmax, cmap=args.cmap, alpha=args.alpha)
            stem = folder / f"{rank:03d}_{image_id}"
            for extension in args.formats:
                fig.savefig(stem.with_suffix(f".{extension}"), dpi=args.dpi, facecolor="white")
            plt.close(fig)
            rows.append({"class": name, "rank": rank, "image_id": image_id, "split": record["split"],
                         "image_score": result["image_score"], "box_count": len(boxes),
                         "figure_stem": str(stem.relative_to(args.output_dir))})
            if len(rows) % 20 == 0 or len(rows) == total:
                print(f"Rendered {len(rows)}/{total}", flush=True)
    with (args.output_dir / "figure_index.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output_dir / "summary.json", {"status": "complete", "class_counts": selection["class_counts"],
               "unique_images": selection["unique_images"], "class_figures": len(rows),
               "formats": args.formats, "split": args.split, "shared_vmax": vmax})


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="GRAZPEDWRI-DX archive root directory")
    parser.add_argument("--run-dir", type=Path, default=METHOD / "results/grazpedwri_ra/seed_42")
    parser.add_argument("--checkpoint", type=Path, help="Default: run-dir/checkpoint_epoch.pth")
    parser.add_argument("--manifest", type=Path, default=METHOD / "splits/orthopedic/grazpedwri_ra/split_manifest.json")
    parser.add_argument("--nrrs-stats", type=Path)
    parser.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))
    parser.add_argument("--max-per-class", type=int, default=100)
    parser.add_argument("--split", choices=("all", "test", "train", "val"), default="all")
    parser.add_argument("--selection-only", action="store_true", help="Export exact sample lists without importing torch")
    parser.add_argument("--output-dir", type=Path, help="New or empty output directory (default: outputs/<timestamp>)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--cmap", choices=("magma", "inferno", "viridis"), default="magma")
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--percentile", type=float, default=99.5, help="Shared vmax percentile, for display only")
    parser.add_argument("--vmax", type=float, help="Explicit shared upper color limit; overrides percentile")
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf"), default=["png", "pdf"])
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main():
    args = build_parser().parse_args()
    import math
    if min(args.max_per_class, args.batch_size, args.cpu_threads, args.dpi) < 1:
        raise ValueError("Counts, batch size, threads and DPI must be positive")
    if not 0 <= args.alpha <= 1 or not 0 < args.percentile <= 100:
        raise ValueError("Require alpha in [0,1] and percentile in (0,100]")
    if args.vmax is not None and (not math.isfinite(args.vmax) or args.vmax <= 0):
        raise ValueError("vmax must be finite and positive")
    args.classes = list(dict.fromkeys(args.classes))
    args.output_dir = (args.output_dir or HERE / "outputs" / datetime.now().strftime("graz_%Y%m%d_%H%M%S_%f")).resolve()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Output directory is nonempty; choose a new directory to preserve previous results")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.data_root = args.data_root.resolve()
    print(f"Output: {args.output_dir}", flush=True)
    write_json(args.output_dir / "arguments.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    selection = collect_selection(args)
    if not args.selection_only:
        results, vmax = infer(args, selection)
        render(args, selection, results, vmax)
    print(f"Done: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
