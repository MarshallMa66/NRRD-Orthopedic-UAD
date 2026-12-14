"""Plot normal vs. abnormal anomaly-score histograms from evaluation CSVs or a checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


SCRIPT_DIR = Path(__file__).resolve().parent
METHOD_ROOT = SCRIPT_DIR.parent
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs"

NORMAL_COLOR = "#277DA1"
ABNORMAL_COLOR = "#E76F51"
THRESHOLD_COLOR = "#343A40"


@dataclass(frozen=True)
class ScoreData:
    """Validated scores loaded from one evaluation CSV."""

    rows: list[dict[str, str]]
    labels: np.ndarray
    raw_scores: np.ndarray
    score_column: str
    label_column: str
    level: str


def _existing_path(value: str, *, description: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{description} does not exist: {path}")
    return path


def _parse_filters(values: Sequence[str]) -> list[tuple[str, str]]:
    filters: list[tuple[str, str]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Invalid --where value {value!r}; expected COLUMN=VALUE")
        column, expected = value.split("=", 1)
        column = column.strip()
        if not column:
            raise ValueError(f"Invalid --where value {value!r}; column is empty")
        filters.append((column, expected.strip()))
    return filters


def _infer_columns(
    fieldnames: Sequence[str], score_column: str | None, label_column: str | None
) -> tuple[str, str, str]:
    fields = set(fieldnames)
    if score_column is None:
        if "study_score" in fields:
            score_column, level = "study_score", "study"
        elif "anomaly_score" in fields:
            score_column, level = "anomaly_score", "image"
        else:
            raise ValueError(
                "Cannot infer the score column. Expected 'anomaly_score' or "
                "'study_score'; alternatively pass --score-column."
            )
    else:
        level = "study" if score_column == "study_score" else "image"
    if label_column is None:
        label_column = "label"
    missing = [name for name in (score_column, label_column) if name not in fields]
    if missing:
        raise ValueError(f"CSV is missing required column(s): {missing}")
    return score_column, label_column, level


def load_score_csv(
    path: str | Path,
    *,
    score_column: str | None = None,
    label_column: str | None = None,
    normal_label: str = "0",
    abnormal_label: str = "1",
    filters: Sequence[tuple[str, str]] = (),
) -> ScoreData:
    """Load and validate binary labels and finite scores from an evaluation CSV."""

    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Score CSV does not exist: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {csv_path}")
        score_column, label_column, level = _infer_columns(
            reader.fieldnames, score_column, label_column
        )
        unknown_filters = [column for column, _ in filters if column not in reader.fieldnames]
        if unknown_filters:
            raise ValueError(f"CSV is missing filter column(s): {unknown_filters}")
        rows = [
            dict(row)
            for row in reader
            if all(str(row.get(column, "")).strip() == expected for column, expected in filters)
        ]

    if not rows:
        raise ValueError("No rows remain after loading/filtering the score CSV")

    normal_key = str(normal_label).strip().casefold()
    abnormal_key = str(abnormal_label).strip().casefold()
    if normal_key == abnormal_key:
        raise ValueError("--normal-label and --abnormal-label must differ")

    labels: list[int] = []
    scores: list[float] = []
    for row_number, row in enumerate(rows, start=2):
        raw_label = str(row[label_column]).strip().casefold()
        if raw_label == normal_key:
            labels.append(0)
        elif raw_label == abnormal_key:
            labels.append(1)
        else:
            raise ValueError(
                f"Unexpected label {row[label_column]!r} at CSV row {row_number}; "
                f"expected {normal_label!r} or {abnormal_label!r}"
            )
        try:
            score = float(row[score_column])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid score {row[score_column]!r} at CSV row {row_number}"
            ) from exc
        if not math.isfinite(score):
            raise ValueError(f"Non-finite score at CSV row {row_number}: {score}")
        scores.append(score)

    label_array = np.asarray(labels, dtype=np.int64)
    score_array = np.asarray(scores, dtype=np.float64)
    counts = np.bincount(label_array, minlength=2)
    if np.any(counts == 0):
        raise ValueError(
            "Both classes are required for a comparison histogram; "
            f"found normal={int(counts[0])}, abnormal={int(counts[1])}"
        )
    return ScoreData(
        rows=rows,
        labels=label_array,
        raw_scores=score_array,
        score_column=score_column,
        label_column=label_column,
        level=level,
    )


def normalize_scores(
    scores: np.ndarray, mode: str
) -> tuple[np.ndarray, dict[str, float | str | bool]]:
    """Normalize scores with explicit, serializable transform parameters."""

    values = np.asarray(scores, dtype=np.float64)
    if mode == "none":
        return values.copy(), {
            "mode": mode,
            "lower": float(np.min(values)),
            "upper": float(np.max(values)),
            "constant_input": bool(np.ptp(values) == 0.0),
        }
    if mode == "minmax":
        lower, upper = float(np.min(values)), float(np.max(values))
        clipped = values
    elif mode == "robust-minmax":
        lower, upper = (float(x) for x in np.percentile(values, [1.0, 99.0]))
        clipped = np.clip(values, lower, upper)
    else:
        raise ValueError(f"Unsupported normalization: {mode}")

    span = upper - lower
    constant = bool(not math.isfinite(span) or span <= np.finfo(np.float64).eps)
    normalized = np.zeros_like(values) if constant else (clipped - lower) / span
    return normalized, {
        "mode": mode,
        "lower": lower,
        "upper": upper,
        "constant_input": constant,
    }


def _transform_scalar(value: float, transform: Mapping[str, Any]) -> float:
    if transform["mode"] == "none":
        return float(value)
    lower, upper = float(transform["lower"]), float(transform["upper"])
    if bool(transform["constant_input"]):
        return 0.0
    return float(np.clip((value - lower) / (upper - lower), 0.0, 1.0))


def _histogram_edges(scores: np.ndarray, bins: str) -> np.ndarray:
    if bins != "fd":
        try:
            count = int(bins)
        except ValueError as exc:
            raise ValueError("--bins must be 'fd' or a positive integer") from exc
        if count <= 0:
            raise ValueError("--bins must be positive")
        return np.histogram_bin_edges(scores, bins=count)

    edges = np.histogram_bin_edges(scores, bins="fd")
    count = int(np.clip(len(edges) - 1, 10, 80))
    minimum, maximum = float(np.min(scores)), float(np.max(scores))
    if minimum == maximum:
        padding = max(abs(minimum) * 0.05, 0.5)
        minimum, maximum = minimum - padding, maximum + padding
    return np.linspace(minimum, maximum, count + 1)


def _class_statistics(values: np.ndarray) -> dict[str, float | int]:
    q1, median, q3 = np.percentile(values, [25.0, 50.0, 75.0])
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        "median": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _cohens_d(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Return the pooled-SD standardized abnormal-minus-normal mean gap."""

    normal = scores[labels == 0]
    abnormal = scores[labels == 1]
    degrees_of_freedom = normal.size + abnormal.size - 2
    if normal.size < 2 or abnormal.size < 2 or degrees_of_freedom <= 0:
        return None
    pooled_variance = (
        (normal.size - 1) * np.var(normal, ddof=1)
        + (abnormal.size - 1) * np.var(abnormal, ddof=1)
    ) / degrees_of_freedom
    if not math.isfinite(float(pooled_variance)) or pooled_variance <= np.finfo(np.float64).eps:
        return None
    return float((np.mean(abnormal) - np.mean(normal)) / np.sqrt(pooled_variance))


def _bootstrap_auc_ci(
    labels: np.ndarray, scores: np.ndarray, iterations: int, seed: int
) -> tuple[float, float] | None:
    if iterations <= 0:
        return None
    rng = np.random.default_rng(seed)
    normal = np.flatnonzero(labels == 0)
    abnormal = np.flatnonzero(labels == 1)
    estimates = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        sampled = np.concatenate(
            [
                rng.choice(normal, size=normal.size, replace=True),
                rng.choice(abnormal, size=abnormal.size, replace=True),
            ]
        )
        estimates[index] = roc_auc_score(labels[sampled], scores[sampled])
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def compute_statistics(
    labels: np.ndarray,
    raw_scores: np.ndarray,
    plot_scores: np.ndarray,
    edges: np.ndarray,
    transform: Mapping[str, Any],
    *,
    bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Compute discrimination, operating-point, and distribution-separation metrics."""

    auc = float(roc_auc_score(labels, raw_scores))
    ap = float(average_precision_score(labels, raw_scores))
    fpr, tpr, thresholds = roc_curve(labels, raw_scores)
    finite = np.isfinite(thresholds)
    if np.any(finite):
        candidate_indices = np.flatnonzero(finite)
        best = int(candidate_indices[np.argmax((tpr - fpr)[finite])])
        threshold_raw = float(thresholds[best])
        sensitivity = float(tpr[best])
        specificity = float(1.0 - fpr[best])
    else:
        threshold_raw = float(np.max(raw_scores))
        sensitivity, specificity = 0.0, 1.0

    normal_hist, _ = np.histogram(plot_scores[labels == 0], bins=edges)
    abnormal_hist, _ = np.histogram(plot_scores[labels == 1], bins=edges)
    normal_prob = normal_hist / normal_hist.sum()
    abnormal_prob = abnormal_hist / abnormal_hist.sum()
    overlap = float(np.minimum(normal_prob, abnormal_prob).sum())
    hellinger = float(
        np.sqrt(max(0.0, 1.0 - np.sqrt(normal_prob * abnormal_prob).sum()))
    )

    ci = _bootstrap_auc_ci(labels, raw_scores, bootstrap, seed)
    return {
        "auroc": auc,
        "auroc_ci_95": list(ci) if ci else None,
        "average_precision": ap,
        "youden_threshold_raw": threshold_raw,
        "youden_threshold_plot": _transform_scalar(threshold_raw, transform),
        "sensitivity_at_youden": sensitivity,
        "specificity_at_youden": specificity,
        "histogram_overlap_coefficient": overlap,
        "histogram_hellinger_distance": hellinger,
        "cohens_d": _cohens_d(labels, raw_scores),
        "normal_raw": _class_statistics(raw_scores[labels == 0]),
        "abnormal_raw": _class_statistics(raw_scores[labels == 1]),
    }


def plot_histogram(
    labels: np.ndarray,
    scores: np.ndarray,
    edges: np.ndarray,
    statistics: Mapping[str, Any],
    *,
    title: str,
    xlabel: str,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[Path]:
    """Render class-normalized, shared-bin overlaid histograms."""

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(8.6, 5.4), constrained_layout=True)
    normal = scores[labels == 0]
    abnormal = scores[labels == 1]
    normal_weights = np.full(normal.size, 100.0 / normal.size)
    abnormal_weights = np.full(abnormal.size, 100.0 / abnormal.size)

    ax.hist(
        normal,
        bins=edges,
        weights=normal_weights,
        color=NORMAL_COLOR,
        edgecolor=NORMAL_COLOR,
        linewidth=1.4,
        alpha=0.32,
        label=f"Normal (n={normal.size:,})",
    )
    ax.hist(
        abnormal,
        bins=edges,
        weights=abnormal_weights,
        color=ABNORMAL_COLOR,
        edgecolor=ABNORMAL_COLOR,
        linewidth=1.4,
        alpha=0.32,
        label=f"Abnormal (n={abnormal.size:,})",
    )
    ax.hist(normal, bins=edges, weights=normal_weights, histtype="step", color=NORMAL_COLOR, linewidth=1.8)
    ax.hist(abnormal, bins=edges, weights=abnormal_weights, histtype="step", color=ABNORMAL_COLOR, linewidth=1.8)

    normal_median = float(np.median(normal))
    abnormal_median = float(np.median(abnormal))
    threshold = float(statistics["youden_threshold_plot"])
    ax.axvline(normal_median, color=NORMAL_COLOR, linestyle=":", linewidth=1.6)
    ax.axvline(abnormal_median, color=ABNORMAL_COLOR, linestyle=":", linewidth=1.6)
    ax.axvline(
        threshold,
        color=THRESHOLD_COLOR,
        linestyle="--",
        linewidth=1.5,
        label="Youden threshold",
    )

    cohens_d = statistics.get("cohens_d")
    cohens_d_text = "undefined" if cohens_d is None else f"{cohens_d:.3f}"
    summary = (
        f"AUROC = {statistics['auroc']:.3f}\n"
        f"AP = {statistics['average_precision']:.3f}\n"
        f"Overlap = {statistics['histogram_overlap_coefficient']:.3f}\n"
        f"Cohen's d = {cohens_d_text}"
    )
    ax.text(
        0.98,
        0.96,
        summary,
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#D9D9D9", "alpha": 0.92},
    )
    ax.set_title(title, loc="left", fontweight="semibold", pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Within-class frequency (%)")
    ax.grid(axis="y", color="#D8DEE4", linewidth=0.8, alpha=0.65)
    ax.set_axisbelow(True)
    ax.set_xlim(float(edges[0]), float(edges[-1]))
    ax.legend(loc="upper left", frameon=False)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for extension in formats:
        output = output_stem.with_suffix(f".{extension}")
        save_kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if extension.lower() == "png":
            save_kwargs["dpi"] = dpi
        fig.savefig(output, **save_kwargs)
        outputs.append(output)
    plt.close(fig)
    return outputs


def _write_selected_scores(path: Path, data: ScoreData, plot_scores: np.ndarray) -> None:
    fieldnames = [*data.rows[0].keys(), "plot_score"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row, plot_score in zip(data.rows, plot_scores):
            writer.writerow({**row, "plot_score": f"{float(plot_score):.12g}"})


def _resolve_input_path(value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    direct = path.resolve()
    if direct.exists():
        return direct
    return (METHOD_ROOT / path).resolve()


def run_checkpoint_inference(args: argparse.Namespace, output_dir: Path) -> Path:
    """Run run.py evaluation and return the generated score CSV path."""

    checkpoint = _existing_path(str(_resolve_input_path(args.checkpoint)), description="Checkpoint")
    config = _existing_path(str(_resolve_input_path(args.config)), description="Config")
    data_root = _resolve_input_path(args.data_root)
    if not data_root.is_dir():
        raise FileNotFoundError(f"Data root does not exist: {data_root}")

    inference_dir = output_dir / "inference"
    command = [
        sys.executable,
        str(METHOD_ROOT / "run.py"),
        "--phase",
        "test",
        "--config",
        str(config),
        "--data_root",
        str(data_root),
        "--checkpoint",
        str(checkpoint),
        "--output_dir",
        str(inference_dir),
        "--device",
        args.device,
        "--gpu",
        str(args.gpu),
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(args.num_workers),
    ]
    if args.no_nrrs:
        command.append("--no-use_nrrs")
    else:
        if not args.nrrs_stats:
            raise ValueError("--nrrs-stats is required unless --no-nrrs is used")
        nrrs_stats = _existing_path(
            str(_resolve_input_path(args.nrrs_stats)), description="NRRS statistics"
        )
        command.extend(["--nrrs_stats", str(nrrs_stats)])

    print("Running NRRD evaluation to generate anomaly scores...")
    subprocess.run(command, cwd=METHOD_ROOT, check=True)

    if args.level == "study":
        score_csv = inference_dir / "study_scores.csv"
    elif args.level == "image":
        score_csv = inference_dir / "image_scores.csv"
    else:
        study_csv = inference_dir / "study_scores.csv"
        score_csv = study_csv if study_csv.is_file() else inference_dir / "image_scores.csv"
    if not score_csv.is_file():
        raise FileNotFoundError(f"Evaluation did not produce the expected score CSV: {score_csv}")
    return score_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot normal vs. abnormal anomaly-score histograms from an "
            "evaluation CSV or trained checkpoint."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--scores-csv", help="Existing image_scores.csv or study_scores.csv")
    source.add_argument("--checkpoint", help="Trained NRRD checkpoint (e.g., checkpoint_epoch.pth)")

    inference = parser.add_argument_group("checkpoint inference")
    inference.add_argument("--config", help="Method JSON config (required with --checkpoint)")
    inference.add_argument("--data-root", help="Dataset root (required with --checkpoint)")
    inference.add_argument("--nrrs-stats", help="Training-split NRRS statistics file")
    inference.add_argument("--no-nrrs", action="store_true", help="Disable NRRS during inference")
    inference.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    inference.add_argument("--gpu", type=int, default=0)
    inference.add_argument("--batch-size", type=int, default=32)
    inference.add_argument("--num-workers", type=int, default=0)
    inference.add_argument(
        "--level",
        choices=("auto", "image", "study"),
        default="auto",
        help="For MURA, auto prefers the primary study-level scores",
    )

    data = parser.add_argument_group("CSV columns and filtering")
    data.add_argument("--score-column", help="Auto: anomaly_score or study_score")
    data.add_argument("--label-column", help="Default: label")
    data.add_argument("--normal-label", default="0")
    data.add_argument("--abnormal-label", default="1")
    data.add_argument(
        "--where",
        action="append",
        default=[],
        metavar="COLUMN=VALUE",
        help="Exact row filter; repeatable, e.g. --where body_part=XR_WRIST",
    )

    figure = parser.add_argument_group("figure")
    figure.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    figure.add_argument("--output-name", default="anomaly_score_histogram")
    figure.add_argument("--title", default="Anomaly Score Distribution")
    figure.add_argument(
        "--normalization",
        choices=("none", "minmax", "robust-minmax"),
        default="minmax",
        help="robust-minmax clips at pooled 1st/99th percentiles",
    )
    figure.add_argument(
        "--bins",
        default="30",
        help="Fixed bin count (default: 30); use 'fd' only for exploratory plots",
    )
    figure.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=("png", "pdf"))
    figure.add_argument("--dpi", type=int, default=300)
    figure.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        help="Optional AUROC CI iterations saved to JSON only; 0 disables",
    )
    figure.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.bootstrap < 0 or args.dpi <= 0 or args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("--bootstrap/--num-workers must be non-negative; --dpi/--batch-size must be positive")
    if args.checkpoint and (not args.config or not args.data_root):
        raise ValueError("--config and --data-root are required with --checkpoint")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    filters = _parse_filters(args.where)
    score_csv = (
        run_checkpoint_inference(args, output_dir)
        if args.checkpoint
        else _existing_path(str(_resolve_input_path(args.scores_csv)), description="Score CSV")
    )
    data = load_score_csv(
        score_csv,
        score_column=args.score_column,
        label_column=args.label_column,
        normal_label=args.normal_label,
        abnormal_label=args.abnormal_label,
        filters=filters,
    )
    plot_scores, transform = normalize_scores(data.raw_scores, args.normalization)
    edges = _histogram_edges(plot_scores, args.bins)
    statistics = compute_statistics(
        data.labels,
        data.raw_scores,
        plot_scores,
        edges,
        transform,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )

    if args.normalization == "none":
        xlabel = "Anomaly score"
    elif args.normalization == "minmax":
        xlabel = "Normalized anomaly score (min-max)"
    else:
        xlabel = "Normalized anomaly score (1st-99th percentile)"
    output_stem = output_dir / args.output_name
    figures = plot_histogram(
        data.labels,
        plot_scores,
        edges,
        statistics,
        title=args.title,
        xlabel=xlabel,
        output_stem=output_stem,
        formats=args.formats,
        dpi=args.dpi,
    )

    summary = {
        "source_csv": str(score_csv),
        "level": data.level,
        "score_column": data.score_column,
        "label_column": data.label_column,
        "filters": dict(filters),
        "normalization": transform,
        "histogram_bins": int(len(edges) - 1),
        "histogram_edges": [float(value) for value in edges],
        "bootstrap_iterations": int(args.bootstrap),
        "seed": int(args.seed),
        **statistics,
    }
    summary_path = output_stem.with_name(output_stem.name + "_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    selected_path = output_stem.with_name(output_stem.name + "_scores.csv")
    _write_selected_scores(selected_path, data, plot_scores)

    print(f"Loaded {len(data.rows):,} {data.level}-level scores from: {score_csv}")
    print(
        f"Normal={int(np.sum(data.labels == 0)):,}, "
        f"Abnormal={int(np.sum(data.labels == 1)):,}, "
        f"AUROC={statistics['auroc']:.4f}, AP={statistics['average_precision']:.4f}"
    )
    for figure in figures:
        print(f"Saved figure: {figure}")
    print(f"Saved statistics: {summary_path}")
    print(f"Saved plotted scores: {selected_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
