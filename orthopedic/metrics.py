"""Robust image and MURA study-level metrics."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from orthopedic import MURA_BODY_PARTS


def compute_binary_metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    *,
    context: str,
    strict_single_class: bool,
) -> dict[str, Any]:
    if len(labels) != len(scores):
        raise ValueError(
            f"{context}: label/score length mismatch: {len(labels)} != {len(scores)}"
        )
    if not labels:
        reason = f"{context}: test set is empty"
        if strict_single_class:
            raise ValueError(reason)
        return {
            "auroc": None,
            "ap": None,
            "counts": {"normal": 0, "abnormal": 0, "total": 0},
            "reason": reason,
        }
    label_array = np.asarray(labels, dtype=np.int64)
    score_array = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(score_array).all():
        bad = np.flatnonzero(~np.isfinite(score_array))[:10].tolist()
        raise ValueError(f"{context}: anomaly score contains NaN/Inf at rows {bad}")
    unique = np.unique(label_array)
    counts = {
        "normal": int(np.sum(label_array == 0)),
        "abnormal": int(np.sum(label_array == 1)),
        "total": len(label_array),
    }
    if not set(unique.tolist()).issubset({0, 1}):
        raise ValueError(f"{context}: labels must be 0/1, got {unique.tolist()}")
    if len(unique) != 2:
        reason = (
            f"{context}: AUROC/AP require both classes; "
            f"normal={counts['normal']}, abnormal={counts['abnormal']}"
        )
        if strict_single_class:
            raise ValueError(reason)
        return {"auroc": None, "ap": None, "counts": counts, "reason": reason}
    return {
        "auroc": float(roc_auc_score(label_array, score_array)),
        "ap": float(average_precision_score(label_array, score_array)),
        "counts": counts,
        "reason": None,
    }


def aggregate_study_scores(
    image_rows: Sequence[Mapping[str, Any]], aggregation: str = "mean"
) -> list[dict[str, Any]]:
    if aggregation != "mean":
        raise ValueError("MURA study-level aggregation must be 'mean'")
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row_number, row in enumerate(image_rows):
        study_id = str(row.get("study_id") or "")
        if not study_id:
            raise ValueError(f"image_scores row {row_number} has empty study_id")
        body_part = str(row.get("body_part") or "")
        if not body_part:
            raise ValueError(f"image_scores row {row_number} has empty body_part")
        score = float(row["anomaly_score"])
        if not math.isfinite(score):
            raise ValueError(f"image_scores row {row_number} has NaN/Inf anomaly_score")
        groups[(body_part, study_id)].append(row)

    output: list[dict[str, Any]] = []
    for body_part, study_id in sorted(groups):
        rows = groups[(body_part, study_id)]
        labels = {int(row["label"]) for row in rows}
        patients = {str(row["patient_id"]) for row in rows}
        if len(labels) != 1:
            raise ValueError(f"Study label conflict for {study_id}: {sorted(labels)}")
        if len(patients) != 1:
            raise ValueError(f"Study patient conflict for {study_id}: {sorted(patients)}")
        scores = [float(row["anomaly_score"]) for row in rows]
        output.append(
            {
                "study_id": study_id,
                "patient_id": next(iter(patients)),
                "body_part": body_part,
                "label": next(iter(labels)),
                "num_views": len(rows),
                "view_count": len(rows),
                "aggregation": aggregation,
                "study_score": float(np.mean(np.asarray(scores, dtype=np.float64))),
                "image_ids": json.dumps(
                    [str(row["image_id"]) for row in rows],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                "image_paths": json.dumps(
                    [str(row["image_path"]) for row in rows],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            }
        )
    if sum(int(row["num_views"]) for row in output) != len(image_rows):
        raise ValueError("Study aggregation view counts do not match image_scores rows")
    return output


def compute_mura_metrics(
    image_rows: Sequence[Mapping[str, Any]],
    study_rows: Sequence[Mapping[str, Any]],
    *,
    split_mode: str,
) -> dict[str, Any]:
    image_overall = compute_binary_metrics(
        [int(row["label"]) for row in image_rows],
        [float(row["anomaly_score"]) for row in image_rows],
        context="MURA overall image",
        strict_single_class=True,
    )
    image_overall["role"] = "auxiliary_for_mura"
    study_overall = compute_binary_metrics(
        [int(row["label"]) for row in study_rows],
        [float(row["study_score"]) for row in study_rows],
        context="MURA overall study",
        strict_single_class=True,
    )
    study_overall["overall_type"] = "micro"
    study_overall["aggregation"] = "mean"
    expected_parts = list(
        MURA_BODY_PARTS if split_mode == "mura_all_uad" else ("XR_WRIST",)
    )
    per_body_part: dict[str, Any] = {}
    for body_part in expected_parts:
        body_images = [row for row in image_rows if row["body_part"] == body_part]
        body_studies = [row for row in study_rows if row["body_part"] == body_part]
        per_body_part[body_part] = {
            "image": compute_binary_metrics(
                [int(row["label"]) for row in body_images],
                [float(row["anomaly_score"]) for row in body_images],
                context=f"{body_part} image",
                strict_single_class=False,
            ),
            "study": compute_binary_metrics(
                [int(row["label"]) for row in body_studies],
                [float(row["study_score"]) for row in body_studies],
                context=f"{body_part} study",
                strict_single_class=False,
            ),
        }

    macro: dict[str, Any] | None
    if split_mode == "mura_all_uad":
        unavailable = [
            part
            for part in expected_parts
            if per_body_part[part]["study"]["auroc"] is None
            or per_body_part[part]["study"]["ap"] is None
        ]
        if unavailable:
            macro = {
                "study_auroc": None,
                "study_ap": None,
                "reason": (
                    "MURA-All macro evaluation requires all seven body parts to be computable; "
                    f"unavailable={unavailable}"
                ),
                "excluded_parts": unavailable,
            }
        else:
            macro = {
                "study_auroc": float(
                    np.mean([per_body_part[part]["study"]["auroc"] for part in expected_parts])
                ),
                "study_ap": float(
                    np.mean([per_body_part[part]["study"]["ap"] for part in expected_parts])
                ),
                "reason": None,
                "excluded_parts": [],
            }
    else:
        macro = None
    return {
        "image": image_overall,
        "study": study_overall,
        "per_body_part": per_body_part,
        "macro": macro,
    }


def compute_graz_metrics(
    image_rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    overall = compute_binary_metrics(
        [int(row["label"]) for row in image_rows],
        [float(row["anomaly_score"]) for row in image_rows],
        context="GRAZ overall image",
        strict_single_class=True,
    )
    normal_rows = [row for row in image_rows if int(row["label"]) == 0]
    pathology_types = sorted(
        {
            pathology
            for row in image_rows
            for pathology in row.get("pathology_types_list", [])
        }
    )
    per_pathology: dict[str, Any] = {}
    for pathology in pathology_types:
        positive_rows = [
            row
            for row in image_rows
            if pathology in row.get("pathology_types_list", [])
        ]
        subset = normal_rows + positive_rows
        result = compute_binary_metrics(
            [0] * len(normal_rows) + [1] * len(positive_rows),
            [float(row["anomaly_score"]) for row in subset],
            context=f"GRAZ {pathology} one-vs-normal",
            strict_single_class=False,
        )
        if len(positive_rows) < 2:
            result = {
                "auroc": None,
                "ap": None,
                "counts": result["counts"],
                "reason": f"Fewer than 2 positive images for pathology={pathology}",
            }
        per_pathology[pathology] = result
    return {"image": overall, "per_pathology_type": per_pathology, "study": None}
