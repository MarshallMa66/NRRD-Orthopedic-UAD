"""Dataset labeling, exclusion, and subgroup integrity audit for GRAZPEDWRI-DX."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SUBGROUP_NAMES = (
    "Bone Anomaly",
    "Bone Lesion",
    "Foreign Body",
    "Fracture",
    "Metal",
    "Periosteal Reaction",
    "Pronator Sign",
    "Soft Tissue",
)
CLASSES = {name.lower().replace(" ", ""): name for name in SUBGROUP_NAMES}
EXTRA_CSV_FIELDS = {
    "ao_classification": "ao_classification_present",
    "cast": "cast",
    "metal": "metal_csv",
    "osteopenia": "osteopenia",
    "fracture_visible": "fracture_csv",
}


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, header: Sequence[str], body: Sequence[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(body)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _md_line(row: Sequence[Any]) -> str:
    return "| " + " | ".join(map(str, row)) + " |"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="GRAZPEDWRI-DX archive root containing dataset.csv, images_part*, folder_structure/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where audit CSV/Markdown/LaTeX tables will be written",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "splits" / "orthopedic" / "grazpedwri_ra" / "split_manifest.json",
        help="GRAZPEDWRI-DX split_manifest.json path",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=None,
        help="Optional metrics.json to cross-check subgroup normal/abnormal counts",
    )
    parser.add_argument(
        "--image-scores",
        type=Path,
        default=None,
        help="Optional image_scores.csv to cross-check test IDs, labels, and pathology tags",
    )
    return parser


def run_audit(
    *,
    data_root: Path,
    manifest_path: Path,
    output_dir: Path,
    metrics_json: Path | None = None,
    image_scores_csv: Path | None = None,
) -> dict[str, Any]:
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    train, test = manifest["train"], manifest["test"]
    records = {record["image_id"]: record for record in train + test}
    if len(records) != len(train) + len(test):
        raise ValueError("Duplicate image_id across train and test in manifest")

    for key in ("patient_id", "study_id", "image_id", "image_path"):
        overlap = {record[key] for record in train} & {record[key] for record in test}
        if overlap:
            raise ValueError(f"Train/test overlap detected on {key}: {len(overlap)} items")

    if image_scores_csv is not None:
        scores = _read_csv_rows(image_scores_csv)
        if len(scores) != len(test) or {r["image_id"] for r in scores} != {r["image_id"] for r in test}:
            raise ValueError("image_scores.csv does not match test manifest image_ids")
        for row in scores:
            orig = records[row["image_id"]]
            if int(row["label"]) != orig["label"] or json.loads(row["pathology_types"] or "[]") != orig["pathology_types"]:
                raise ValueError(f"Score row mismatch for {row['image_id']}")

    saved_metrics = json.loads(metrics_json.read_bytes()) if metrics_json is not None else None

    src_files = manifest["source_files"]
    csv_bytes = (data_root / "dataset.csv").read_bytes()
    if _sha256_bytes(csv_bytes) != src_files[0]["sha256"]:
        raise ValueError("dataset.csv SHA-256 does not match manifest source_files")

    meta = _read_csv_rows(data_root / "dataset.csv")
    images = list(data_root.glob("images_part*/*.png"))
    by_id = {path.stem: path for path in images}
    xml_dir = data_root / "folder_structure" / "pascalvoc"
    xml_files = list(xml_dir.glob("*.xml"))
    if not (len(images) == len(meta) == len(by_id) == len(xml_files) == 20327):
        raise ValueError(
            f"Unexpected GRAZPEDWRI-DX counts: images={len(images)}, csv={len(meta)}, xml={len(xml_files)}"
        )
    if {row["filestem"] for row in meta} != set(by_id):
        raise ValueError("Mismatch between dataset.csv filestems and PNG image stems")

    patient_flags: dict[str, set[bool]] = defaultdict(set)
    eligible: dict[str, tuple[str, set[str]]] = {}
    uncertain: list[str] = []
    xml_hashes: list[list[Any]] = []
    observed_values: dict[str, set[str]] = defaultdict(set)

    for row in meta:
        cleaned = {key: (value or "").strip() for key, value in row.items()}
        image_id, patient_id = cleaned["filestem"], cleaned["patient_id"]
        xml_path = xml_dir / f"{image_id}.xml"
        data = xml_path.read_bytes()
        xml_hashes.append([xml_path.name, len(data), _sha256_bytes(data)])
        annotated = {
            (obj.findtext("name") or "").strip().lower()
            for obj in ET.fromstring(data).findall("object")
        }
        if not annotated <= (CLASSES.keys() | {"text", "axis"}):
            raise ValueError(f"Unexpected XML classes in {xml_path}: {annotated}")
        signals = (annotated & CLASSES.keys()) | {
            tag for field, tag in EXTRA_CSV_FIELDS.items() if cleaned[field]
        }
        for field in EXTRA_CSV_FIELDS:
            observed_values[field].add(cleaned[field])

        if cleaned["diagnosis_uncertain"] == "1":
            uncertain.append(patient_id)
            if image_id in records:
                raise ValueError(f"Uncertain image {image_id} should not appear in manifest")
            continue
        if cleaned["diagnosis_uncertain"] != "":
            raise ValueError(
                f"Unexpected diagnosis_uncertain value {cleaned['diagnosis_uncertain']!r} for {image_id}"
            )
        patient_flags[patient_id].add(bool(signals))
        eligible[image_id] = (patient_id, signals)
        if image_id in records:
            record = records[image_id]
            expected_rel = by_id[image_id].relative_to(data_root).as_posix()
            expected_study = f"graz::{patient_id}::study::{cleaned['study_number']}"
            if (record["image_path"], record["patient_id"], record["study_id"]) != (
                expected_rel,
                patient_id,
                expected_study,
            ):
                raise ValueError(f"Manifest metadata mismatch for {image_id}")
            if set(record["pathology_types"]) != signals or bool(record["label"]) != bool(signals):
                raise ValueError(f"Manifest label/signal mismatch for {image_id}")

    aggregate_hash = hashlib.sha256()
    for item in sorted(xml_hashes):
        aggregate_hash.update(json.dumps(item, separators=(",", ":")).encode("utf-8"))
    if aggregate_hash.hexdigest() != src_files[1]["sha256"]:
        raise ValueError("Pascal VOC aggregate SHA-256 does not match manifest source_files")

    strata: dict[str, list[str]] = defaultdict(list)
    for patient_id, labels in patient_flags.items():
        stratum = "mixed" if len(labels) == 2 else ("abnormal_only" if True in labels else "normal_only")
        strata[stratum].append(patient_id)

    patient_side: dict[str, str] = {}
    for stratum, patients in strata.items():
        def rank(patient: str) -> tuple[str, str]:
            return _sha256_bytes(f"{manifest['split_seed']}\0{stratum}\0{patient}".encode("utf-8")), patient

        for index, patient in enumerate(sorted(patients, key=rank)):
            patient_side[patient] = "train" if index < math.floor(0.8 * len(patients)) else "test"

    for part in ("train", "test"):
        expected_ids = {
            image_id
            for image_id, (patient_id, signals) in eligible.items()
            if patient_side[patient_id] == part and (part == "test" or not signals)
        }
        if expected_ids != {record["image_id"] for record in manifest[part]}:
            raise ValueError(f"Replayed {part} split does not match manifest")

    omitted_train_abnormal = len(eligible) - len(records)
    test_signals = {record["image_id"]: set(record["pathology_types"]) for record in test}
    normal_ids = {image_id for image_id, sig in test_signals.items() if not sig}
    abnormal_ids = test_signals.keys() - normal_ids
    groups = {
        tag: {image_id for image_id, sig in test_signals.items() if tag in sig}
        for tag in CLASSES.keys() | set(EXTRA_CSV_FIELDS.values())
    }
    eight_class_union = set.union(*(groups[tag] for tag in CLASSES))
    if not (
        eight_class_union <= abnormal_ids
        and (eight_class_union | set.union(*(groups[tag] for tag in EXTRA_CSV_FIELDS.values()))) == abnormal_ids
    ):
        raise ValueError("Test abnormal union invariant failed")

    output_dir.mkdir(parents=True, exist_ok=True)
    header = [
        "Abnormality subgroup",
        "Normal images",
        "Abnormal images",
        "Total images",
        "Abnormal proportion (%)",
    ]
    table: list[list[Any]] = []
    for tag, name in [("overall", "Overall"), *CLASSES.items()]:
        a_count = len(abnormal_ids if tag == "overall" else groups[tag])
        n_count = len(normal_ids)
        if saved_metrics is not None:
            counts = (saved_metrics["image"] if tag == "overall" else saved_metrics["per_pathology_type"][tag])["counts"]
            if counts != {"normal": n_count, "abnormal": a_count, "total": n_count + a_count}:
                raise ValueError(f"metrics.json count mismatch for {tag}")
        table.append([name, n_count, a_count, n_count + a_count, f"{100.0 * a_count / (n_count + a_count):.2f}"])

    stem = "abnormality_subgroup_statistics"
    _write_csv(output_dir / f"{stem}.csv", header, table)
    (output_dir / f"{stem}.md").write_text(
        "\n".join([_md_line(header), _md_line(["---"] + ["---:"] * 4), *map(_md_line, table)]) + "\n",
        encoding="utf-8",
    )
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Distribution of test images across abnormality subgroups in GRAZPEDWRI-DX.}",
        r"\begin{tabular}{lrrrr}\hline",
        r"Subgroup & Normal & Abnormal & Total & Abnormal (\%) \\ \hline",
        *[" & ".join(map(str, row)) + r" \\" for row in table],
        r"\hline\end{tabular}\par\smallskip",
        r"\parbox{0.94\linewidth}{\footnotesize Each subgroup includes all normal test images and images positive for the indicated spatial annotation. Subgroups can overlap. Percentages use the total in each row.}",
        r"\end{table}",
    ]
    (output_dir / f"{stem}.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    extra_rows = [
        [
            field,
            tag,
            len(groups[tag]),
            len(groups[tag] - eight_class_union),
            sum(sig == {tag} for sig in test_signals.values()),
        ]
        for field, tag in EXTRA_CSV_FIELDS.items()
    ]
    _write_csv(
        output_dir / "additional_abnormality_statistics.csv",
        ["CSV field", "Manifest signal", "All positive test images", "Positive without any of eight", "Sole positive signal"],
        extra_rows,
    )
    _write_csv(
        output_dir / "exclusion_statistics.csv",
        ["Criterion", "Condition", "Stage", "Independent images", "Sequential images"],
        [
            ["Diagnostic uncertainty", "stripped diagnosis_uncertain == 1 (string)", "Before patient split", len(uncertain), len(uncertain)],
            ["Integrity filtering", "Validation errors abort construction", "Input validation", 0, 0],
            ["Total unique excluded images", "Eligibility exclusions", "Before split", len(uncertain), len(uncertain)],
            ["Normal-only training selection", "Eligible abnormal image of training-side patient", "After split", omitted_train_abnormal, omitted_train_abnormal],
            ["Total absent from final manifest", "Eligibility exclusions plus training selection", "Final", len(meta) - len(records), len(meta) - len(records)],
        ],
    )

    return {
        "excluded_uncertain": len(uncertain),
        "uncertain_patient_sides": dict(Counter(patient_side.get(p, "unassigned") for p in uncertain)),
        "omitted_train_abnormal": omitted_train_abnormal,
        "test_normal": len(normal_ids),
        "test_abnormal": len(abnormal_ids),
        "test_total": len(test),
        "eight_class_union": len(eight_class_union),
        "extra_only": len(abnormal_ids - eight_class_union),
        "manifest_sha256": _sha256_bytes(manifest_bytes),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_audit(
        data_root=args.data_root.expanduser().resolve(),
        manifest_path=args.manifest.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
        metrics_json=args.metrics_json.expanduser().resolve() if args.metrics_json else None,
        image_scores_csv=args.image_scores.expanduser().resolve() if args.image_scores else None,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
