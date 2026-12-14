"""Portable manifest generation and strict validation for orthopedic datasets."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from PIL import Image

from orthopedic import MURA_BODY_PARTS, ORTHOPEDIC_MODES, PREPROCESSING_MODE, SCHEMA_VERSION

GRAZ_PATHOLOGY_CLASSES = {
    "boneanomaly",
    "bonelesion",
    "foreignbody",
    "fracture",
    "metal",
    "periostealreaction",
    "pronatorsign",
    "softtissue",
}
GRAZ_CSV_SIGNAL_MAP = {
    "cast": "cast",
    "osteopenia": "osteopenia",
    "fracture_visible": "fracture_csv",
    "metal": "metal_csv",
    "ao_classification": "ao_classification_present",
}
GRAZ_ORIGINAL_LABEL_FIELDS = (
    "ao_classification",
    "cast",
    "diagnosis_uncertain",
    "osteopenia",
    "fracture_visible",
    "metal",
)
MURA_IMAGE_RE = re.compile(
    r"^(?P<split>train|valid)/(?P<body>XR_[A-Z]+)/(?P<patient>patient\d+)/"
    r"(?P<study>study\d+)_(?P<status>positive|negative)/(?P<image>image\d+)\.png$",
    re.IGNORECASE,
)
MURA_STUDY_RE = re.compile(
    r"^(?P<split>train|valid)/(?P<body>XR_[A-Z]+)/(?P<patient>patient\d+)/"
    r"(?P<study>study\d+)_(?P<status>positive|negative)/?$",
    re.IGNORECASE,
)
REQUIRED_RECORD_FIELDS = {
    "image_path",
    "patient_id",
    "study_id",
    "image_id",
    "body_part",
    "label",
    "source_split",
    "dataset",
}


class ManifestValidationError(ValueError):
    """Raised when a manifest violates a hard protocol requirement."""


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_directory(path: Path, pattern: str = "*") -> tuple[str, int, int]:
    """Hash a directory as sorted relative-name/content-digest tuples."""
    files = sorted((item for item in path.glob(pattern) if item.is_file()), key=lambda p: p.name)
    with ThreadPoolExecutor(max_workers=min(16, max(1, os.cpu_count() or 1))) as executor:
        content_hashes = list(executor.map(sha256_file, files))
    digest = hashlib.sha256()
    total_size = 0
    for item, item_hash in zip(files, content_hashes):
        total_size += item.stat().st_size
        digest.update(_json_bytes([item.name, item.stat().st_size, item_hash]))
    return digest.hexdigest(), len(files), total_size


def _source_file_record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(root).as_posix(),
        "kind": "file",
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def _source_directory_record(path: Path, root: Path, pattern: str) -> dict[str, Any]:
    digest, file_count, size_bytes = sha256_directory(path, pattern)
    return {
        "path": path.relative_to(root).as_posix(),
        "kind": "directory_aggregate",
        "pattern": pattern,
        "sha256": digest,
        "file_count": file_count,
        "size_bytes": size_bytes,
    }


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path).expanduser().resolve()
    with manifest_path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ManifestValidationError(f"Manifest must contain a JSON object: {manifest_path}")
    return value


def save_manifest_bundle(manifest: Mapping[str, Any], output_path: str | Path) -> tuple[Path, Path]:
    output = Path(output_path).expanduser().resolve()
    statistics_path = output.with_name("split_statistics.json")
    _write_json_atomic(output, dict(manifest))
    _write_json_atomic(statistics_path, manifest["statistics"])
    return output, statistics_path


def _strip_mura_prefix(raw: str) -> str:
    value = str(raw).strip().replace("\\", "/").lstrip("./")
    if value.lower().startswith("mura-v1.1/"):
        value = value[len("MURA-v1.1/") :]
    return value.rstrip("/")


def _read_single_column_csv(path: Path) -> list[str]:
    rows: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if not row or not row[0].strip():
                continue
            rows.append(row[0].strip())
    return rows


def _read_mura_study_labels(path: Path) -> dict[str, int]:
    labels: dict[str, int] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row_number, row in enumerate(csv.reader(handle), start=1):
            if len(row) < 2:
                raise ManifestValidationError(f"{path}:{row_number}: expected path,label")
            study_path = _strip_mura_prefix(row[0])
            try:
                label = int(row[1])
            except ValueError as exc:
                raise ManifestValidationError(
                    f"{path}:{row_number}: invalid numeric label {row[1]!r}"
                ) from exc
            if label not in (0, 1):
                raise ManifestValidationError(f"{path}:{row_number}: label must be 0/1")
            previous = labels.setdefault(study_path, label)
            if previous != label:
                raise ManifestValidationError(
                    f"{path}:{row_number}: conflicting study label for {study_path}"
                )
    return labels


def _parse_mura_image_path(raw: str) -> dict[str, str]:
    relative = _strip_mura_prefix(raw)
    match = MURA_IMAGE_RE.fullmatch(relative)
    if not match:
        raise ManifestValidationError(f"Cannot parse MURA image path: {raw!r}")
    parsed = {key: value for key, value in match.groupdict().items()}
    parsed["split"] = parsed["split"].lower()
    parsed["body"] = parsed["body"].upper()
    parsed["patient"] = parsed["patient"].lower()
    parsed["study"] = parsed["study"].lower()
    parsed["status"] = parsed["status"].lower()
    parsed["image"] = parsed["image"].lower()
    parsed["relative"] = relative
    parsed["study_path"] = str(PurePosixPath(relative).parent)
    return parsed


def _mura_record(parsed: Mapping[str, str], label: int) -> dict[str, Any]:
    expected = 1 if parsed["status"] == "positive" else 0
    if label != expected:
        raise ManifestValidationError(
            f"MURA path label conflicts with study label: {parsed['relative']}"
        )
    study_dir = PurePosixPath(parsed["relative"]).parent.name
    return {
        "image_path": parsed["relative"],
        "patient_id": parsed["patient"],
        "study_id": f"mura::{parsed['body']}::{parsed['patient']}::{study_dir}",
        "image_id": (
            f"mura::{parsed['body']}::{parsed['patient']}::{study_dir}::{parsed['image']}"
        ),
        "body_part": parsed["body"],
        "label": int(label),
        "label_source": "inherited_from_official_study_label",
        "source_split": f"official_{parsed['split']}",
        "dataset": "mura",
    }


def _count_label_group(records: Sequence[Mapping[str, Any]], label: int) -> dict[str, int]:
    selected = [record for record in records if int(record["label"]) == label]
    return {
        "patients": len({str(record["patient_id"]) for record in selected}),
        "studies": len({str(record["study_id"]) for record in selected}),
        "images": len(selected),
    }


def _views_distribution(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    views = Counter(str(record["study_id"]) for record in records)
    values = list(views.values())
    frequency = Counter(values)
    if not values:
        return {
            "study_count": 0,
            "frequency": {},
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
        }
    return {
        "study_count": len(values),
        "frequency": {str(key): frequency[key] for key in sorted(frequency)},
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
        "median": statistics.median(values),
    }


def compute_statistics(
    train_records: Sequence[Mapping[str, Any]],
    test_records: Sequence[Mapping[str, Any]],
    *,
    excluded: Mapping[str, int] | None = None,
    conflicting_raw_signals: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    all_records = list(train_records) + list(test_records)
    train_paths = [str(record["image_path"]) for record in train_records]
    test_paths = [str(record["image_path"]) for record in test_records]
    all_path_counts = Counter(path.casefold() for path in train_paths + test_paths)
    train_patients = {str(record["patient_id"]) for record in train_records}
    test_patients = {str(record["patient_id"]) for record in test_records}
    train_studies = {str(record["study_id"]) for record in train_records}
    test_studies = {str(record["study_id"]) for record in test_records}
    train_images = {str(record["image_id"]) for record in train_records}
    test_images = {str(record["image_id"]) for record in test_records}

    body_parts: dict[str, Any] = {}
    for body_part in sorted({str(record["body_part"]) for record in all_records}):
        body_parts[body_part] = {}
        for split_name, records in (("train", train_records), ("test", test_records)):
            subset = [record for record in records if record["body_part"] == body_part]
            body_parts[body_part][split_name] = {
                "normal": _count_label_group(subset, 0),
                "abnormal": _count_label_group(subset, 1),
                "total_images": len(subset),
            }

    pathology_stats: dict[str, Any] = {}
    pathology_names = sorted(
        {
            str(pathology)
            for record in all_records
            for pathology in record.get("pathology_types", [])
        }
    )
    for pathology in pathology_names:
        pathology_stats[pathology] = {}
        for split_name, records in (("train", train_records), ("test", test_records)):
            subset = [
                record for record in records if pathology in record.get("pathology_types", [])
            ]
            pathology_stats[pathology][split_name] = {
                "images": len(subset),
                "patients": len({str(record["patient_id"]) for record in subset}),
            }

    return {
        "train": {
            "normal": _count_label_group(train_records, 0),
            "abnormal": _count_label_group(train_records, 1),
        },
        "test": {
            "normal": _count_label_group(test_records, 0),
            "abnormal": _count_label_group(test_records, 1),
        },
        "by_body_part": body_parts,
        "by_pathology_type": pathology_stats,
        "views_per_study": {
            "train": _views_distribution(train_records),
            "test": _views_distribution(test_records),
        },
        "excluded": dict(sorted((excluded or {}).items())),
        "missing_files": 0,
        "duplicate_paths": sum(count - 1 for count in all_path_counts.values() if count > 1),
        "patient_overlap": len(train_patients & test_patients),
        "study_overlap": len(train_studies & test_studies),
        "image_id_overlap": len(train_images & test_images),
        "train_abnormal": sum(int(record["label"]) == 1 for record in train_records),
        "conflicting_raw_signals": dict(sorted((conflicting_raw_signals or {}).items())),
    }


def manifest_fingerprint(manifest: Mapping[str, Any]) -> str:
    canonical_records = []
    for split_name in ("train", "test"):
        for record in manifest.get(split_name, []):
            canonical_records.append(
                {
                    "split": split_name,
                    "image_path": record["image_path"],
                    "patient_id": record["patient_id"],
                    "study_id": record["study_id"],
                    "image_id": record["image_id"],
                    "body_part": record["body_part"],
                    "label": int(record["label"]),
                    "pathology_types": sorted(record.get("pathology_types", [])),
                    "bounding_boxes": record.get("bounding_boxes", []),
                }
            )
    canonical_records.sort(
        key=lambda item: (
            item["split"],
            item["image_path"],
            item["patient_id"],
            item["study_id"],
            item["image_id"],
        )
    )
    source_hashes = sorted(
        (entry["path"], entry["sha256"]) for entry in manifest.get("source_files", [])
    )
    payload = {
        "schema_version": manifest.get("schema_version"),
        "dataset": manifest.get("dataset"),
        "split_mode": manifest.get("split_mode"),
        "preprocessing_mode": manifest.get("preprocessing_mode"),
        "records": canonical_records,
        "source_hashes": source_hashes,
    }
    return hashlib.sha256(_json_bytes(payload)).hexdigest()


def _base_manifest(
    *,
    dataset: str,
    split_mode: str,
    protocol_name: str,
    protocol_status: str,
    data_root: Path,
    split_seed: int | None,
    source_files: Sequence[Mapping[str, Any]],
    train_records: Sequence[Mapping[str, Any]],
    test_records: Sequence[Mapping[str, Any]],
    statistics_value: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "split_mode": split_mode,
        "protocol_name": protocol_name,
        "protocol_status": protocol_status,
        "preprocessing_mode": PREPROCESSING_MODE,
        "seed": None,
        "split_seed": split_seed,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        # Runtime roots are intentionally not serialized; all paths stay relative and remappable.
        "dataset_root_at_creation": None,
        "path_storage": "relative_posix",
        "source_files": [dict(record) for record in source_files],
        "train": list(train_records),
        "test": list(test_records),
        "statistics": dict(statistics_value),
        "validation": {},
    }
    if extra:
        manifest.update(extra)
    manifest["split_fingerprint_sha256"] = manifest_fingerprint(manifest)
    return manifest


def build_mura_manifest(data_root: str | Path, split_mode: str) -> dict[str, Any]:
    if split_mode not in {"mura_all_uad", "mura_wrist_uad"}:
        raise ValueError(f"Unsupported MURA split mode: {split_mode}")
    root = Path(data_root).expanduser().resolve()
    body_filter = set(MURA_BODY_PARTS if split_mode == "mura_all_uad" else ("XR_WRIST",))
    metadata_names = (
        "train_image_paths.csv",
        "valid_image_paths.csv",
        "train_labeled_studies.csv",
        "valid_labeled_studies.csv",
    )
    metadata_paths = [root / name for name in metadata_names]
    missing_metadata = [str(path) for path in metadata_paths if not path.is_file()]
    if missing_metadata:
        raise FileNotFoundError(f"Missing MURA metadata files: {missing_metadata}")

    source_files = [_source_file_record(path, root) for path in metadata_paths]
    train_labels = _read_mura_study_labels(root / "train_labeled_studies.csv")
    valid_labels = _read_mura_study_labels(root / "valid_labeled_studies.csv")
    label_maps = {"train": train_labels, "valid": valid_labels}

    all_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "valid": []}
    source_counts: dict[str, int] = {}
    image_paths_by_split: dict[str, list[str]] = {}
    for split_name in ("train", "valid"):
        raw_paths = _read_single_column_csv(root / f"{split_name}_image_paths.csv")
        image_paths_by_split[split_name] = raw_paths
        source_counts[split_name] = len(raw_paths)
        seen_paths: set[str] = set()
        for raw_path in raw_paths:
            parsed = _parse_mura_image_path(raw_path)
            if parsed["split"] != split_name:
                raise ManifestValidationError(
                    f"MURA source split mismatch in {split_name}_image_paths.csv: {raw_path}"
                )
            if parsed["body"] not in MURA_BODY_PARTS:
                raise ManifestValidationError(f"Unexpected MURA body part: {parsed['body']}")
            if parsed["relative"].casefold() in seen_paths:
                raise ManifestValidationError(f"Duplicate MURA image path: {parsed['relative']}")
            seen_paths.add(parsed["relative"].casefold())
            if parsed["study_path"] not in label_maps[split_name]:
                raise ManifestValidationError(
                    f"MURA image has no official study label: {parsed['relative']}"
                )
            record = _mura_record(parsed, label_maps[split_name][parsed["study_path"]])
            all_by_split[split_name].append(record)

    for split_name, label_map in label_maps.items():
        observed_studies = {
            str(PurePosixPath(record["image_path"]).parent)
            for record in all_by_split[split_name]
        }
        empty_studies = sorted(set(label_map) - observed_studies)
        if empty_studies:
            raise ManifestValidationError(
                f"MURA {split_name} contains labeled studies without images: {empty_studies[:10]}"
            )

    source_train = [
        record for record in all_by_split["train"] if record["body_part"] in body_filter
    ]
    source_test = [
        record for record in all_by_split["valid"] if record["body_part"] in body_filter
    ]
    train_records = [record for record in source_train if int(record["label"]) == 0]
    test_records = list(source_test)

    raw_train_patients = {record["patient_id"] for record in source_train}
    raw_test_patients = {record["patient_id"] for record in source_test}
    raw_train_studies = {record["study_id"] for record in source_train}
    raw_test_studies = {record["study_id"] for record in source_test}
    if raw_train_patients & raw_test_patients:
        raise ManifestValidationError("MURA official train/valid patient overlap is non-zero")
    if raw_train_studies & raw_test_studies:
        raise ManifestValidationError("MURA official train/valid study overlap is non-zero")

    expected = {
        "mura_all_uad": {
            "raw_train": 36808,
            "raw_test": 3197,
            "train": 21935,
            "test": 3197,
        },
        "mura_wrist_uad": {
            "raw_train": 9752,
            "raw_test": 659,
            "train": 5765,
            "test": 659,
        },
    }[split_mode]
    actual = {
        "raw_train": len(source_train),
        "raw_test": len(source_test),
        "train": len(train_records),
        "test": len(test_records),
    }
    if actual != expected:
        raise ManifestValidationError(
            f"MURA counts differ from expected protocol for {split_mode}: "
            f"expected={expected}, actual={actual}"
        )

    excluded = {
        "official_train_abnormal_images_ignored": sum(
            int(record["label"]) == 1 for record in source_train
        ),
        "unlisted_appledouble_files_ignored": 4 if split_mode in {"mura_all_uad", "mura_wrist_uad"} else 0,
    }
    stats = compute_statistics(train_records, test_records, excluded=excluded)
    stats["source_pool"] = {
        "train_images": len(source_train),
        "test_images": len(source_test),
        "train_studies": len({record["study_id"] for record in source_train}),
        "test_studies": len({record["study_id"] for record in source_test}),
        "train_patients": len(raw_train_patients),
        "test_patients": len(raw_test_patients),
    }
    stats["source_files"] = source_files
    protocol_name = (
        "mura_official_train_valid_uad_v1"
        if split_mode == "mura_all_uad"
        else "mura_official_train_valid_wrist_uad_v1"
    )
    manifest = _base_manifest(
        dataset="mura",
        split_mode=split_mode,
        protocol_name=protocol_name,
        protocol_status="pre_registered",
        data_root=root,
        split_seed=None,
        source_files=source_files,
        train_records=train_records,
        test_records=test_records,
        statistics_value=stats,
        extra={
            "body_parts": sorted(body_filter),
            "metadata_source": list(metadata_names),
            "label_semantics": "image_label_inherited_from_official_study_label",
            "aggregation": "mean",
        },
    )
    report = validate_manifest(manifest, root, strict=False, verify_source_files=True)
    if not report["ok"]:
        raise ManifestValidationError("\n".join(report["errors"]))
    manifest["validation"] = {**report, "data_root": None}
    return manifest


def _parse_pascal_annotation(
    xml_path: Path, width: int, height: int
) -> tuple[list[dict[str, Any]], list[str], str, int]:
    try:
        content = xml_path.read_bytes()
        root = ET.fromstring(content)
    except ET.ParseError as exc:
        raise ManifestValidationError(f"Invalid Pascal XML: {xml_path}: {exc}") from exc
    boxes: list[dict[str, Any]] = []
    helper_classes: list[str] = []
    for obj in root.findall("object"):
        class_name = (obj.findtext("name") or "").strip().lower()
        box_element = obj.find("bndbox")
        if not class_name or box_element is None:
            raise ManifestValidationError(f"Malformed Pascal object in {xml_path}")
        try:
            xyxy = [
                int(float(box_element.findtext(name, "")))
                for name in ("xmin", "ymin", "xmax", "ymax")
            ]
        except ValueError as exc:
            raise ManifestValidationError(f"Non-numeric bbox in {xml_path}") from exc
        xmin, ymin, xmax, ymax = xyxy
        if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
            raise ManifestValidationError(
                f"Out-of-range bbox in {xml_path.name}: {xyxy} for image {width}x{height}"
            )
        if class_name in GRAZ_PATHOLOGY_CLASSES:
            boxes.append({"class": class_name, "xyxy": xyxy})
        elif class_name in {"text", "axis"}:
            helper_classes.append(class_name)
        else:
            raise ManifestValidationError(
                f"Unexpected Pascal class {class_name!r} in {xml_path.name}"
            )
    return boxes, helper_classes, hashlib.sha256(content).hexdigest(), len(content)


def _find_graz_images(root: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for directory in sorted(root.glob("images_part*"), key=lambda path: path.name):
        if not directory.is_dir():
            continue
        for image_path in sorted(directory.glob("*.png"), key=lambda path: path.name):
            previous = mapping.setdefault(image_path.stem, image_path)
            if previous != image_path:
                raise ManifestValidationError(f"Duplicate GRAZ filestem: {image_path.stem}")
    return mapping


def _hash_rank(seed: int, stratum: str, patient_id: str) -> str:
    return hashlib.sha256(f"{seed}\0{stratum}\0{patient_id}".encode("utf-8")).hexdigest()


def _split_graz_patients(
    patient_flags: Mapping[str, Mapping[str, bool]], split_seed: int
) -> tuple[set[str], set[str], dict[str, Any]]:
    strata: dict[str, list[str]] = {"normal_only": [], "abnormal_only": [], "mixed": []}
    for patient_id, flags in patient_flags.items():
        has_normal = bool(flags["has_clean_normal"])
        has_abnormal = bool(flags["has_definite_abnormal"])
        if has_normal and has_abnormal:
            stratum = "mixed"
        elif has_normal:
            stratum = "normal_only"
        elif has_abnormal:
            stratum = "abnormal_only"
        else:
            continue
        strata[stratum].append(patient_id)

    train_patients: set[str] = set()
    test_patients: set[str] = set()
    summary: dict[str, Any] = {}
    for stratum, patient_ids in strata.items():
        ordered = sorted(patient_ids, key=lambda item: (_hash_rank(split_seed, stratum, item), item))
        train_count = int(math.floor(0.8 * len(ordered)))
        if len(ordered) > 1:
            train_count = min(max(train_count, 1), len(ordered) - 1)
        train_subset = set(ordered[:train_count])
        test_subset = set(ordered[train_count:])
        train_patients.update(train_subset)
        test_patients.update(test_subset)
        summary[stratum] = {
            "total": len(ordered),
            "train": len(train_subset),
            "test": len(test_subset),
        }
    if train_patients & test_patients:
        raise ManifestValidationError("Internal GRAZ patient split overlap")
    return train_patients, test_patients, summary


def build_graz_manifest(
    data_root: str | Path, split_seed: int = 42
) -> dict[str, Any]:
    root = Path(data_root).expanduser().resolve()
    csv_path = root / "dataset.csv"
    xml_root = root / "folder_structure" / "pascalvoc"
    if not csv_path.is_file() or not xml_root.is_dir():
        raise FileNotFoundError(
            f"GRAZ requires dataset.csv and folder_structure/pascalvoc under {root}"
        )
    image_mapping = _find_graz_images(root)
    xml_mapping = {path.stem: path for path in xml_root.glob("*.xml") if path.is_file()}
    if len(image_mapping) != 20327 or len(xml_mapping) != 20327:
        raise ManifestValidationError(
            "GRAZ local schema/count differs from audit: "
            f"images={len(image_mapping)}, xml={len(xml_mapping)}, expected=20327"
        )

    source_files = [_source_file_record(csv_path, root)]
    xml_source_tuples: list[tuple[str, int, str]] = []
    eligible_records: list[dict[str, Any]] = []
    excluded = Counter()
    conflicts = Counter()
    seen_filestems: set[str] = set()
    all_patient_ids: set[str] = set()
    all_study_ids: set[str] = set()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required_columns = {"filestem", "patient_id", "study_number", *GRAZ_ORIGINAL_LABEL_FIELDS}
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ManifestValidationError(f"GRAZ dataset.csv missing columns: {sorted(missing_columns)}")
        for row_id, raw_row in enumerate(reader, start=1):
            row = {key: (value or "").strip() for key, value in raw_row.items()}
            filestem = row["filestem"]
            if not filestem or filestem in seen_filestems:
                raise ManifestValidationError(f"Missing/duplicate GRAZ filestem at row {row_id}")
            seen_filestems.add(filestem)
            if filestem not in image_mapping or filestem not in xml_mapping:
                raise ManifestValidationError(f"GRAZ row has missing image/XML: {filestem}")
            patient_id = row["patient_id"]
            study_number = row["study_number"]
            if not patient_id or not study_number:
                raise ManifestValidationError(f"GRAZ row lacks patient/study ID: {filestem}")
            study_id = f"graz::{patient_id}::study::{study_number}"
            all_patient_ids.add(patient_id)
            all_study_ids.add(study_id)

            image_path = image_mapping[filestem]
            try:
                with Image.open(image_path) as image:
                    width, height = image.size
                    image_mode = image.mode
            except Exception as exc:
                raise ManifestValidationError(f"Cannot read GRAZ image header: {image_path}: {exc}") from exc
            boxes, helper_classes, xml_hash, xml_size = _parse_pascal_annotation(
                xml_mapping[filestem], width, height
            )
            xml_source_tuples.append((xml_mapping[filestem].name, xml_size, xml_hash))
            bbox_types = {box["class"] for box in boxes}
            csv_types = {
                pathology
                for field, pathology in GRAZ_CSV_SIGNAL_MAP.items()
                if row.get(field, "") != ""
            }
            if bbox_types and not csv_types:
                conflicts["bbox_pathology_without_csv_definite_signal"] += 1
            if csv_types and not bbox_types:
                conflicts["csv_definite_signal_without_pathology_bbox"] += 1
            pathology_types = sorted(bbox_types | csv_types)

            if row["diagnosis_uncertain"] == "1":
                excluded["diagnosis_uncertain"] += 1
                continue
            if row["diagnosis_uncertain"] not in {"", "1"}:
                raise ManifestValidationError(
                    f"Unsupported diagnosis_uncertain value at {filestem}: "
                    f"{row['diagnosis_uncertain']!r}"
                )
            label = 1 if pathology_types else 0
            eligible_records.append(
                {
                    "image_path": image_path.relative_to(root).as_posix(),
                    "patient_id": patient_id,
                    "study_id": study_id,
                    "image_id": filestem,
                    "body_part": "XR_WRIST",
                    "label": label,
                    "label_source": "union_of_pascal_pathology_and_dataset_csv",
                    "source_split": "unassigned",
                    "dataset": "grazpedwri_dx",
                    "pathology_types": pathology_types,
                    "bounding_boxes": boxes,
                    "has_bbox": bool(boxes),
                    "original_label": {
                        field: row.get(field, "") for field in GRAZ_ORIGINAL_LABEL_FIELDS
                    },
                    "metadata_row_id": row_id,
                    "original_size": [width, height],
                    "original_mode": image_mode,
                    "helper_annotation_classes": sorted(set(helper_classes)),
                }
            )

    if len(seen_filestems) != 20327:
        raise ManifestValidationError(
            f"GRAZ dataset.csv row count differs from audit: {len(seen_filestems)}"
        )
    if len(all_patient_ids) != 6091 or len(all_study_ids) != 10699:
        raise ManifestValidationError(
            "GRAZ patient/study counts differ from audit: "
            f"patients={len(all_patient_ids)}, studies={len(all_study_ids)}"
        )
    xml_digest = hashlib.sha256()
    for name, size_bytes, content_hash in sorted(xml_source_tuples):
        xml_digest.update(_json_bytes([name, size_bytes, content_hash]))
    source_files.append(
        {
            "path": xml_root.relative_to(root).as_posix(),
            "kind": "directory_aggregate",
            "pattern": "*.xml",
            "sha256": xml_digest.hexdigest(),
            "file_count": len(xml_source_tuples),
            "size_bytes": sum(item[1] for item in xml_source_tuples),
        }
    )

    patient_flags: dict[str, dict[str, bool]] = defaultdict(
        lambda: {"has_clean_normal": False, "has_definite_abnormal": False}
    )
    for record in eligible_records:
        if int(record["label"]) == 0:
            patient_flags[record["patient_id"]]["has_clean_normal"] = True
        else:
            patient_flags[record["patient_id"]]["has_definite_abnormal"] = True
    train_patients, test_patients, stratum_stats = _split_graz_patients(
        patient_flags, split_seed
    )

    train_records: list[dict[str, Any]] = []
    test_records: list[dict[str, Any]] = []
    omitted_train_abnormal = 0
    for record in eligible_records:
        patient_id = record["patient_id"]
        if patient_id in train_patients:
            if int(record["label"]) == 0:
                retained = dict(record)
                retained["source_split"] = "derived_train"
                train_records.append(retained)
            else:
                omitted_train_abnormal += 1
        elif patient_id in test_patients:
            retained = dict(record)
            retained["source_split"] = "derived_test"
            test_records.append(retained)
        else:
            raise ManifestValidationError(f"Eligible GRAZ patient was not assigned: {patient_id}")

    excluded["train_patient_abnormal_images_omitted"] = omitted_train_abnormal
    stats = compute_statistics(
        train_records,
        test_records,
        excluded=excluded,
        conflicting_raw_signals=conflicts,
    )
    stats["source_pool"] = {
        "csv_rows": len(seen_filestems),
        "patients": len(all_patient_ids),
        "studies": len(all_study_ids),
        "eligible_images": len(eligible_records),
        "eligible_patients": len(patient_flags),
    }
    stats["patient_strata"] = stratum_stats
    stats["source_files"] = source_files
    manifest = _base_manifest(
        dataset="grazpedwri_dx",
        split_mode="grazpedwri_ra",
        protocol_name="grazpedwri_conservative_patient_split_v1",
        protocol_status="new_auditable_protocol_not_exact_ra_reproduction",
        data_root=root,
        split_seed=int(split_seed),
        source_files=source_files,
        train_records=sorted(train_records, key=lambda record: record["image_path"]),
        test_records=sorted(test_records, key=lambda record: record["image_path"]),
        statistics_value=stats,
        extra={
            "body_parts": ["XR_WRIST"],
            "metadata_source": ["dataset.csv", "folder_structure/pascalvoc/*.xml"],
            "split_algorithm": {
                "name": "sha256_seeded_stratum_rank_80_20_floor_v1",
                "seed": int(split_seed),
                "input_sort": "sha256(seed\\0stratum\\0patient_id), then patient_id",
                "train_fraction": 0.8,
                "implementation": f"python-{sys.version_info.major}.{sys.version_info.minor}",
            },
            "paper_local_study_count_discrepancy": {
                "paper_studies": 10643,
                "local_composite_studies": 10699,
                "difference": 56,
            },
            "aggregation": None,
        },
    )
    report = validate_manifest(manifest, root, strict=False, verify_source_files=True)
    if not report["ok"]:
        raise ManifestValidationError("\n".join(report["errors"]))
    manifest["validation"] = {**report, "data_root": None}
    return manifest


def build_manifest(
    split_mode: str, data_root: str | Path, split_seed: int = 42
) -> dict[str, Any]:
    mode = str(split_mode).strip().lower()
    if mode not in ORTHOPEDIC_MODES:
        raise ValueError(f"Unsupported orthopedic mode: {split_mode}")
    if mode == "grazpedwri_ra":
        return build_graz_manifest(data_root, split_seed=split_seed)
    return build_mura_manifest(data_root, split_mode=mode)


def _validate_relative_posix(path_value: Any) -> str | None:
    if not isinstance(path_value, str) or not path_value:
        return "image_path must be a non-empty string"
    if "\\" in path_value:
        return "image_path must use POSIX '/' separators"
    path = PurePosixPath(path_value)
    if path.is_absolute() or ".." in path.parts:
        return "image_path must be relative and may not contain '..'"
    if path.parts and ":" in path.parts[0]:
        return "image_path may not contain a drive prefix"
    return None


def resolve_manifest_image_path(
    record: Mapping[str, Any], data_root: str | Path, must_exist: bool = True
) -> Path:
    relative = record.get("image_path")
    path_error = _validate_relative_posix(relative)
    if path_error:
        raise ManifestValidationError(f"Invalid manifest image_path {relative!r}: {path_error}")
    root = Path(data_root).expanduser().resolve()
    path = root.joinpath(*PurePosixPath(str(relative)).parts)
    if must_exist and not path.is_file():
        raise FileNotFoundError(f"Manifest image file not found: {path}")
    return path.resolve()


def _verify_source_records(
    source_records: Sequence[Mapping[str, Any]], data_root: Path
) -> list[str]:
    errors: list[str] = []
    for entry in source_records:
        relative = entry.get("path")
        path_error = _validate_relative_posix(relative)
        if path_error:
            errors.append(f"Invalid source file path {relative!r}: {path_error}")
            continue
        path = data_root.joinpath(*PurePosixPath(relative).parts)
        kind = entry.get("kind", "file")
        if kind == "file":
            if not path.is_file():
                errors.append(f"Missing source metadata file: {relative}")
                continue
            actual_hash = sha256_file(path)
            if actual_hash != entry.get("sha256"):
                errors.append(f"Source metadata fingerprint changed: {relative}")
        elif kind == "directory_aggregate":
            if not path.is_dir():
                errors.append(f"Missing source metadata directory: {relative}")
                continue
            actual_hash, actual_count, _ = sha256_directory(path, entry.get("pattern", "*"))
            if actual_hash != entry.get("sha256"):
                errors.append(f"Source metadata directory fingerprint changed: {relative}")
            if actual_count != int(entry.get("file_count", -1)):
                errors.append(
                    f"Source metadata file count changed: {relative}: "
                    f"{actual_count} != {entry.get('file_count')}"
                )
        else:
            errors.append(f"Unsupported source record kind {kind!r}: {relative}")
    return errors


def _mura_official_membership(data_root: Path) -> set[str]:
    membership: set[str] = set()
    for name in ("train_image_paths.csv", "valid_image_paths.csv"):
        path = data_root / name
        if not path.is_file():
            continue
        membership.update(_strip_mura_prefix(raw) for raw in _read_single_column_csv(path))
    return membership


def validate_manifest(
    manifest_or_path: Mapping[str, Any] | str | Path,
    data_root: str | Path | None = None,
    *,
    strict: bool = True,
    verify_source_files: bool = True,
) -> dict[str, Any]:
    manifest = (
        load_manifest(manifest_or_path)
        if isinstance(manifest_or_path, (str, Path))
        else dict(manifest_or_path)
    )
    errors: list[str] = []
    warnings: list[str] = []
    if manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"schema_version must be {SCHEMA_VERSION!r}, got {manifest.get('schema_version')!r}"
        )
    if manifest.get("split_mode") not in ORTHOPEDIC_MODES:
        errors.append(f"Unsupported split_mode: {manifest.get('split_mode')!r}")
    if manifest.get("preprocessing_mode") != PREPROCESSING_MODE:
        errors.append(
            f"preprocessing_mode must be {PREPROCESSING_MODE!r}"
        )
    if manifest.get("path_storage") != "relative_posix":
        errors.append("path_storage must be 'relative_posix'")
    for split_name in ("train", "test"):
        if not isinstance(manifest.get(split_name), list):
            errors.append(f"{split_name} must be a list")
    if errors:
        report = {"ok": False, "errors": errors, "warnings": warnings}
        if strict:
            raise ManifestValidationError("\n".join(errors))
        return report

    root_value = data_root or manifest.get("dataset_root_at_creation")
    if not root_value:
        errors.append("data_root is required when creation root is unavailable")
        root = Path(".").resolve()
    else:
        root = Path(root_value).expanduser().resolve()
        if not root.is_dir():
            errors.append(f"Dataset root does not exist: {root}")

    train_records = manifest["train"]
    test_records = manifest["test"]
    all_records = [("train", record) for record in train_records] + [
        ("test", record) for record in test_records
    ]
    canonical_paths: Counter[str] = Counter()
    train_patients: set[str] = set()
    test_patients: set[str] = set()
    train_studies: set[str] = set()
    test_studies: set[str] = set()
    train_images: set[str] = set()
    test_images: set[str] = set()
    missing_files: list[str] = []
    study_labels: dict[str, set[int]] = defaultdict(set)
    official_membership = (
        _mura_official_membership(root) if manifest.get("dataset") == "mura" and root.is_dir() else set()
    )

    for index, (split_name, record) in enumerate(all_records):
        prefix = f"{split_name}[{index}]"
        if not isinstance(record, dict):
            errors.append(f"{prefix} must be an object")
            continue
        missing_fields = REQUIRED_RECORD_FIELDS - set(record)
        if missing_fields:
            errors.append(f"{prefix} missing fields: {sorted(missing_fields)}")
            continue
        path_error = _validate_relative_posix(record["image_path"])
        if path_error:
            errors.append(f"{prefix}: {path_error}: {record['image_path']!r}")
            continue
        canonical_paths[str(record["image_path"]).casefold()] += 1
        try:
            label = int(record["label"])
        except (TypeError, ValueError):
            errors.append(f"{prefix}: label is not an integer")
            continue
        if label not in (0, 1):
            errors.append(f"{prefix}: label must be 0/1")
        if split_name == "train" and label != 0:
            errors.append(f"{prefix}: abnormal record is forbidden in train")
        for field in ("patient_id", "study_id", "image_id", "body_part", "source_split", "dataset"):
            if not isinstance(record[field], str) or not record[field]:
                errors.append(f"{prefix}: {field} must be a non-empty string")
        if root.is_dir():
            resolved = resolve_manifest_image_path(record, root, must_exist=False)
            if not resolved.is_file():
                missing_files.append(str(record["image_path"]))
        if split_name == "train":
            train_patients.add(str(record["patient_id"]))
            train_studies.add(str(record["study_id"]))
            train_images.add(str(record["image_id"]))
        else:
            test_patients.add(str(record["patient_id"]))
            test_studies.add(str(record["study_id"]))
            test_images.add(str(record["image_id"]))
        study_labels[str(record["study_id"])].add(label)

        if manifest.get("dataset") == "mura":
            if official_membership and record["image_path"] not in official_membership:
                errors.append(f"{prefix}: path is not in official MURA image lists")
            expected_source = (
                "official_train" if split_name == "train" else "official_valid"
            )
            if record["source_split"] != expected_source:
                errors.append(
                    f"{prefix}: source_split must be {expected_source!r}"
                )
        elif manifest.get("dataset") == "grazpedwri_dx":
            if record.get("body_part") != "XR_WRIST":
                errors.append(f"{prefix}: GRAZ body_part must be XR_WRIST")
            if not isinstance(record.get("pathology_types"), list):
                errors.append(f"{prefix}: pathology_types must be a list")
            unknown_types = set(record.get("pathology_types", [])) - (
                GRAZ_PATHOLOGY_CLASSES | set(GRAZ_CSV_SIGNAL_MAP.values())
            )
            if unknown_types:
                errors.append(f"{prefix}: unknown pathology types {sorted(unknown_types)}")
            size = record.get("original_size")
            if (
                not isinstance(size, list)
                or len(size) != 2
                or not all(isinstance(value, int) and value > 0 for value in size)
            ):
                errors.append(f"{prefix}: original_size must be [width,height]")
            else:
                width, height = size
                for box in record.get("bounding_boxes", []):
                    if (
                        not isinstance(box, dict)
                        or box.get("class") not in GRAZ_PATHOLOGY_CLASSES
                        or not isinstance(box.get("xyxy"), list)
                        or len(box["xyxy"]) != 4
                    ):
                        errors.append(f"{prefix}: invalid bounding box object")
                        continue
                    xmin, ymin, xmax, ymax = box["xyxy"]
                    if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
                        errors.append(
                            f"{prefix}: bbox outside original image: {box['xyxy']} vs {size}"
                        )

    duplicate_paths = [
        path for path, count in canonical_paths.items() if count > 1
    ]
    if duplicate_paths:
        errors.append(f"Duplicate canonical image paths: {duplicate_paths[:10]}")
    if missing_files:
        errors.append(
            f"Missing manifest image files: count={len(missing_files)}, examples={missing_files[:10]}"
        )
    if train_patients & test_patients:
        errors.append(
            f"Patient leakage: {sorted(train_patients & test_patients)[:10]}"
        )
    if train_studies & test_studies:
        errors.append(f"Study leakage: {sorted(train_studies & test_studies)[:10]}")
    if train_images & test_images:
        errors.append(f"Image ID leakage: {sorted(train_images & test_images)[:10]}")
    label_conflicts = (
        [study_id for study_id, labels in study_labels.items() if len(labels) != 1]
        if manifest.get("dataset") == "mura"
        else []
    )
    if label_conflicts:
        errors.append(f"MURA study label conflicts: {label_conflicts[:10]}")
    test_labels = {int(record["label"]) for record in test_records if isinstance(record, dict)}
    if len(test_records) == 0:
        errors.append("Test set is empty")
    elif test_labels != {0, 1}:
        errors.append(
            f"Test set must contain normal and abnormal images; labels={sorted(test_labels)}"
        )

    recomputed = compute_statistics(
        train_records,
        test_records,
        excluded=manifest.get("statistics", {}).get("excluded", {}),
        conflicting_raw_signals=manifest.get("statistics", {}).get(
            "conflicting_raw_signals", {}
        ),
    )
    saved_stats = manifest.get("statistics", {})
    for key in (
        "train",
        "test",
        "by_body_part",
        "by_pathology_type",
        "views_per_study",
        "duplicate_paths",
        "patient_overlap",
        "study_overlap",
        "image_id_overlap",
        "train_abnormal",
    ):
        if saved_stats.get(key) != recomputed.get(key):
            errors.append(f"Manifest statistics mismatch for {key}")

    actual_fingerprint = manifest_fingerprint(manifest)
    if actual_fingerprint != manifest.get("split_fingerprint_sha256"):
        errors.append(
            "split_fingerprint_sha256 mismatch: "
            f"stored={manifest.get('split_fingerprint_sha256')}, actual={actual_fingerprint}"
        )
    if verify_source_files and root.is_dir():
        errors.extend(_verify_source_records(manifest.get("source_files", []), root))

    report = {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_root": str(root),
        "counts": {
            "train_images": len(train_records),
            "test_images": len(test_records),
            "missing_files": len(missing_files),
            "duplicate_paths": len(duplicate_paths),
            "train_abnormal": sum(int(record["label"]) == 1 for record in train_records),
            "patient_overlap": len(train_patients & test_patients),
            "study_overlap": len(train_studies & test_studies),
            "image_id_overlap": len(train_images & test_images),
            "study_label_conflicts": len(label_conflicts),
        },
        "split_fingerprint_sha256": actual_fingerprint,
        "source_files_verified": bool(verify_source_files),
    }
    if strict and errors:
        raise ManifestValidationError("\n".join(errors))
    return report
