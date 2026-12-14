"""Lazy Dataset and deterministic DataLoader helpers for orthopedic manifests."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from orthopedic.manifest import (
    load_manifest,
    resolve_manifest_image_path,
    validate_manifest,
)
from orthopedic.transforms import preprocess_orthopedic_image


class OrthopedicManifestDataset(Dataset):
    """Load one image per __getitem__; initialization only retains metadata."""

    def __init__(
        self,
        manifest_path: str | Path,
        data_root: str | Path,
        mode: str,
        *,
        img_size: int = 256,
        validate: bool = False,
        nrrs_stats: Mapping[str, Any] | None = None,
        nrrs_gamma: float = 0.45,
    ) -> None:
        if mode not in {"train", "test"}:
            raise ValueError(f"mode must be train or test, got {mode!r}")
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.data_root = Path(data_root).expanduser().resolve()
        self.manifest = load_manifest(self.manifest_path)
        if validate:
            validate_manifest(self.manifest, self.data_root, strict=True)
        self.mode = mode
        self.img_size = int(img_size)
        self.dataset = str(self.manifest["dataset"])
        self.split_mode = str(self.manifest["split_mode"])
        self.nrrs_stats = dict(nrrs_stats) if nrrs_stats is not None else None
        self.nrrs_gamma = float(nrrs_gamma)
        self.samples: list[dict[str, Any]] = [
            dict(record) for record in self.manifest[mode]
        ]
        if mode == "train" and any(int(record["label"]) != 0 for record in self.samples):
            raise ValueError("Orthopedic training manifest contains abnormal samples")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.samples[index]
        path = resolve_manifest_image_path(record, self.data_root, must_exist=True)
        transformed = preprocess_orthopedic_image(
            path,
            dataset=self.dataset,
            output_size=self.img_size,
            nrrs_stats=self.nrrs_stats,
            nrrs_gamma=self.nrrs_gamma,
        )
        metadata = {
            key: record.get(key)
            for key in (
                "image_path",
                "patient_id",
                "study_id",
                "image_id",
                "body_part",
                "source_split",
                "dataset",
                "pathology_types",
                "bounding_boxes",
                "has_bbox",
            )
            if key in record
        }
        metadata["resolved_image_path"] = str(path)
        metadata["geometry"] = transformed["geometry"]
        return {
            "image": transformed["image"],
            "cutpaste_source": transformed["cutpaste_source"],
            "label": int(record["label"]),
            "metadata": metadata,
        }

def orthopedic_collate(batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not batch:
        raise ValueError("Cannot collate an empty orthopedic batch")
    return {
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "cutpaste_source": torch.stack(
            [item["cutpaste_source"] for item in batch], dim=0
        ),
        "label": torch.tensor([int(item["label"]) for item in batch], dtype=torch.long),
        "metadata": [dict(item["metadata"]) for item in batch],
    }


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def build_orthopedic_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int = 0,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        collate_fn=orthopedic_collate,
        worker_init_fn=seed_worker,
        generator=generator,
    )
