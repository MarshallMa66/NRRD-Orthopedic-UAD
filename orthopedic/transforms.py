"""Deterministic orthopedic X-ray preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from orthopedic import IMAGENET_MEAN, IMAGENET_STD, PREPROCESSING_MODE


class OrthopedicImageError(ValueError):
    """Raised when a source image cannot be safely converted."""


def _read_graz_grayscale(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        with Image.open(path) as image:
            source_mode = image.mode
            raw = np.asarray(image)
    except Exception as exc:
        raise OrthopedicImageError(f"Cannot read GRAZ image {path}: {exc}") from exc
    if raw.ndim != 2:
        raise OrthopedicImageError(
            f"GRAZ image must be single-channel, got shape={raw.shape} at {path}"
        )
    if not np.issubdtype(raw.dtype, np.integer):
        raise OrthopedicImageError(f"Unsupported GRAZ dtype={raw.dtype} at {path}")
    raw_min = int(raw.min())
    raw_max = int(raw.max())
    if raw_min < 0 or raw_max > 65535:
        raise OrthopedicImageError(
            f"GRAZ intensity outside [0,65535] at {path}: [{raw_min},{raw_max}]"
        )
    divisor = 65535.0 if raw.dtype == np.uint16 or raw_max > 255 else 255.0
    image = raw.astype(np.float32) / divisor
    clipped_count = int(np.count_nonzero((image < 0.0) | (image > 1.0)))
    image = np.clip(image, 0.0, 1.0)
    return image, {
        "source_mode": source_mode,
        "source_dtype": str(raw.dtype),
        "source_min": raw_min,
        "source_max": raw_max,
        "intensity_divisor": divisor,
        "clipped_pixel_count": clipped_count,
    }


def _read_mura_grayscale(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        with Image.open(path) as image:
            source_mode = image.mode
            if source_mode in {"I", "I;16", "I;16B", "I;16L", "F"}:
                raise OrthopedicImageError(
                    f"MURA protocol expects 8-bit imagery, got mode={source_mode} at {path}"
                )
            grayscale = image if image.mode == "L" else image.convert("L")
            raw = np.asarray(grayscale)
    except Exception as exc:
        raise OrthopedicImageError(f"Cannot read MURA image {path}: {exc}") from exc
    if raw.ndim != 2 or raw.dtype != np.uint8:
        raise OrthopedicImageError(
            f"MURA image must produce uint8 grayscale, got dtype={raw.dtype}, "
            f"shape={raw.shape} at {path}"
        )
    image = raw.astype(np.float32) / 255.0
    return image, {
        "source_mode": source_mode,
        "source_dtype": str(raw.dtype),
        "source_min": int(raw.min()),
        "source_max": int(raw.max()),
        "intensity_divisor": 255.0,
        "clipped_pixel_count": 0,
    }


def read_orthopedic_grayscale(
    path: str | Path,
    dataset: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode one radiograph into its original, unpadded grayscale [0, 1] space."""
    image_path = Path(path)
    if dataset == "grazpedwri_dx":
        grayscale, intensity = _read_graz_grayscale(image_path)
        intensity_mode = "uint16_fixed_divisor_65535_or_uint8_255"
    elif dataset == "mura":
        grayscale, intensity = _read_mura_grayscale(image_path)
        intensity_mode = "deterministic_grayscale_uint8_divisor_255"
    else:
        raise OrthopedicImageError(f"Unsupported orthopedic dataset: {dataset}")
    return grayscale, {**intensity, "intensity_mode": intensity_mode}


def apply_nrrs(
    image: np.ndarray,
    reference_mean: float,
    reference_std: float,
    eps: float = 1e-6,
    nrrs_gamma: float = 0.45,
) -> np.ndarray:
    """Blend one radiograph with its raw full-NRRS result, then clamp once."""
    image_mean = float(np.mean(image, dtype=np.float64))
    image_std = float(np.std(image, dtype=np.float64))
    full_nrrs_raw = (
        (image.astype(np.float32, copy=False) - image_mean)
        / (image_std + float(eps))
        * float(reference_std)
        + float(reference_mean)
    )
    soft_nrrs = (
        (1.0 - float(nrrs_gamma)) * image.astype(np.float32, copy=False)
        + float(nrrs_gamma) * full_nrrs_raw
    )
    return np.clip(soft_nrrs, 0.0, 1.0).astype(np.float32, copy=False)


def letterbox_resize(
    image: np.ndarray, output_size: int
) -> tuple[torch.Tensor, dict[str, Any]]:
    if image.ndim != 2:
        raise OrthopedicImageError(f"letterbox_resize expects HxW, got {image.shape}")
    height, width = image.shape
    if height <= 0 or width <= 0:
        raise OrthopedicImageError(f"Invalid image shape: {image.shape}")
    square_size = max(height, width)
    vertical = square_size - height
    horizontal = square_size - width
    top = vertical // 2
    bottom = vertical - top
    left = horizontal // 2
    right = horizontal - left
    padding_value = float(image.min())
    padded = np.pad(
        image,
        ((top, bottom), (left, right)),
        mode="constant",
        constant_values=padding_value,
    )
    tensor = torch.from_numpy(np.ascontiguousarray(padded)).to(dtype=torch.float32)
    resized = F.interpolate(
        tensor.unsqueeze(0).unsqueeze(0),
        size=(int(output_size), int(output_size)),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)
    resized = resized.clamp_(0.0, 1.0)
    geometry = {
        "original_height": height,
        "original_width": width,
        "padding": {"top": top, "bottom": bottom, "left": left, "right": right},
        "padding_value": padding_value,
        "square_size": square_size,
        "resize_scale": float(output_size) / float(square_size),
        "output_height": int(output_size),
        "output_width": int(output_size),
        "resize_mode": "bilinear_align_corners_false",
    }
    return resized, geometry


def preprocess_orthopedic_image(
    path: str | Path,
    dataset: str,
    output_size: int = 256,
    *,
    nrrs_stats: Mapping[str, Any] | None = None,
    nrrs_gamma: float = 0.45,
) -> dict[str, Any]:
    image_path = Path(path)
    grayscale, intensity = read_orthopedic_grayscale(image_path, dataset)
    nrrs_metadata: dict[str, Any] = {"nrrs_enabled": False}
    if nrrs_stats is not None:
        original_mean = float(np.mean(grayscale, dtype=np.float64))
        original_std = float(np.std(grayscale, dtype=np.float64))
        grayscale = apply_nrrs(
            grayscale,
            reference_mean=float(nrrs_stats["reference_mean"]),
            reference_std=float(nrrs_stats["reference_std"]),
            eps=float(nrrs_stats["eps"]),
            nrrs_gamma=nrrs_gamma,
        )
        nrrs_metadata = {
            "nrrs_enabled": True,
            "nrrs_original_mean": original_mean,
            "nrrs_original_std": original_std,
            "nrrs_output_mean": float(np.mean(grayscale, dtype=np.float64)),
            "nrrs_output_std": float(np.std(grayscale, dtype=np.float64)),
            "nrrs_reference_mean": float(nrrs_stats["reference_mean"]),
            "nrrs_reference_std": float(nrrs_stats["reference_std"]),
            "nrrs_eps": float(nrrs_stats["eps"]),
            "nrrs_gamma": float(nrrs_gamma),
        }
    resized, geometry = letterbox_resize(grayscale, output_size)
    cutpaste_source = resized.unsqueeze(-1).repeat(1, 1, 3).contiguous()
    chw = cutpaste_source.permute(2, 0, 1).contiguous()
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    model_tensor = (chw - mean) / std
    if not torch.isfinite(model_tensor).all() or not torch.isfinite(cutpaste_source).all():
        raise OrthopedicImageError(f"NaN/Inf introduced by transform: {image_path}")
    metadata = {
        **geometry,
        **intensity,
        **nrrs_metadata,
        "preprocessing_mode": PREPROCESSING_MODE,
        "normalization_mean": list(IMAGENET_MEAN),
        "normalization_std": list(IMAGENET_STD),
    }
    return {
        "image": model_tensor.to(dtype=torch.float32),
        "cutpaste_source": cutpaste_source.to(dtype=torch.float32),
        "geometry": metadata,
    }
