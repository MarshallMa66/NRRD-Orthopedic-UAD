"""Save and load the trainable student decoder weights."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_model_weights(
    path: str | Path,
    *,
    decoder: torch.nn.Module,
    epoch: int | None = None,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "decoder": decoder.state_dict(),
    }
    if epoch is not None:
        payload["epoch"] = int(epoch)
    torch.save(payload, output)
    return output


def load_model_weights(
    path: str | Path,
    *,
    decoder: torch.nn.Module,
    map_location: torch.device | str,
) -> dict[str, Any]:
    try:
        weights = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch < 2.6
        weights = torch.load(path, map_location=map_location)
    if not isinstance(weights, dict) or "decoder" not in weights:
        raise ValueError(f"Invalid NRRD weight file: {path}")
    decoder.load_state_dict(weights["decoder"])
    return weights
