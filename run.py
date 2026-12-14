"""Unified CLI for NRRD (Normality-Regularized Reverse Distillation)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from model import PGLD_MODES
from orthopedic import ORTHOPEDIC_MODES, PREPROCESSING_MODE
from orthopedic.runner import run_from_namespace


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_KEYS = {
    "dataset",
    "manifest",
    "img_size",
    "batch_size",
    "epochs",
    "seed",
    "split_seed",
    "output_root",
    "proj_lr",
    "distill_lr",
    "kl_beta",
    "num_prototypes",
    "prototype_momentum",
    "denoise_loss_weight",
    "latent_mask_min_ratio",
    "latent_mask_max_ratio",
    "prototype_extrapolation_min",
    "prototype_extrapolation_max",
    "pgld_mode",
    "num_workers",
    "device",
    "gpu",
    "use_nrrs",
    "nrrs_stats_path",
    "nrrs_eps",
    "nrrs_gamma",
}


def _load_config(path_value: str | None) -> tuple[dict[str, Any], Path | None]:
    if not path_value:
        return {}, None
    path = Path(path_value).expanduser().resolve()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read JSON config {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Config must contain one JSON object: {path}")
    unknown = sorted(set(value) - CONFIG_KEYS)
    if unknown:
        raise ValueError(f"Unsupported config keys: {unknown}")
    return value, path


def _default(config: dict[str, Any], key: str, fallback: Any) -> Any:
    return config[key] if key in config else fallback


def build_parser(config: dict[str, Any]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run NRRD (Normality-Regularized Reverse Distillation) on orthopedic radiographs."
    )
    parser.add_argument("--config", help="Optional JSON config from configs/")
    parser.add_argument(
        "--phase", choices=("prepare", "check", "nrrs_calibrate", "train", "test")
    )
    parser.add_argument("--eval_only", action="store_true", help="Alias for --phase test")
    parser.add_argument(
        "--dataset",
        choices=ORTHOPEDIC_MODES,
        default=_default(config, "dataset", None),
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument(
        "--manifest",
        "--split_json",
        dest="split_json",
        default=_default(config, "manifest", None),
    )
    parser.add_argument(
        "--checkpoint", "--checkpoint_dir", dest="checkpoint_dir", default=None
    )
    parser.add_argument(
        "--use_nrrs",
        action=argparse.BooleanOptionalAction,
        default=_default(config, "use_nrrs", True),
    )
    parser.add_argument(
        "--nrrs_stats",
        "--nrrs_stats_path",
        dest="nrrs_stats_path",
        default=_default(config, "nrrs_stats_path", None),
        help="NRRS stats input, or output path for --phase nrrs_calibrate",
    )
    parser.add_argument(
        "--nrrs_eps", type=float, default=_default(config, "nrrs_eps", 1e-6)
    )
    parser.add_argument(
        "--nrrs_gamma", type=float, default=_default(config, "nrrs_gamma", 0.45)
    )
    parser.add_argument("--output_dir", default=None)
    parser.add_argument(
        "--output_root", default=_default(config, "output_root", "results")
    )
    parser.add_argument("--img_size", type=int, default=_default(config, "img_size", 256))
    parser.add_argument(
        "--batch_size", type=int, default=_default(config, "batch_size", 32)
    )
    parser.add_argument("--epochs", type=int, default=_default(config, "epochs", 80))
    parser.add_argument("--seed", type=int, default=_default(config, "seed", 42))
    parser.add_argument(
        "--split_seed", type=int, default=_default(config, "split_seed", 42)
    )
    parser.add_argument("--proj_lr", type=float, default=_default(config, "proj_lr", 0.001))
    parser.add_argument(
        "--distill_lr", type=float, default=_default(config, "distill_lr", 0.005)
    )
    parser.add_argument("--kl_beta", type=float, default=_default(config, "kl_beta", 0.01))
    parser.add_argument(
        "--num_prototypes", type=int, default=_default(config, "num_prototypes", 16)
    )
    parser.add_argument(
        "--prototype_momentum",
        type=float,
        default=_default(config, "prototype_momentum", 0.99),
    )
    parser.add_argument(
        "--denoise_loss_weight",
        type=float,
        default=_default(config, "denoise_loss_weight", 0.5),
    )
    parser.add_argument(
        "--latent_mask_min_ratio",
        type=float,
        default=_default(config, "latent_mask_min_ratio", 0.05),
    )
    parser.add_argument(
        "--latent_mask_max_ratio",
        type=float,
        default=_default(config, "latent_mask_max_ratio", 0.25),
    )
    parser.add_argument(
        "--prototype_extrapolation_min",
        type=float,
        default=_default(config, "prototype_extrapolation_min", 1.5),
    )
    parser.add_argument(
        "--prototype_extrapolation_max",
        type=float,
        default=_default(config, "prototype_extrapolation_max", 2.5),
    )
    parser.add_argument(
        "--pgld_mode",
        choices=PGLD_MODES,
        default=_default(config, "pgld_mode", "prototype"),
        help=(
            "PGLD training branch mode: prototype (Full NRRD), mmrp (magnitude-matched "
            "random perturbation), clar (clean latent auxiliary reconstruction), or none (w/o PGLD)."
        ),
    )
    parser.add_argument(
        "--num_workers", type=int, default=_default(config, "num_workers", 0)
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default=_default(config, "device", "auto"),
    )
    parser.add_argument("--gpu", type=int, default=_default(config, "gpu", 0))
    parser.add_argument(
        "--skip_source_fingerprint",
        action="store_true",
        help="Skip metadata re-hashing; all path/label/leakage checks still run",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    values = list(sys.argv[1:] if argv is None else argv)
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config")
    known, _ = bootstrap.parse_known_args(values)
    config, config_path = _load_config(known.config)
    parser = build_parser(config)
    args = parser.parse_args(values)

    if args.eval_only:
        args.phase = "test"
    if args.phase is None:
        parser.error("--phase or --eval_only is required")
    if args.dataset is None:
        parser.error("--dataset is required (or provide it in --config)")
    if args.gpu < 0:
        parser.error("--gpu must be >= 0")
    if args.img_size <= 0 or args.batch_size <= 0 or args.epochs <= 0:
        parser.error("--img_size, --batch_size, and --epochs must be positive")
    if args.num_workers < 0:
        parser.error("--num_workers must be >= 0")
    if args.nrrs_eps <= 0:
        parser.error("--nrrs_eps must be positive")
    if not 0.0 <= args.nrrs_gamma <= 1.0:
        parser.error("--nrrs_gamma must be in [0, 1]")

    config_manifest = config.get("manifest")
    if config_path is not None and config_manifest and args.split_json == config_manifest:
        manifest_path = Path(args.split_json)
        if not manifest_path.is_absolute():
            args.split_json = str((PROJECT_ROOT / manifest_path).resolve())
    if args.phase != "prepare" and not args.split_json:
        parser.error("--manifest is required except for --phase prepare")
    if args.phase == "test" and not args.checkpoint_dir:
        parser.error("--checkpoint is required for test/eval-only")
    if args.phase in {"train", "test"} and args.use_nrrs and not args.nrrs_stats_path:
        parser.error("--nrrs_stats is required for NRRS train/test")

    args.preprocessing_type = PREPROCESSING_MODE
    return args


def main(argv: list[str] | None = None) -> Any:
    return run_from_namespace(parse_args(argv))


if __name__ == "__main__":
    main()
