"""One-batch real-data forward/backward smoke test for a selected orthopedic mode."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import PGLD_MODES
from orthopedic.datasets import OrthopedicManifestDataset, build_orthopedic_dataloader
from orthopedic.manifest import load_manifest
from orthopedic.runner import (
    _create_models,
    _device,
    _forward_train_loss,
    _load_nrrs_stats,
    set_all_seeds,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--nrrs_stats", required=True)
    parser.add_argument("--nrrs_eps", type=float, default=1e-6)
    parser.add_argument("--nrrs_gamma", type=float, default=0.45)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kl_beta", type=float, default=0.01)
    parser.add_argument("--num_prototypes", type=int, default=16)
    parser.add_argument("--prototype_momentum", type=float, default=0.99)
    parser.add_argument("--denoise_loss_weight", type=float, default=0.5)
    parser.add_argument("--latent_mask_min_ratio", type=float, default=0.05)
    parser.add_argument("--latent_mask_max_ratio", type=float, default=0.25)
    parser.add_argument("--prototype_extrapolation_min", type=float, default=1.5)
    parser.add_argument("--prototype_extrapolation_max", type=float, default=2.5)
    parser.add_argument("--pgld_mode", choices=PGLD_MODES, default="prototype")
    args = parser.parse_args()

    set_all_seeds(args.seed)
    manifest = load_manifest(args.manifest)
    nrrs_stats = _load_nrrs_stats(
        args.nrrs_stats,
        manifest=manifest,
        expected_eps=args.nrrs_eps,
    )
    dataset = OrthopedicManifestDataset(
        args.manifest,
        args.data_root,
        "train",
        img_size=args.img_size,
        nrrs_stats=nrrs_stats,
        nrrs_gamma=args.nrrs_gamma,
    )
    if dataset.split_mode != args.mode:
        raise ValueError(f"mode={args.mode} does not match manifest={dataset.split_mode}")
    loader = build_orthopedic_dataloader(
        dataset, batch_size=1, shuffle=False, seed=args.seed, num_workers=0
    )
    batch = next(iter(loader))
    device = _device(args.device, args.gpu)
    encoder, decoder = _create_models(
        device,
        num_prototypes=args.num_prototypes,
        prototype_momentum=args.prototype_momentum,
        latent_mask_min_ratio=args.latent_mask_min_ratio,
        latent_mask_max_ratio=args.latent_mask_max_ratio,
        prototype_extrapolation_min=args.prototype_extrapolation_min,
        prototype_extrapolation_max=args.prototype_extrapolation_max,
        pgld_mode=args.pgld_mode,
    )
    decoder.train()
    (
        loss,
        kd_loss,
        kl_loss,
        denoise_loss,
        normalized_tokens,
        assignment,
    ) = _forward_train_loss(
        batch,
        encoder=encoder,
        decoder=decoder,
        device=device,
        kl_beta=args.kl_beta,
        denoise_loss_weight=args.denoise_loss_weight,
    )
    loss.backward()
    if normalized_tokens is not None and assignment is not None:
        decoder.prototype_memory.update(normalized_tokens, assignment)
    trainable_grads = [
        parameter.grad
        for module in (decoder,)
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    missing = sum(gradient is None for gradient in trainable_grads)
    nonfinite = sum(
        gradient is not None and not bool(torch.isfinite(gradient).all())
        for gradient in trainable_grads
    )
    if missing or nonfinite:
        raise ValueError(f"Invalid gradients: missing={missing}, nonfinite={nonfinite}")
    print(
        json.dumps(
            {
                "status": "PASS",
                "mode": args.mode,
                "device": str(device),
                "batch_shape": list(batch["image"].shape),
                "nrrs_gamma": args.nrrs_gamma,
                "prototype_momentum": args.prototype_momentum,
                "loss": float(loss.item()),
                "kd_loss": float(kd_loss.item()),
                "kl_loss": float(kl_loss.item()),
                "denoise_loss": float(denoise_loss.item()),
                "trainable_gradient_tensors": len(trainable_grads),
                "missing_gradients": missing,
                "nonfinite_gradients": nonfinite,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
