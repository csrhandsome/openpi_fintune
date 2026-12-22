"""Fit the same causal, linear temporal probe independently for each SoftSim encoder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
import yaml

from force_encoder.softsim_benchmark import ABLATION
from force_encoder.softsim_benchmark import ENCODER_KEYS
from force_encoder.softsim_benchmark import FEM_RUN
from force_encoder.softsim_benchmark import PURE_RUN
from force_encoder.softsim_benchmark import checkpoint_payload
from force_encoder.softsim_benchmark import load_backbone
from force_encoder.softsim_benchmark import loader

RIDGE = 0.01


def tubelet_features(encoder, images, context):
    spatial = encoder.grid_size**2
    past = encoder.forward_features(images, context)[:, -spatial:].float().mean(dim=1)
    future = encoder.forward_features(images)[:, -spatial:].float().mean(dim=1)
    return past, future


@torch.inference_mode()
def extract_temporal(data_loader, encoders, device, split):
    first = next(iter(encoders.values()))
    context = torch.arange((first.temporal_size - 1) * first.grid_size**2, device=device)
    features = {name: ([], []) for name in encoders}
    force_changes = []
    for index, batch in enumerate(data_loader):
        if not batch["has_fem"].all():
            raise ValueError("The temporal probe requires labeled FEM samples")
        images = torch.stack((batch["left"], batch["right"]), dim=1).flatten(0, 1).to(device)
        force = batch["fem_label"][:, -2:, :, 2]
        force_changes.append((force[:, 1] - force[:, 0]).reshape(-1, 1))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for name, encoder in encoders.items():
                past, future = tubelet_features(encoder, images, context)
                features[name][0].append(past.cpu())
                features[name][1].append(future.cpu())
        if index % 40 == 0:
            print(f"{split} feature batch {index + 1}/{len(data_loader)}", flush=True)
    return {name: (torch.cat(past), torch.cat(future)) for name, (past, future) in features.items()}, torch.cat(
        force_changes
    )


def ridge_predictions(train_x, train_y, val_x):
    train_x, train_y, val_x = (tensor.double() for tensor in (train_x, train_y, val_x))
    x_mean = train_x.mean(dim=0)
    y_mean = train_y.mean(dim=0)
    centered = train_x - x_mean
    scale = centered.square().mean().sqrt().clamp_min(1e-8)
    centered = centered / scale
    covariance = centered.T @ centered / len(centered)
    covariance.diagonal().add_(RIDGE)
    weights = torch.linalg.solve(covariance, centered.T @ (train_y - y_mean) / len(centered))
    return ((val_x - x_mean) / scale) @ weights + y_mean


def score_temporal(train, val, train_force, val_force):
    train_x, train_y = train
    val_x, val_y = val
    prediction = ridge_predictions(train_x, torch.cat((train_y, train_force), dim=1), val_x)
    latent, force = prediction.split((train_y.shape[1], 1), dim=1)
    mean_only_mse = (val_y - train_y.mean(dim=0)).square().mean().item()
    latent_mse = (latent - val_y).square().mean().item()
    persistence_mse = (val_x - val_y).square().mean().item()
    return {
        "latent_mse": latent_mse,
        "latent_mean_only_mse": mean_only_mse,
        "latent_persistence_mse": persistence_mse,
        "latent_mse_over_mean_only": latent_mse / mean_only_mse if mean_only_mse > 0 else None,
        "latent_mse_over_persistence": latent_mse / persistence_mse if persistence_mse > 0 else None,
        "force_delta_z_mae_N": (force - val_force).abs().mean().item(),
        "force_delta_z_zero_change_mae_N": val_force.abs().mean().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pure", type=Path, default=PURE_RUN / "epoch_0020.pt")
    parser.add_argument("--last", type=Path, default=ABLATION / "last_tubelet/final.pt")
    parser.add_argument("--all", type=Path, default=ABLATION / "all_tubelets/final.pt")
    parser.add_argument("--candidate", nargs=2, metavar=("NAME", "PATH"), action="append", default=[])
    parser.add_argument("--fem-config", type=Path, default=FEM_RUN / "config.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-clips", type=int, default=1024)
    parser.add_argument("--val-clips", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if min(args.train_clips, args.val_clips, args.batch_size) <= 0 or args.workers < 0:
        parser.error("Clip counts and batch size must be positive and workers must be nonnegative")
    started = time.monotonic()
    checkpoints = {"pure_video": args.pure, "last_tubelet": args.last, "all_tubelets": args.all}
    for name, path in args.candidate:
        if name in checkpoints:
            parser.error(f"Duplicate model name: {name}")
        checkpoints[name] = Path(path)

    torch.set_num_threads(4)
    device = torch.device(args.device)
    pure = checkpoint_payload(args.pure)
    geometry = {key: pure["model_config"][key] for key in ENCODER_KEYS}
    if geometry["input_mode"] != "spatiotemporal":
        parser.error("The temporal probe requires video checkpoints")
    encoders = {}
    for name, checkpoint in checkpoints.items():
        payload = pure if name == "pure_video" else checkpoint_payload(checkpoint)
        if any(payload["model_config"][key] != value for key, value in geometry.items()):
            raise ValueError(f"Incompatible encoder geometry: {name}")
        encoders[name] = load_backbone(payload, device)

    config = yaml.safe_load(args.fem_config.read_text())
    train_loader = loader(config, pure["config"], "train", args.train_clips, args)
    val_loader = loader(config, pure["config"], "val", args.val_clips, args)
    if train_loader.dataset.packed.keys() & val_loader.dataset.packed.keys():
        raise ValueError("Train and validation episodes overlap")
    training, train_force = extract_temporal(train_loader, encoders, device, "train")
    validation, val_force = extract_temporal(val_loader, encoders, device, "val")
    report = {
        "protocol": {
            "context": "Spatial mean of the last visible tubelet with all earlier tubelets visible",
            "target": "Spatial mean of the final tubelet encoded with the full clip by the same EMA encoder",
            "force_target": "Per-finger signed Fz change from penultimate to final tubelet (N)",
            "predictor": "Independent ridge regression for each encoder",
            "ridge": RIDGE,
            "seed": args.seed,
            "validation_seed": 12345,
            "train_indices": train_loader.dataset.indices,
            "validation_indices": val_loader.dataset.indices,
            "checkpoints": {name: str(path) for name, path in checkpoints.items()},
            "device": args.device,
            "batch_size": args.batch_size,
        },
        "models": {
            name: score_temporal(training[name], validation[name], train_force, val_force) for name in checkpoints
        },
        "seconds": time.monotonic() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(f"Saved {args.output} in {report['seconds']:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
