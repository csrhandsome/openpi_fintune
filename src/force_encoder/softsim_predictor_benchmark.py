"""Compare pure-video and FEM encoders with one full training epoch per frozen predictor."""

from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader
from torch.utils.data import Subset
import yaml

from force_encoder.data import BalancedSourceSampler
from force_encoder.softsim_benchmark import BASE
from force_encoder.softsim_benchmark import ENCODER_KEYS
from force_encoder.softsim_benchmark import FEM_RUN
from force_encoder.softsim_benchmark import PURE_RUN
from force_encoder.softsim_benchmark import checkpoint_payload
from force_encoder.softsim_benchmark import dataset_from_config
from force_encoder.softsim_benchmark import episode_key
from force_encoder.softsim_benchmark import load_backbone
from force_encoder.softsim_temporal_probe import tubelet_features

FEM_LATEST = BASE / "softsim_video_jepa_fem_tubelet_attention_swanlab" / "latest.pt"
OUTPUT = Path("outputs/force_encoder/softsim_benchmark/at4qbtos/predictor_one_epoch")
PREDICTOR_EPOCHS = 1
LEARNING_RATE = 0.001
VAL_SEED = 12345


def data_loader(dataset, indices, args):
    workers = {"multiprocessing_context": "spawn"} if args.workers else {}
    return DataLoader(
        Subset(dataset, indices),
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=args.device == "cuda",
        **workers,
    )


def batch_inputs(batch, device):
    if not batch["has_fem"].all():
        raise ValueError("The benchmark requires FEM labels for every clip")
    images = torch.stack((batch["left"], batch["right"]), dim=1).flatten(0, 1).to(device)
    fz = batch["fem_label"][:, -2:, :, 2]
    delta_fz = (fz[:, 1] - fz[:, 0]).reshape(-1, 1).to(device)
    return images, delta_fz


@torch.no_grad()
def encode(encoder, images, context):
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
        return tubelet_features(encoder, images, context)


def make_heads(width):
    return nn.ModuleDict(
        {
            "latent": nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)),
            "delta_fz": nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1)),
        }
    )


def train_predictors(loader, encoders, heads, optimizers, context, device, state, output):
    seen = state["trained_clips"]
    target_sums = state["target_sums"]
    started = time.monotonic()
    step = state["step"]
    for batch in loader:
        images, delta_fz = batch_inputs(batch, device)
        step += 1
        old_seen = seen
        seen += len(images) // 2
        metrics = {"step": step, "trained_clips": seen, "num_train_clips": state["protocol"]["num_train_clips"]}
        for name, encoder in encoders.items():
            past, target = encode(encoder, images, context)
            predictor = heads[name]
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            latent_loss = functional.mse_loss(predictor["latent"](past), target)
            force_loss = functional.l1_loss(predictor["delta_fz"](past), delta_fz)
            (latent_loss + force_loss).backward()
            for head in predictor.values():
                nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            target_sums[name] += target.double().sum(dim=0)
            metrics[name] = {"latent_mse": latent_loss.item(), "delta_fz_mae_N": force_loss.item()}
        if step == 1 or step % 100 == 0:
            metrics["clips_per_second"] = (seen - state["trained_clips"]) / (time.monotonic() - started)
            print(json.dumps(metrics, allow_nan=False), flush=True)
        if seen == state["protocol"]["num_train_clips"] or old_seen // 8000 != seen // 8000:
            temporary = output / "predictors.tmp"
            torch.save(
                {
                    "protocol": state["protocol"],
                    "step": step,
                    "trained_clips": seen,
                    "target_sums": target_sums,
                    "heads": {name: predictor.state_dict() for name, predictor in heads.items()},
                    "optimizers": {name: optimizer.state_dict() for name, optimizer in optimizers.items()},
                },
                temporary,
            )
            temporary.replace(output / "predictors.pt")
    return seen, step


@torch.no_grad()
def evaluate(loader, encoders, heads, context, device, target_sums, trained_clips):
    sums = {name: torch.zeros(5, dtype=torch.float64, device=device) for name in encoders}
    means = {name: value / (2 * trained_clips) for name, value in target_sums.items()}
    count = 0
    for batch in loader:
        images, delta_fz = batch_inputs(batch, device)
        count += len(images)
        for name, encoder in encoders.items():
            past, target = encode(encoder, images, context)
            predictor = heads[name]
            sums[name] += torch.stack(
                (
                    (predictor["latent"](past) - target).square().mean(dim=1).sum(),
                    (means[name] - target).square().mean(dim=1).sum(),
                    (past - target).square().mean(dim=1).sum(),
                    (predictor["delta_fz"](past) - delta_fz).abs().sum(),
                    delta_fz.abs().sum(),
                )
            )
    results = {}
    for name, values in sums.items():
        mse, mean, persistence, mae, zero = (values / count).tolist()
        results[name] = {
            "latent_mse": mse,
            "latent_mean_only_mse": mean,
            "latent_persistence_mse": persistence,
            "latent_mse_over_mean_only": mse / mean if mean > 0 else None,
            "latent_mse_over_persistence": mse / persistence if persistence > 0 else None,
            "force_delta_z_mae_N": mae,
            "force_delta_z_zero_change_mae_N": zero,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pure", type=Path, default=PURE_RUN / "epoch_0020.pt")
    parser.add_argument("--latest", type=Path, default=FEM_LATEST)
    parser.add_argument("--fem-config", type=Path, default=FEM_RUN / "config.yaml")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-clips", type=int, default=640)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if min(args.batch_size, args.val_clips) < 1 or args.workers < 0:
        parser.error("Batch size and validation count must be positive and worker count must be nonnegative")

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    config = yaml.safe_load(args.fem_config.read_text())
    train = dataset_from_config(config, "train", paired=True)
    val = dataset_from_config(config, "val", paired=True)
    train_episodes = {episode_key(record.left) for record in train._streams}  # noqa: SLF001
    val_episodes = {episode_key(record.left) for record in val._streams}  # noqa: SLF001
    if train_episodes & val_episodes:
        raise ValueError("Train and validation episodes overlap")
    rng = torch.Generator().manual_seed(args.seed)
    order = [index for _ in range(PREDICTOR_EPOCHS) for index in torch.randperm(len(train), generator=rng).tolist()]
    val_indices = list(BalancedSourceSampler(val, num_samples=args.val_clips, seed=VAL_SEED))
    checkpoints = {"pure_video": args.pure, "latest": args.latest}
    protocol = {
        "epochs": PREDICTOR_EPOCHS,
        "num_train_clips": len(order),
        "validation_indices": val_indices,
        "seed": args.seed,
        "validation_seed": VAL_SEED,
        "batch_size": args.batch_size,
        "device": args.device,
        "fem_config": str(args.fem_config.resolve()),
        "checkpoints": {
            name: {"path": str(path.resolve()), "mtime_ns": path.stat().st_mtime_ns}
            for name, path in checkpoints.items()
        },
        "predictors": "Separate identically initialized two-layer MLPs for latent MSE and signed force-change MAE",
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "context": "Temporal prefix, pooled spatial tokens from the last visible tubelet",
        "target": "Final tubelet pooled latent of the same encoder and signed change from previous Fz in newtons",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    output_lock = (args.output / "benchmark.lock").open("a")
    fcntl.flock(output_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    checkpoint_path = args.output / "predictors.pt"
    saved = torch.load(checkpoint_path, weights_only=True, map_location="cpu") if checkpoint_path.exists() else None
    if saved and saved["protocol"] != protocol:
        raise ValueError("Existing predictor checkpoint has a different benchmark protocol. Choose another --output.")
    print(
        json.dumps({"epochs": PREDICTOR_EPOCHS, "num_train_clips": len(order), "val_clips": len(val_indices)}),
        flush=True,
    )

    encoders = {}
    for name, path in checkpoints.items():
        payload = checkpoint_payload(path)
        encoders[name] = load_backbone(payload, device)
        del payload
    pure = encoders["pure_video"]
    if any(encoders["latest"].config[key] != pure.config[key] for key in ENCODER_KEYS):
        raise ValueError("Pure-video and FEM checkpoints must use the same encoder geometry")
    if pure.input_mode != "spatiotemporal":
        raise ValueError("The predictor benchmark requires video encoders")
    context = torch.arange((pure.temporal_size - 1) * pure.grid_size**2, device=device)
    initial = make_heads(pure.embed_dim)
    heads = {name: deepcopy(initial).to(device) for name in encoders}
    optimizers = {name: torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE) for name, head in heads.items()}
    state = {
        "protocol": protocol,
        "step": 0,
        "trained_clips": 0,
        "target_sums": {name: torch.zeros(pure.embed_dim, dtype=torch.float64, device=device) for name in encoders},
    }
    if saved:
        for name, head in heads.items():
            head.load_state_dict(saved["heads"][name])
            optimizers[name].load_state_dict(saved["optimizers"][name])
        state.update(
            step=saved["step"],
            trained_clips=saved["trained_clips"],
            target_sums={name: value.to(device) for name, value in saved["target_sums"].items()},
        )
        print(f"Resuming predictor training at {state['trained_clips']} clips", flush=True)

    train_loader = data_loader(train, order[state["trained_clips"] :], args)
    trained_clips, steps = train_predictors(
        train_loader, encoders, heads, optimizers, context, device, state, args.output
    )
    if trained_clips != len(order):
        raise RuntimeError(f"Expected {len(order)} training clips, got {trained_clips}")
    val_loader = data_loader(val, val_indices, args)
    report = {
        "protocol": protocol,
        "trained_clips_per_model": trained_clips,
        "optimizer_steps_per_model": steps,
        "models": evaluate(val_loader, encoders, heads, context, device, state["target_sums"], trained_clips),
    }
    temporary = args.output / "report.tmp"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output / "report.json")
    print(json.dumps(report["models"], indent=2), flush=True)


if __name__ == "__main__":
    main()
