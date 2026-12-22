"""Aligned SoftSim advantage benchmark runner for Sparsh and AnyTouch 2 tactile SSL encoders.

Reuses the exact split, clip indices, probes, Ridge alpha, and evaluation logic from
``softsim_advantage_bench``, and provides each episode's true uncontacted frame 0
as the background image for Sparsh/AnyTouch 2 background subtraction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional
import yaml

from force_encoder.data import preprocess_image
from force_encoder.softsim_advantage_bench import DEFAULT_JEPA_MODELS
from force_encoder.softsim_advantage_bench import FEM_RUN
from force_encoder.softsim_advantage_bench import clip_sources
from force_encoder.softsim_advantage_bench import evaluate_model
from force_encoder.softsim_benchmark import checkpoint_payload
from force_encoder.softsim_benchmark import loader as benchmark_loader
from force_encoder.softsim_tactile_adapters import load_anytouch2_adapter
from force_encoder.softsim_tactile_adapters import load_sparsh_adapter
from force_encoder.softsim_temporal_probe import RIDGE

ALL_MODELS = (
    "sparsh_dino_base",
    "sparsh_vjepa_base",
    "sparsh_dino_base_raw",
    "sparsh_vjepa_base_raw",
    "anytouch2_gelsight_mini",
    "anytouch2_gelsight",
)


def preload_episode_bgs(data_loader) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [N, 3, H, W] ImageNet-normalized frame-0 background tensors (left, right)."""
    fem = data_loader.dataset.fem
    cache: dict[tuple[str, int, str], torch.Tensor] = {}

    def get_bg(rec) -> torch.Tensor:
        key = (rec.source, rec.episode_index, rec.video_key)
        if key not in cache:
            video = fem._video(rec.video_path)  # noqa: SLF001
            ts = fem._frame_timestamp(rec, video, 0)  # noqa: SLF001
            img = fem._decode(video, ts, rec.video_path)  # noqa: SLF001
            cache[key] = preprocess_image(img, fem.image_size)
        return cache[key]

    left_bgs = []
    right_bgs = []
    for idx in data_loader.dataset.indices:
        rec, _ = fem._locate(idx)  # noqa: SLF001
        left_bgs.append(get_bg(rec.left))
        right_bgs.append(get_bg(rec.right))
    return torch.stack(left_bgs, dim=0), torch.stack(right_bgs, dim=0)


def extract_tactile_features(
    data_loader,
    left_bg_all: torch.Tensor,
    right_bg_all: torch.Tensor,
    adapter: torch.nn.Module,
    device: torch.device,
    *,
    collect_labels: bool,
):
    grid = torch.linspace(-1, 1, 7, device=device)
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    coordinates = torch.stack((x, y), dim=-1).reshape(1, 49, 2)
    spatial = adapter.grid_size**2
    store: dict[str, list[torch.Tensor]] = {
        "pooled": [],
        "reversed_pooled": [],
        "local": [],
        "last_mean": [],
        "past": [],
        "future": [],
        "cosine": [],
    }
    labels: dict[str, list[torch.Tensor]] = {}
    offset = 0
    with torch.no_grad():
        for batch in data_loader:
            video = torch.stack((batch.pop("left"), batch.pop("right")), dim=1).to(device, non_blocking=True)
            bsz = video.shape[0]
            bg = torch.stack(
                (left_bg_all[offset : offset + bsz], right_bg_all[offset : offset + bsz]),
                dim=1,
            ).to(device, non_blocking=True)
            offset += bsz
            if not batch.pop("has_fem").all():
                raise ValueError("Benchmark requires FEM labels")
            if collect_labels:
                for k, v in batch.items():
                    labels.setdefault(k, []).append(v)
            images = video.flatten(0, 1)
            bg_flat = bg.flatten(0, 1)
            reversed_images = images.flip(dims=(2,))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                full = adapter.forward_full(images, bg=bg_flat).float()
                rev_full = adapter.forward_full(reversed_images, bg=bg_flat).float()
                tokens = full.unflatten(1, (adapter.temporal_size, spatial))
                store["pooled"].append(full.mean(dim=1).unflatten(0, (-1, 2)).cpu())
                store["reversed_pooled"].append(rev_full.mean(dim=1).unflatten(0, (-1, 2)).cpu())
                store["last_mean"].append(tokens[:, -1].mean(dim=1).unflatten(0, (-1, 2)).cpu())
                last_grid = tokens[:, -1].transpose(1, 2).unflatten(-1, (adapter.grid_size, adapter.grid_size))
                last_grid = functional.adaptive_avg_pool2d(last_grid, (7, 7)).flatten(2).transpose(1, 2)
                local = torch.cat((last_grid, coordinates.expand(len(last_grid), -1, -1)), dim=-1)
                store["local"].append(local.to(torch.float16).cpu())
                past, future = adapter.tubelet_pair(images, bg=bg_flat)
                store["past"].append(past.unflatten(0, (-1, 2)).cpu())
                store["future"].append(future.unflatten(0, (-1, 2)).cpu())
                unit = functional.normalize(tokens, dim=-1)
                cosine = unit.sum(dim=-2).square().sum(dim=-1) - unit.square().sum(dim=(-2, -1))
                store["cosine"].append((cosine / (spatial * (spatial - 1))).cpu())
    if offset != len(left_bg_all):
        raise RuntimeError(f"Expected {len(left_bg_all)} clips, processed {offset}")
    feats = {k: torch.cat(v) for k, v in store.items()}
    lbls = {k: torch.cat(v) for k, v in labels.items()} if collect_labels else None
    return feats, lbls


def build_tactile_adapter(name: str, args, device: torch.device) -> torch.nn.Module:
    if name == "sparsh_dino_base":
        adapter = load_sparsh_adapter("sparsh_dino_base", args.sparsh_dino, device)
        adapter.bg_subtract = True
        return adapter
    if name == "sparsh_dino_base_raw":
        adapter = load_sparsh_adapter("sparsh_dino_base", args.sparsh_dino, device)
        adapter.bg_subtract = False
        return adapter
    if name == "sparsh_vjepa_base":
        adapter = load_sparsh_adapter("sparsh_vjepa_base", args.sparsh_vjepa, device)
        adapter.bg_subtract = True
        return adapter
    if name == "sparsh_vjepa_base_raw":
        adapter = load_sparsh_adapter("sparsh_vjepa_base", args.sparsh_vjepa, device)
        adapter.bg_subtract = False
        return adapter
    if name == "anytouch2_gelsight_mini":
        return load_anytouch2_adapter(args.anytouch2, device, sensor_name="gelsight_mini", bg_subtract=True)
    if name == "anytouch2_gelsight":
        return load_anytouch2_adapter(args.anytouch2, device, sensor_name="gelsight", bg_subtract=True)
    raise ValueError(f"Unknown model: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fem-config", type=Path, default=FEM_RUN / "config.yaml")
    parser.add_argument("--reference-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS,
        default=["sparsh_dino_base", "sparsh_vjepa_base", "anytouch2_gelsight_mini", "anytouch2_gelsight"],
    )
    parser.add_argument(
        "--sparsh-dino",
        type=Path,
        default=Path("models/external/sparsh-dino-base/dino_vitbase.safetensors"),
    )
    parser.add_argument(
        "--sparsh-vjepa",
        type=Path,
        default=Path("models/external/sparsh-vjepa-base/vjepa_vitbase.safetensors"),
    )
    parser.add_argument(
        "--anytouch2",
        type=Path,
        default=Path("models/external/anytouch2/checkpoint-4frames.pth"),
    )
    parser.add_argument("--train-clips", type=int, default=1024)
    parser.add_argument("--val-clips", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    started = time.monotonic()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    fem_config = yaml.safe_load(args.fem_config.read_text())
    pure_config = checkpoint_payload(DEFAULT_JEPA_MODELS["pure_video"])["config"]

    train_loader = benchmark_loader(fem_config, pure_config, "train", args.train_clips, args)
    val_loader = benchmark_loader(fem_config, pure_config, "val", args.val_clips, args)
    if train_loader.dataset.packed.keys() & val_loader.dataset.packed.keys():
        raise ValueError("Train and validation episodes overlap")
    if len(train_loader.dataset.fem) != 286028 or len(val_loader.dataset.fem) != 16052:
        raise ValueError(
            f"Dataset size mismatch: train={len(train_loader.dataset.fem)} val={len(val_loader.dataset.fem)}"
        )
    if args.reference_report is not None:
        ref = json.loads(args.reference_report.read_text())["protocol"]
        if train_loader.dataset.indices != ref["train_indices"]:
            raise ValueError("Train indices mismatch vs reference advantage_bench report")
        if val_loader.dataset.indices != ref["validation_indices"]:
            raise ValueError("Validation indices mismatch vs reference advantage_bench report")
        print("Verified train/val indices match reference report 100%", flush=True)

    print("Preloading episode frame-0 backgrounds (train/val)...", flush=True)
    bg_t0 = time.monotonic()
    tr_lbg, tr_rbg = preload_episode_bgs(train_loader)
    va_lbg, va_rbg = preload_episode_bgs(val_loader)
    print(f"Preloaded {len(tr_lbg)} train + {len(va_lbg)} val bg pairs in {time.monotonic() - bg_t0:.1f}s", flush=True)

    tr_sources = clip_sources(train_loader)
    va_sources = clip_sources(val_loader)

    results = {}
    tr_labels = None
    va_labels = None
    for idx, name in enumerate(args.models):
        print(f"[{idx + 1}/{len(args.models)}] Evaluating {name}", flush=True)
        adapter = build_tactile_adapter(name, args, device)
        tr_f, lbls = extract_tactile_features(
            train_loader, tr_lbg, tr_rbg, adapter, device, collect_labels=tr_labels is None
        )
        if tr_labels is None:
            tr_labels = lbls
        va_f, lbls = extract_tactile_features(
            val_loader, va_lbg, va_rbg, adapter, device, collect_labels=va_labels is None
        )
        if va_labels is None:
            va_labels = lbls
        results[name] = evaluate_model(
            name, adapter, tr_f, va_f, tr_labels, va_labels, tr_sources, va_sources, device, args.seed
        )
        del adapter, tr_f, va_f
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "protocol": {
            "version": 1,
            "seed": args.seed,
            "validation_seed": 12345,
            "train_pool_clips": len(train_loader.dataset),
            "validation_clips": len(val_loader.dataset),
            "train_indices": train_loader.dataset.indices,
            "validation_indices": val_loader.dataset.indices,
            "ridge": RIDGE,
            "bg_subtraction": "Episode frame 0 (verified uncontacted Fz ~ 0 N) for bg-subtracted variants",
            "note": (
                "Same 42-source episode split and clip indices as advantage_bench/report.json. "
                "Sparsh-DINO uses 6-channel [I_t, I_{t-2}] (4 raw frames, closest to stride 5); "
                "Sparsh-VJEPA and AnyTouch2 use 4-frame windows (stride 2 raw frames) with tubelet_size=2."
            ),
        },
        "models": results,
        "seconds": time.monotonic() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
    print(f"Saved {args.output} in {report['seconds']:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
