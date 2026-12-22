"""Frozen SoftSim touch benchmarks with a shared episode split and probe protocol."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from functools import partial
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import yaml

from force_encoder.data import BalancedSourceSampler
from force_encoder.data import LeRobotTactileDataset
from force_encoder.data import PairedTactileFemDataset
from force_encoder.model import ImageEncoder
from force_encoder.model import ImageJEPA

BASE = Path("checkpoints/force_encoder")
PURE_RUN = BASE / "jepa_video16_tube2_ema_soft_sim_packed_5090_20epochs_20261204"
FEM_RUN = BASE / "jepa_video16_tube2_ema_soft_sim_fem_5090_20epochs"
ABLATION = BASE / "softsim_temporal_fem_20261208"
ENCODER_KEYS = (
    "image_size",
    "patch_size",
    "embed_dim",
    "depth",
    "num_heads",
    "mlp_ratio",
    "input_mode",
    "num_frames",
    "tubelet_size",
)
STATE = "observation.state"
ACTION = "action"


def dataset_from_config(config, split, *, paired):
    data = {key: value for key, value in config["data"].items() if key != "fem_stats_path"}
    model = config["model"]
    data.update(split=split, seed=config["seed"], image_size=model["image_size"], num_frames=model["num_frames"])
    if paired:
        return PairedTactileFemDataset(**data, tubelet_size=model["tubelet_size"], fem_dim=11)
    return LeRobotTactileDataset(**data)


def episode_key(record):
    return record.source, record.episode_index


class BenchmarkClips(Dataset):
    def __init__(self, fem, packed, indices):
        self.fem = fem
        self.indices = indices
        self.packed = {episode_key(record): record for record in packed._streams}  # noqa: SLF001
        fem_keys = {episode_key(record.left): record.left.length for record in fem._streams}  # noqa: SLF001
        if fem_keys != {key: record.length for key, record in self.packed.items()}:
            raise ValueError("Packed and FEM episode identities or lengths differ")
        self.cache = OrderedDict()
        self.action_enabled = True
        for source in packed.summary["sources"]:
            info = json.loads(Path(source["info_file"]).read_text())
            if not {STATE, ACTION} <= info["features"].keys():
                self.action_enabled = False

    def __len__(self):
        return len(self.indices)

    def action_rows(self, record):
        path = record.data_path
        if path not in self.cache:
            table = pq.read_table(path, columns=["episode_index", "frame_index", STATE, ACTION])
            self.cache[path] = (
                table["episode_index"].to_numpy(),
                table["frame_index"].to_numpy(),
                np.asarray(table[STATE].to_pylist(), dtype=np.float32),
                np.asarray(table[ACTION].to_pylist(), dtype=np.float32),
            )
            if len(self.cache) > 8:
                self.cache.popitem(last=False)
        self.cache.move_to_end(path)
        return self.cache[path]

    def __getitem__(self, index):
        idx = self.indices[index]
        record, start = self.fem._locate(idx)  # noqa: SLF001
        sample = self.fem[idx]
        final_frame = start + (self.fem.num_frames - 1) * self.fem.clip_frame_step
        labels = self.fem._episode_fem_labels(record)  # noqa: SLF001
        pair = labels[[final_frame - 1, final_frame]]
        if record.fem_arm_index is not None:
            pair = pair[:, record.fem_arm_index]
        sample["delta_z"] = torch.from_numpy(np.abs(pair[1, :, 2] - pair[0, :, 2]))
        shear = np.linalg.norm(pair[..., :2], axis=-1)
        sample["delta_xy"] = torch.from_numpy(np.abs(shear[1] - shear[0]))
        if self.action_enabled:
            packed = self.packed[episode_key(record.left)]
            episodes, frames, states, actions = self.action_rows(packed)
            rows = np.flatnonzero(episodes == packed.episode_index)
            if len(rows) != packed.length or not np.array_equal(frames[rows], np.arange(packed.length)):
                raise ValueError(f"Action frames do not line up for {episode_key(packed)}")
            sample["state"] = torch.from_numpy(states[rows[final_frame]])
            sample["action"] = torch.from_numpy(actions[rows[min(final_frame + 1, packed.length - 1)]])
            sample["action_valid"] = final_frame + 1 < packed.length
        return sample


class AttentiveProbe(nn.Module):
    def __init__(self, dim, outputs):
        super().__init__()
        self.key = nn.Linear(dim, 32, bias=False)
        self.query = nn.Parameter(torch.randn(32) / 32**0.5)
        self.head = nn.Linear(dim, outputs)

    def forward(self, tokens):
        weights = (self.key(tokens) @ self.query).softmax(dim=-1)
        pooled = (weights.unsqueeze(-1) * tokens).sum(dim=-2)
        return self.head(pooled)


def checkpoint_payload(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def load_backbone(payload, device):
    config = payload["model_config"]
    if config["target_mode"] != "ema":
        raise ValueError("This benchmark compares EMA checkpoints")
    encoder = ImageEncoder(**{key: config[key] for key in ENCODER_KEYS})
    prefix = "target_encoder."
    encoder.load_state_dict(
        {key[len(prefix) :]: value for key, value in payload["model"].items() if key.startswith(prefix)}
    )
    return encoder.to(device).eval().requires_grad_(requires_grad=False)


def fixed_predictor(payload, device):
    model = ImageJEPA(**payload["model_config"])
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    del model.context_encoder, model.target_encoder
    return model.to(device).requires_grad_(requires_grad=False)


def temporal_prediction(predictor, visible, context_indices, target_indices):
    context = predictor.context_projection(visible)
    positions = predictor.predictor_pos_embed.to(context.dtype)
    context = context + positions[:, context_indices]
    queries = predictor.mask_token.to(context.dtype) + positions[:, target_indices]
    inputs = torch.cat((context, queries.expand(len(context), -1, -1)), dim=1)
    return predictor.prediction_head(predictor.predictor(inputs)[:, len(context_indices) :])


def geometry_proxy(video):
    """Centroid of RGB change between the first and last sampled frames."""
    rgb_scale = video.new_tensor([0.229, 0.224, 0.225])[None, None, :, None, None]
    diff = ((video[:, :, :, -1] - video[:, :, :, 0]) * rgb_scale).abs().mean(dim=2)
    weights = (diff - (8 / 255)).clamp_min(0)
    mass = weights.sum(dim=(-1, -2))
    axis = torch.arange(video.shape[-1], device=video.device, dtype=video.dtype)
    x = (weights.sum(dim=-2) * axis).sum(dim=-1) / mass.clamp_min(1e-6)
    y = (weights.sum(dim=-1) * axis).sum(dim=-1) / mass.clamp_min(1e-6)
    return torch.stack((x, y), dim=-1), mass > 4


@torch.no_grad()
def extract(loader, encoders, predictor, device, *, validation):
    by_encoder = {name: {} for name in encoders}
    labels = {}
    first = next(iter(encoders.values()))
    spatial = first.grid_size**2
    # Hide one complete penultimate tubelet before the encoder sees the clip.
    held = torch.arange((first.temporal_size - 2) * spatial, (first.temporal_size - 1) * spatial, device=device)
    visible = torch.arange(first.temporal_size * spatial, device=device)
    visible = visible[(visible < held[0]) | (visible > held[-1])]
    grid = torch.linspace(-1, 1, 7, device=device)
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    coordinates = torch.stack((x, y), dim=-1).reshape(1, 49, 2)
    for index, batch in enumerate(loader):
        video = torch.stack((batch.pop("left"), batch.pop("right")), dim=1).to(device, non_blocking=True)
        if not batch.pop("has_fem").all():
            raise ValueError("The benchmark requires labeled FEM samples")
        centroid, centroid_valid = geometry_proxy(video)
        batch.update(centroid=centroid.cpu(), centroid_valid=centroid_valid.cpu())
        for key, values in batch.items():
            labels.setdefault(key, []).append(values)
        images = video.flatten(0, 1)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for name, encoder in encoders.items():
                full = encoder.forward_features(images).float()
                tokens = full.unflatten(1, (first.temporal_size, spatial))
                features = by_encoder[name]
                pooled = full.mean(dim=1).unflatten(0, (-1, 2))
                features.setdefault("pooled", []).append(pooled.cpu())
                last_grid = tokens[:, -1].transpose(1, 2).unflatten(-1, (first.grid_size, first.grid_size))
                last_grid = functional.adaptive_avg_pool2d(last_grid, (7, 7)).flatten(2).transpose(1, 2)
                local = torch.cat((last_grid, coordinates.expand(len(last_grid), -1, -1)), dim=-1)
                features.setdefault("local", []).append(local.to(torch.float16).cpu())
                if validation:
                    unit = functional.normalize(tokens, dim=-1)
                    cosine = unit.sum(dim=-2).square().sum(dim=-1) - unit.square().sum(dim=(-2, -1))
                    cosine = cosine / (spatial * (spatial - 1))
                    features.setdefault("cosine", []).append(cosine.cpu())
                    if name == "pure_video":
                        fixed_target = functional.layer_norm(full[:, held], (full.shape[-1],))
                    masked = encoder.forward_features(images, visible)
                    pred = temporal_prediction(predictor, masked, visible, held).float()
                    features.setdefault("temporal", []).append((pred - fixed_target).square().mean((1, 2)).cpu())
        if index % 20 == 0:
            print(f"{'val' if validation else 'train'} feature batch {index + 1}/{len(loader)}", flush=True)
    return (
        {name: {key: torch.cat(values) for key, values in features.items()} for name, features in by_encoder.items()},
        {key: torch.cat(values) for key, values in labels.items()},
    )


def rankme(features):
    singular = torch.linalg.svdvals(features.float())
    if singular.sum() == 0:
        return 0.0
    probs = singular / singular.sum()
    return float((-torch.special.xlogy(probs, probs).sum()).exp())


def train_probe(factory, train_x, train_y, val_x, *, seed, device, classification=False):
    torch.manual_seed(seed)
    probe = factory().to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3)
    if classification:
        mean, std = train_y.new_tensor(0), train_y.new_tensor(1)
        prevalence = train_y.mean()
        pos_weight = ((1 - prevalence) / prevalence).to(device)
    else:
        mean = train_y.mean(0)
        std = train_y.std(0, unbiased=False).clamp_min(1e-6)
    targets = (train_y - mean) / std
    rng = torch.Generator().manual_seed(seed)
    for _ in range(20):
        for batch in torch.randperm(len(train_x), generator=rng).split(128):
            y = targets[batch].to(device)
            pred = probe(train_x[batch].float().to(device))
            loss = (
                functional.binary_cross_entropy_with_logits(pred, y, pos_weight=pos_weight)
                if classification
                else functional.mse_loss(pred, y)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        pred = torch.cat([probe(part.float().to(device)).cpu() for part in val_x.split(128)])
    return pred * std + mean


def errors_on_slice(errors, mask):
    return {
        "fingers": int(mask.sum()),
        "force_mae_N": float(errors[mask, :3].mean()) if mask.any() else None,
        "torque_mae_Nm": float(errors[mask, 3:].mean()) if mask.any() else None,
    }


def force_probe(train, val, train_y, val_y, labels, device, seed):
    val_y = val_y.flatten(0, 1)
    z_delta = labels["delta_z"].flatten()
    xy_delta = labels["delta_xy"].flatten()
    event = z_delta >= z_delta.quantile(0.85)
    shear = (z_delta <= z_delta.quantile(0.50)) & (xy_delta >= xy_delta.quantile(0.75))
    shear &= xy_delta > 0
    results = {}
    for fraction in (0.01, 0.10, 1.0):
        clips = max(1, round(fraction * len(train_y)))
        count = clips * 2
        factory = partial(AttentiveProbe, train.shape[-1], 6)
        pred = train_probe(factory, train[:count], train_y[:clips].flatten(0, 1), val, seed=seed, device=device)
        errors = (pred - val_y).abs()
        results[f"{fraction:.0%}"] = {
            "train_clips": clips,
            "force_xyz_mae_N": errors[:, :3].mean(dim=0).tolist(),
            "torque_xyz_mae_Nm": errors[:, 3:].mean(dim=0).tolist(),
            "force_mae_N": float(errors[:, :3].mean()),
            "torque_mae_Nm": float(errors[:, 3:].mean()),
            "high_delta_fz": errors_on_slice(errors, event),
            "tangential_change": errors_on_slice(errors, shear),
        }
    return results


def contact_probe(train, val, train_labels, val_labels, device, seed):
    train_y, val_y = (labels["fem_label"][:, -1, :, 2].abs().flatten() for labels in (train_labels, val_labels))
    train_mask, val_mask = train_y <= 0.30, val_y <= 0.30
    y, truth = (train_y[train_mask] >= 0.05).float(), val_y[val_mask] >= 0.05
    counts = {
        "train_positive": int(y.sum()),
        "train_negative": int((1 - y).sum()),
        "val_positive": int(truth.sum()),
        "val_negative": int((~truth).sum()),
    }
    if not all(counts.values()):
        return {**counts, "balanced_accuracy": None, "reason": "A split lacks one of the two classes"}
    factory = partial(AttentiveProbe, train.shape[-1], 1)
    pred = (
        train_probe(
            factory, train[train_mask], y[:, None], val[val_mask], seed=seed, device=device, classification=True
        ).flatten()
        >= 0
    )
    return {**counts, "balanced_accuracy": float((pred[truth].float().mean() + (~pred[~truth]).float().mean()) / 2)}


def centroid_probe(train, val, train_labels, val_labels, device, seed):
    train_mask, val_mask = (labels["centroid_valid"].flatten() for labels in (train_labels, val_labels))
    counts = {"train_fingers": int(train_mask.sum()), "val_fingers": int(val_mask.sum())}
    if not all(counts.values()):
        return {**counts, "euclidean_error_px": None, "reason": "No valid image-change centroids in a split"}
    factory = partial(AttentiveProbe, train.shape[-1], 2)
    coords = train_labels["centroid"].flatten(0, 1)
    pred = train_probe(factory, train[train_mask], coords[train_mask], val[val_mask], seed=seed, device=device)
    return {
        **counts,
        "euclidean_error_px": float((pred - val_labels["centroid"].flatten(0, 1)[val_mask]).norm(dim=-1).mean()),
    }


def action_probe(train, val, train_labels, val_labels, device, seed):
    if "action" not in train_labels or "action" not in val_labels:
        return {"mse": None, "reason": "Packed data lacks action and observation.state"}
    train_mask, val_mask = (labels["action_valid"] for labels in (train_labels, val_labels))
    if not train_mask.any() or not val_mask.any():
        return {"mse": None, "reason": "No within-episode next-action targets"}
    mean = train_labels["state"][train_mask].mean(0)
    std = train_labels["state"][train_mask].std(0, unbiased=False).clamp_min(1e-6)
    train_x, val_x = (
        torch.cat((features.flatten(1), (labels["state"] - mean) / std), dim=1)[mask]
        for features, labels, mask in ((train, train_labels, train_mask), (val, val_labels, val_mask))
    )
    targets = train_labels["action"][train_mask]

    def factory():
        return nn.Sequential(nn.Linear(train_x.shape[1], 128), nn.GELU(), nn.Linear(128, targets.shape[1]))

    pred = train_probe(factory, train_x, targets, val_x, seed=seed, device=device)
    error = (pred - val_labels["action"][val_mask]).square()
    scale = targets.std(0, unbiased=False)
    varying = scale > 1e-6
    return {
        "mse": float(error.mean()),
        "mse_per_dimension": error.mean(0).tolist(),
        "normalized_mse_varying_dims": float((error[:, varying] / scale[varying].square()).mean())
        if varying.any()
        else None,
        "train_clips": int(train_mask.sum()),
        "val_clips": int(val_mask.sum()),
    }


def loader(config, pure_config, split, count, args):
    fem = dataset_from_config(config, split, paired=True)
    packed = dataset_from_config(pure_config, split, paired=False)
    if split == "val":
        indices = list(BalancedSourceSampler(fem, num_samples=count, seed=12345))
    else:
        indices = np.random.default_rng(args.seed).choice(len(fem), min(count, len(fem)), replace=False).tolist()
    dataset = BenchmarkClips(fem, packed, indices)
    kwargs = {"multiprocessing_context": "spawn"} if args.workers else {}
    return DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.workers, pin_memory=args.device == "cuda", **kwargs
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pure", type=Path, default=PURE_RUN / "epoch_0020.pt")
    parser.add_argument("--last", type=Path, default=ABLATION / "last_tubelet/final.pt")
    parser.add_argument("--all", type=Path, default=ABLATION / "all_tubelets/final.pt")
    parser.add_argument("--candidate", type=Path, help="Include a new checkpoint alongside the three references")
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
    torch.set_num_threads(4)
    device = torch.device(args.device)
    checkpoints = {"pure_video": args.pure, "last_tubelet": args.last, "all_tubelets": args.all}
    if args.candidate is not None:
        checkpoints["candidate"] = args.candidate
    pure = checkpoint_payload(args.pure)
    encoders = {"pure_video": load_backbone(pure, device)}
    for name, checkpoint in checkpoints.items():
        if name == "pure_video":
            continue
        item = checkpoint_payload(checkpoint)
        if any(item["model_config"][key] != pure["model_config"][key] for key in ENCODER_KEYS):
            raise ValueError(f"Incompatible encoder geometry: {name}")
        encoders[name] = load_backbone(item, device)
    predictor = fixed_predictor(pure, device)
    config = yaml.safe_load(args.fem_config.read_text())
    train_loader = loader(config, pure["config"], "train", args.train_clips, args)
    val_loader = loader(config, pure["config"], "val", args.val_clips, args)
    overlap = train_loader.dataset.packed.keys() & val_loader.dataset.packed.keys()
    if overlap:
        raise ValueError("Train and validation episodes overlap")
    training, train_labels = extract(train_loader, encoders, predictor, device, validation=False)
    validation, val_labels = extract(val_loader, encoders, predictor, device, validation=True)
    report = {
        "protocol": {
            "version": 1,
            "seed": args.seed,
            "validation_seed": 12345,
            "train_pool_clips": len(train_loader.dataset),
            "full_train_clips": len(train_loader.dataset.fem),
            "validation_clips": len(val_loader.dataset),
            "train_indices": train_loader.dataset.indices,
            "validation_indices": val_loader.dataset.indices,
            "checkpoints": {k: str(v) for k, v in checkpoints.items()},
            "device": args.device,
            "batch_size": args.batch_size,
        },
        "models": {},
    }

    def target(labels):
        return labels["fem_label"][:, -1, :, [0, 1, 2, 4, 5, 6]]

    for name, train in training.items():
        val = validation[name]
        print(f"Training frozen probes for {name}", flush=True)
        report["models"][name] = {
            "health": {
                "rankme": rankme(val["pooled"].flatten(1)),
                "spatial_cosine": float(val["cosine"].mean()),
            },
            "force_torque": force_probe(
                train["local"], val["local"], target(train_labels), target(val_labels), val_labels, device, args.seed
            ),
            "anti_discard": {
                "centroid": centroid_probe(train["local"], val["local"], train_labels, val_labels, device, args.seed),
                "light_contact": contact_probe(
                    train["local"], val["local"], train_labels, val_labels, device, args.seed
                ),
                "temporal_fixed_teacher_mse": float(val["temporal"].mean()),
            },
            "next_action": action_probe(train["pooled"], val["pooled"], train_labels, val_labels, device, args.seed),
        }
    baseline = report["models"]["pure_video"]["health"]["rankme"]
    for result in report["models"].values():
        result["health"]["rankme_change_pct"] = 100 * (result["health"]["rankme"] / baseline - 1) if baseline else None
    report["seconds"] = time.monotonic() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(f"Saved {args.output} in {report['seconds']:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
