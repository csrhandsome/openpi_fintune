"""Aligned SoftSim benchmarks for frozen external vision/video encoders (DINOv3, V-JEPA2).

Reuses the exact dataset split, indices, probe architectures, epoch counts, and
1-epoch predictor protocol from ``softsim_benchmark``, ``softsim_temporal_probe``,
and ``softsim_predictor_benchmark``.
"""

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

from force_encoder.softsim_benchmark import action_probe
from force_encoder.softsim_benchmark import centroid_probe
from force_encoder.softsim_benchmark import contact_probe
from force_encoder.softsim_benchmark import dataset_from_config
from force_encoder.softsim_benchmark import episode_key
from force_encoder.softsim_benchmark import force_probe
from force_encoder.softsim_benchmark import geometry_proxy
from force_encoder.softsim_benchmark import loader as benchmark_loader
from force_encoder.softsim_benchmark import rankme
from force_encoder.softsim_predictor_benchmark import LEARNING_RATE
from force_encoder.softsim_predictor_benchmark import PREDICTOR_EPOCHS
from force_encoder.softsim_predictor_benchmark import VAL_SEED
from force_encoder.softsim_predictor_benchmark import batch_inputs
from force_encoder.softsim_predictor_benchmark import make_heads
from force_encoder.softsim_temporal_probe import RIDGE
from force_encoder.softsim_temporal_probe import score_temporal

DINOV3_SPECS = {
    "dinov3_vitb16": {
        "hidden_size": 768,
        "intermediate_size": 3072,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "num_register_tokens": 4,
    },
    "dinov3_vitl16": {
        "hidden_size": 1024,
        "intermediate_size": 4096,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "num_register_tokens": 4,
    },
}


def convert_dinov3_state_dict(raw_sd: dict[str, torch.Tensor], spec: dict[str, int]) -> dict[str, torch.Tensor]:
    """Convert official Meta/ModelScope DINOv3 ViT `.pth` state dict to HF `DINOv3ViTModel` keys."""
    dim = spec["hidden_size"]
    layers = spec["num_hidden_layers"]
    converted: dict[str, torch.Tensor] = {}
    used: set[str] = set()

    def take(key: str) -> torch.Tensor:
        if key not in raw_sd:
            raise KeyError(f"Missing expected DINOv3 key: {key}")
        used.add(key)
        return raw_sd[key]

    converted["embeddings.cls_token"] = take("cls_token")
    mask_token = take("mask_token")
    converted["embeddings.mask_token"] = mask_token.unsqueeze(1) if mask_token.ndim == 2 else mask_token
    converted["embeddings.register_tokens"] = take("storage_tokens")
    converted["embeddings.patch_embeddings.weight"] = take("patch_embed.proj.weight")
    converted["embeddings.patch_embeddings.bias"] = take("patch_embed.proj.bias")
    converted["norm.weight"] = take("norm.weight")
    converted["norm.bias"] = take("norm.bias")

    if "rope_embed.periods" in raw_sd:
        used.add("rope_embed.periods")

    for i in range(layers):
        prefix = f"blocks.{i}"
        dst = f"model.layer.{i}"
        converted[f"{dst}.norm1.weight"] = take(f"{prefix}.norm1.weight")
        converted[f"{dst}.norm1.bias"] = take(f"{prefix}.norm1.bias")
        converted[f"{dst}.norm2.weight"] = take(f"{prefix}.norm2.weight")
        converted[f"{dst}.norm2.bias"] = take(f"{prefix}.norm2.bias")

        qkv_w = take(f"{prefix}.attn.qkv.weight")
        q_w, k_w, v_w = qkv_w.split(dim, dim=0)
        converted[f"{dst}.attention.q_proj.weight"] = q_w.contiguous()
        converted[f"{dst}.attention.k_proj.weight"] = k_w.contiguous()
        converted[f"{dst}.attention.v_proj.weight"] = v_w.contiguous()

        qkv_b = take(f"{prefix}.attn.qkv.bias")
        q_b, k_b, v_b = qkv_b.split(dim, dim=0)
        if k_b.abs().max().item() != 0.0:
            raise ValueError(f"Layer {i} has non-zero key bias; DINOv3ViTConfig expects key_bias=False")
        converted[f"{dst}.attention.q_proj.bias"] = q_b.contiguous()
        converted[f"{dst}.attention.v_proj.bias"] = v_b.contiguous()
        if f"{prefix}.attn.qkv.bias_mask" in raw_sd:
            used.add(f"{prefix}.attn.qkv.bias_mask")

        converted[f"{dst}.attention.o_proj.weight"] = take(f"{prefix}.attn.proj.weight")
        converted[f"{dst}.attention.o_proj.bias"] = take(f"{prefix}.attn.proj.bias")
        converted[f"{dst}.layer_scale1.lambda1"] = take(f"{prefix}.ls1.gamma")
        converted[f"{dst}.layer_scale2.lambda1"] = take(f"{prefix}.ls2.gamma")
        converted[f"{dst}.mlp.up_proj.weight"] = take(f"{prefix}.mlp.fc1.weight")
        converted[f"{dst}.mlp.up_proj.bias"] = take(f"{prefix}.mlp.fc1.bias")
        converted[f"{dst}.mlp.down_proj.weight"] = take(f"{prefix}.mlp.fc2.weight")
        converted[f"{dst}.mlp.down_proj.bias"] = take(f"{prefix}.mlp.fc2.bias")

    unexpected = sorted(set(raw_sd.keys()) - used)
    if unexpected:
        raise ValueError(f"Unexpected unmapped DINOv3 keys: {unexpected}")
    return converted


class DINOv3VideoAdapter(nn.Module):
    """Wraps frozen 2D DINOv3 ViT to match the 8-tubelet x 14x14 spatial layout."""

    def __init__(self, model: nn.Module, spec: dict[str, int], *, frame_chunk: int = 64, tubelet_size: int = 2):
        super().__init__()
        self.model = model
        self.embed_dim = int(spec["hidden_size"])
        self.num_prefix_tokens = 1 + int(spec["num_register_tokens"])
        self.grid_size = 14
        self.temporal_size = 8
        self.tubelet_size = tubelet_size
        self.frame_chunk = frame_chunk
        self.is_causal_exact = True

    def _encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        outputs = []
        for start in range(0, len(frames), self.frame_chunk):
            chunk = frames[start : start + self.frame_chunk]
            tokens = self.model(pixel_values=chunk).last_hidden_state[:, self.num_prefix_tokens :]
            outputs.append(tokens)
        return torch.cat(outputs, dim=0)

    def forward_full(self, videos: torch.Tensor) -> torch.Tensor:
        # videos: [B, C, T, H, W] -> [B, temporal_size * grid_size^2, D]
        bsz, channels, frames, height, width = videos.shape
        if frames != self.temporal_size * self.tubelet_size:
            raise ValueError(f"Expected {self.temporal_size * self.tubelet_size} frames, got {frames}")
        flat = videos.permute(0, 2, 1, 3, 4).reshape(bsz * frames, channels, height, width)
        patches = self._encode_frames(flat).float()
        return patches.reshape(bsz, self.temporal_size, self.tubelet_size, -1, self.embed_dim).mean(dim=2).flatten(1, 2)

    def tubelet_pair(self, videos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Frame-independent encoder: penultimate tubelet = frames [-4:-2], final tubelet = frames [-2:].
        bsz, channels, frames, height, width = videos.shape
        if frames < 2 * self.tubelet_size:
            raise ValueError(f"Need at least {2 * self.tubelet_size} frames, got {frames}")
        tail = (
            videos[:, :, -2 * self.tubelet_size :]
            .permute(0, 2, 1, 3, 4)
            .reshape(bsz * 2 * self.tubelet_size, channels, height, width)
        )
        patches = self._encode_frames(tail).float()
        grouped = patches.reshape(bsz, 2, self.tubelet_size, -1, self.embed_dim).mean(dim=(2, 3))
        return grouped[:, 0], grouped[:, 1]


class VJEPA2VideoAdapter(nn.Module):
    """Wraps frozen V-JEPA2 encoder to match the 8-tubelet x 14x14 spatial layout."""

    def __init__(self, encoder: nn.Module, embed_dim: int, *, tubelet_size: int = 2, clip_chunk: int = 16):
        super().__init__()
        self.encoder = encoder
        self.embed_dim = int(embed_dim)
        self.grid_size = 14
        self.temporal_size = 8
        self.tubelet_size = tubelet_size
        self.clip_chunk = clip_chunk

    def _encode_videos(self, videos_btchw: torch.Tensor) -> torch.Tensor:
        outputs = []
        for start in range(0, len(videos_btchw), self.clip_chunk):
            chunk = videos_btchw[start : start + self.clip_chunk]
            outputs.append(self.encoder(pixel_values_videos=chunk).last_hidden_state)
        return torch.cat(outputs, dim=0)

    def forward_full(self, videos: torch.Tensor) -> torch.Tensor:
        # videos: [B, C, T, H, W] -> [B, T, C, H, W]
        return self._encode_videos(videos.permute(0, 2, 1, 3, 4)).float()

    def tubelet_pair(self, videos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Strictly causal: encoder sees only first (T - tubelet_size) frames for past.
        spatial = self.grid_size**2
        btchw = videos.permute(0, 2, 1, 3, 4)
        past = self._encode_videos(btchw[:, : -self.tubelet_size])[:, -spatial:].float().mean(dim=1)
        future = self._encode_videos(btchw)[:, -spatial:].float().mean(dim=1)
        return past, future


def load_dinov3_adapter(variant: str, pth_path: Path, device: torch.device) -> DINOv3VideoAdapter:
    from transformers import DINOv3ViTConfig
    from transformers import DINOv3ViTModel

    spec = DINOV3_SPECS[variant]
    cfg = DINOv3ViTConfig(
        patch_size=16,
        hidden_size=spec["hidden_size"],
        intermediate_size=spec["intermediate_size"],
        num_hidden_layers=spec["num_hidden_layers"],
        num_attention_heads=spec["num_attention_heads"],
        num_register_tokens=spec["num_register_tokens"],
        image_size=224,
        key_bias=False,
    )
    model = DINOv3ViTModel(cfg)
    raw_sd = torch.load(pth_path, map_location="cpu", weights_only=True)
    if "rope_embed.periods" in raw_sd:
        periods = raw_sd["rope_embed.periods"].float()
        expected = 1.0 / model.rope_embeddings.inv_freq.float()
        # Official .pth stores rope_embed.periods in bfloat16; allow ~1% relative rounding.
        rel_err = ((periods - expected).abs() / expected).max().item()
        if rel_err > 0.02:
            raise ValueError(f"DINOv3 rope_embed.periods mismatch: max rel err={rel_err:.4f}")
    converted = convert_dinov3_state_dict(raw_sd, spec)
    del raw_sd
    model.load_state_dict(converted, strict=True)
    del converted
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = model.to(device=device, dtype=dtype).eval().requires_grad_(requires_grad=False)
    return DINOv3VideoAdapter(model, spec)


def load_vjepa2_adapter(model_dir: Path, device: torch.device) -> VJEPA2VideoAdapter:
    from transformers import VJEPA2Model

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    full_model = VJEPA2Model.from_pretrained(str(model_dir), dtype=dtype)
    encoder = full_model.encoder
    embed_dim = int(full_model.config.hidden_size)
    del full_model
    encoder = encoder.to(device=device, dtype=dtype).eval().requires_grad_(requires_grad=False)
    return VJEPA2VideoAdapter(encoder, embed_dim)


def build_adapters(names: list[str], args, device: torch.device) -> dict[str, nn.Module]:
    paths = {
        "dinov3_vitb16": args.dinov3_vitb16,
        "dinov3_vitl16": args.dinov3_vitl16,
        "vjepa2_vitl": args.vjepa2_vitl,
    }
    adapters = {}
    for name in names:
        path = paths[name]
        if path is None or not path.exists():
            raise FileNotFoundError(f"Missing weight path for {name}: {path}")
        if name in DINOV3_SPECS:
            print(f"Loading {name} from {path}", flush=True)
            adapters[name] = load_dinov3_adapter(name, path, device)
        elif name == "vjepa2_vitl":
            print(f"Loading {name} from {path}", flush=True)
            adapters[name] = load_vjepa2_adapter(path, device)
        else:
            raise ValueError(f"Unknown model name: {name}")
    return adapters


@torch.no_grad()
def extract_all(data_loader, adapters: dict[str, nn.Module], device: torch.device, *, validation: bool):
    by_model = {name: {} for name in adapters}
    labels = {}
    grid = torch.linspace(-1, 1, 7, device=device)
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    coordinates = torch.stack((x, y), dim=-1).reshape(1, 49, 2)
    spatial = 14 * 14
    for index, batch in enumerate(data_loader):
        video = torch.stack((batch.pop("left"), batch.pop("right")), dim=1).to(device, non_blocking=True)
        if not batch.pop("has_fem").all():
            raise ValueError("The benchmark requires labeled FEM samples")
        centroid, centroid_valid = geometry_proxy(video)
        batch.update(centroid=centroid.cpu(), centroid_valid=centroid_valid.cpu())
        for key, values in batch.items():
            labels.setdefault(key, []).append(values)
        images = video.flatten(0, 1)
        fz = batch["fem_label"][:, -2:, :, 2]
        delta_fz = (fz[:, 1] - fz[:, 0]).reshape(-1, 1)
        labels.setdefault("delta_fz", []).append(delta_fz)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for name, adapter in adapters.items():
                full = adapter.forward_full(images).float()
                tokens = full.unflatten(1, (adapter.temporal_size, spatial))
                store = by_model[name]
                store.setdefault("pooled", []).append(full.mean(dim=1).unflatten(0, (-1, 2)).cpu())
                last_grid = tokens[:, -1].transpose(1, 2).unflatten(-1, (adapter.grid_size, adapter.grid_size))
                last_grid = functional.adaptive_avg_pool2d(last_grid, (7, 7)).flatten(2).transpose(1, 2)
                local = torch.cat((last_grid, coordinates.expand(len(last_grid), -1, -1)), dim=-1)
                store.setdefault("local", []).append(local.to(torch.float16).cpu())
                if isinstance(adapter, DINOv3VideoAdapter):
                    past = tokens[:, -2].mean(dim=1)
                    future = tokens[:, -1].mean(dim=1)
                else:
                    past, future = adapter.tubelet_pair(images)
                store.setdefault("past", []).append(past.cpu())
                store.setdefault("future", []).append(future.cpu())
                if validation:
                    unit = functional.normalize(tokens, dim=-1)
                    cosine = unit.sum(dim=-2).square().sum(dim=-1) - unit.square().sum(dim=(-2, -1))
                    cosine = cosine / (spatial * (spatial - 1))
                    store.setdefault("cosine", []).append(cosine.cpu())
        if index % 20 == 0:
            print(f"{'val' if validation else 'train'} feature batch {index + 1}/{len(data_loader)}", flush=True)
    return (
        {name: {key: torch.cat(vals) for key, vals in store.items()} for name, store in by_model.items()},
        {key: torch.cat(vals) for key, vals in labels.items()},
    )


def run_probes(args, device: torch.device) -> None:
    started = time.monotonic()
    config = yaml.safe_load(args.fem_config.read_text())
    pure_config = yaml.safe_load(args.pure_config.read_text())
    adapters = build_adapters(args.models, args, device)
    train_loader = benchmark_loader(config, pure_config, "train", args.train_clips, args)
    val_loader = benchmark_loader(config, pure_config, "val", args.val_clips, args)
    if train_loader.dataset.packed.keys() & val_loader.dataset.packed.keys():
        raise ValueError("Train and validation episodes overlap")
    if len(train_loader.dataset.fem) != 286028 or len(val_loader.dataset.fem) != 16052:
        raise ValueError(
            f"Dataset size mismatch vs 5090 reference: train={len(train_loader.dataset.fem)} (expected 286028), "
            f"val={len(val_loader.dataset.fem)} (expected 16052)"
        )
    training, train_labels = extract_all(train_loader, adapters, device, validation=False)
    validation, val_labels = extract_all(val_loader, adapters, device, validation=True)

    def target(lbl):
        return lbl["fem_label"][:, -1, :, [0, 1, 2, 4, 5, 6]]

    protocol = {
        "version": 1,
        "seed": args.seed,
        "validation_seed": VAL_SEED,
        "train_pool_clips": len(train_loader.dataset),
        "full_train_clips": len(train_loader.dataset.fem),
        "validation_clips": len(val_loader.dataset),
        "train_indices": train_loader.dataset.indices,
        "validation_indices": val_loader.dataset.indices,
        "device": args.device,
        "batch_size": args.batch_size,
        "input_resolution": 224,
        "image_normalization": "ImageNet RGB mean/std; bicubic resize",
        "probe_epochs": 20,
        "ridge": RIDGE,
        "checkpoints": {name: str(getattr(args, name)) for name in args.models},
        "notes": {
            "dinov3": "2D image encoder run per frame; consecutive frame pairs averaged to match tubelet_size=2.",
            "vjepa2": "Video encoder run natively at 224x224; causal past encodes first 14 frames (7 tubelets).",
            "temporal_fixed_teacher_mse": "Not applicable to external backbones (different feature spaces and dimensions).",
        },
    }
    report = {"protocol": protocol, "models": {}, "temporal_probe": {}}
    for name in args.models:
        train, val = training[name], validation[name]
        print(f"Training frozen probes for {name}", flush=True)
        report["models"][name] = {
            "embed_dim": int(adapters[name].embed_dim),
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
                "temporal_fixed_teacher_mse": None,
            },
            "next_action": action_probe(train["pooled"], val["pooled"], train_labels, val_labels, device, args.seed),
        }
        report["temporal_probe"][name] = score_temporal(
            (train["past"], train["future"]),
            (val["past"], val["future"]),
            train_labels["delta_fz"],
            val_labels["delta_fz"],
        )
    report["seconds"] = time.monotonic() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
    print(f"Saved {args.output} in {report['seconds']:.1f} seconds", flush=True)


def _pred_loader(dataset, indices, args):
    workers = {"multiprocessing_context": "spawn"} if args.workers else {}
    return DataLoader(
        Subset(dataset, indices),
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=args.device == "cuda",
        **workers,
    )


def run_predictor(args, device: torch.device) -> None:
    config = yaml.safe_load(args.fem_config.read_text())
    train = dataset_from_config(config, "train", paired=True)
    val = dataset_from_config(config, "val", paired=True)
    train_episodes = {episode_key(r.left) for r in train._streams}  # noqa: SLF001
    val_episodes = {episode_key(r.left) for r in val._streams}  # noqa: SLF001
    if train_episodes & val_episodes:
        raise ValueError("Train and validation episodes overlap")
    if len(train) != 286028 or len(val) != 16052:
        raise ValueError(
            f"Dataset size mismatch vs 5090 reference: train={len(train)} (expected 286028), "
            f"val={len(val)} (expected 16052)"
        )
    rng = torch.Generator().manual_seed(args.seed)
    epochs = args.predictor_epochs
    order = [idx for _ in range(epochs) for idx in torch.randperm(len(train), generator=rng).tolist()]
    from force_encoder.data import BalancedSourceSampler

    val_indices = list(BalancedSourceSampler(val, num_samples=args.val_clips, seed=VAL_SEED))
    model_paths = {name: str(getattr(args, name).resolve()) for name in args.models}
    protocol = {
        "epochs": epochs,
        "num_train_clips": len(order),
        "validation_indices": val_indices,
        "seed": args.seed,
        "validation_seed": VAL_SEED,
        "batch_size": args.batch_size,
        "device": args.device,
        "fem_config": str(args.fem_config.resolve()),
        "models": model_paths,
        "predictors": "Separate identically initialized two-layer MLPs for latent MSE and signed force-change MAE",
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "input_resolution": 224,
        "context": "Temporal prefix, pooled spatial tokens from the last visible tubelet (causal)",
        "target": "Final tubelet pooled latent of the same encoder and signed change from previous Fz in newtons",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock = (args.output_dir / "benchmark.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ckpt_path = args.output_dir / "predictors.pt"
    saved = torch.load(ckpt_path, weights_only=True, map_location="cpu") if ckpt_path.exists() else None
    if saved and saved["protocol"] != protocol:
        raise ValueError(
            "Existing predictor checkpoint has a different benchmark protocol. Choose another --output-dir."
        )
    print(
        json.dumps(
            {"epochs": epochs, "num_train_clips": len(order), "val_clips": len(val_indices), "models": args.models}
        ),
        flush=True,
    )

    adapters = build_adapters(args.models, args, device)
    heads = {}
    optimizers = {}
    init_by_width = {}
    for name, adapter in adapters.items():
        width = adapter.embed_dim
        if width not in init_by_width:
            torch.manual_seed(args.seed)
            init_by_width[width] = make_heads(width)
        heads[name] = deepcopy(init_by_width[width]).to(device)
        optimizers[name] = torch.optim.AdamW(heads[name].parameters(), lr=LEARNING_RATE)

    state = {
        "protocol": protocol,
        "step": 0,
        "trained_clips": 0,
        "target_sums": {
            name: torch.zeros(adapters[name].embed_dim, dtype=torch.float64, device=device) for name in adapters
        },
    }
    if saved:
        for name in adapters:
            heads[name].load_state_dict(saved["heads"][name])
            optimizers[name].load_state_dict(saved["optimizers"][name])
        state.update(
            step=saved["step"],
            trained_clips=saved["trained_clips"],
            target_sums={name: val.to(device) for name, val in saved["target_sums"].items()},
        )
        print(f"Resuming predictor training at {state['trained_clips']} clips", flush=True)

    train_loader = _pred_loader(train, order[state["trained_clips"] :], args)
    seen = state["trained_clips"]
    target_sums = state["target_sums"]
    step = state["step"]
    started = time.monotonic()
    for batch in train_loader:
        images, delta_fz = batch_inputs(batch, device)
        step += 1
        old_seen = seen
        seen += len(images) // 2
        metrics = {"step": step, "trained_clips": seen, "num_train_clips": len(order)}
        for name, adapter in adapters.items():
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                past, target = adapter.tubelet_pair(images)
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
            metrics["clips_per_second"] = (seen - state["trained_clips"]) / max(time.monotonic() - started, 1e-6)
            print(json.dumps(metrics, allow_nan=False), flush=True)
        if seen == len(order) or old_seen // 8000 != seen // 8000:
            tmp = args.output_dir / "predictors.tmp"
            torch.save(
                {
                    "protocol": protocol,
                    "step": step,
                    "trained_clips": seen,
                    "target_sums": target_sums,
                    "heads": {name: h.state_dict() for name, h in heads.items()},
                    "optimizers": {name: opt.state_dict() for name, opt in optimizers.items()},
                },
                tmp,
            )
            tmp.replace(ckpt_path)

    if seen != len(order):
        raise RuntimeError(f"Expected {len(order)} training clips, got {seen}")

    val_loader = _pred_loader(val, val_indices, args)
    sums = {name: torch.zeros(5, dtype=torch.float64, device=device) for name in adapters}
    means = {name: value / (2 * seen) for name, value in target_sums.items()}
    count = 0
    with torch.no_grad():
        for batch in val_loader:
            images, delta_fz = batch_inputs(batch, device)
            count += len(images)
            for name, adapter in adapters.items():
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    past, target = adapter.tubelet_pair(images)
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
            "embed_dim": int(adapters[name].embed_dim),
            "latent_mse": mse,
            "latent_mean_only_mse": mean,
            "latent_persistence_mse": persistence,
            "latent_mse_over_mean_only": mse / mean if mean > 0 else None,
            "latent_mse_over_persistence": mse / persistence if persistence > 0 else None,
            "force_delta_z_mae_N": mae,
            "force_delta_z_zero_change_mae_N": zero,
        }
    report = {
        "protocol": protocol,
        "trained_clips_per_model": seen,
        "optimizer_steps_per_model": step,
        "models": results,
        "seconds": time.monotonic() - started,
    }
    tmp = args.output_dir / "report.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output_dir / "report.json")
    print(json.dumps(report["models"], indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("probes", "predictor"), required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("dinov3_vitb16", "dinov3_vitl16", "vjepa2_vitl"),
        default=["dinov3_vitb16", "dinov3_vitl16", "vjepa2_vitl"],
    )
    parser.add_argument(
        "--dinov3-vitb16",
        type=Path,
        default=Path("models/external/dinov3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"),
    )
    parser.add_argument(
        "--dinov3-vitl16",
        type=Path,
        default=Path("models/external/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"),
    )
    parser.add_argument("--vjepa2-vitl", type=Path, default=Path("models/external/vjepa2-vitl-fpc64-256"))
    parser.add_argument("--fem-config", type=Path, required=True)
    parser.add_argument("--pure-config", type=Path, help="Required for --mode probes")
    parser.add_argument("--output", type=Path, help="JSON output path for --mode probes")
    parser.add_argument("--output-dir", type=Path, help="Output directory for --mode predictor")
    parser.add_argument("--train-clips", type=int, default=1024)
    parser.add_argument("--val-clips", type=int, default=640)
    parser.add_argument("--predictor-epochs", type=int, default=PREDICTOR_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.mode == "probes" and (args.pure_config is None or args.output is None):
        parser.error("--mode probes requires --pure-config and --output")
    if args.mode == "predictor" and args.output_dir is None:
        parser.error("--mode predictor requires --output-dir")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.mode == "probes":
        run_probes(args, device)
    else:
        run_predictor(args, device)


if __name__ == "__main__":
    main()
