"""Comprehensive, scale-fair tactile physics and dynamics benchmark for SoftSim.

Compares frozen tactile JEPA checkpoints alongside external vision/video encoders
(DINOv3, V-JEPA2) on the exact same 42-source SoftSim split and clip indices:
  1. Continuum-mechanics state (6-DoF wrench, force direction, elastic energy,
     max indentation displacement, log von Mises stress, min Jacobian).
  2. Dual-finger grasp wrench (net force, squeeze force, net torque).
  3. Causal temporal dynamics (6-DoF wrench/energy/disp rates, loading phase,
     arrow-of-time classification and temporal sensitivity).
  4. Scale-normalized next-action readout (Ridge & LayerNorm MLP) and
     leave-tasks-out probe transfer.
  5. Representation geometry and same-GPU inference efficiency.
"""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional
import yaml

from force_encoder.softsim_benchmark import ABLATION
from force_encoder.softsim_benchmark import BASE
from force_encoder.softsim_benchmark import FEM_RUN
from force_encoder.softsim_benchmark import PURE_RUN
from force_encoder.softsim_benchmark import AttentiveProbe
from force_encoder.softsim_benchmark import checkpoint_payload
from force_encoder.softsim_benchmark import load_backbone
from force_encoder.softsim_benchmark import loader as benchmark_loader
from force_encoder.softsim_benchmark import rankme
from force_encoder.softsim_external_benchmark import build_adapters
from force_encoder.softsim_temporal_probe import RIDGE

FEM_LATEST = BASE / "softsim_video_jepa_fem_tubelet_attention_swanlab" / "latest.pt"
FEM_BEST = BASE / "softsim_video_jepa_fem_tubelet_attention_swanlab" / "best.pt"
DEFAULT_JEPA_MODELS = {
    "pure_video": PURE_RUN / "epoch_0020.pt",
    "last_tubelet": ABLATION / "last_tubelet/final.pt",
    "all_tubelets": ABLATION / "all_tubelets/final.pt",
    "at4qbtos_latest": FEM_LATEST,
    "at4qbtos_best": FEM_BEST,
}


class JEPAVideoAdapter(nn.Module):
    """Wraps a frozen ImageJEPA EMA encoder to match the external adapter interface."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.embed_dim = int(encoder.embed_dim)
        self.grid_size = int(encoder.grid_size)
        self.temporal_size = int(encoder.temporal_size)
        self.tubelet_size = int(encoder.tubelet_size)
        self.register_buffer(
            "context_indices",
            torch.arange((self.temporal_size - 1) * self.grid_size**2, dtype=torch.long),
            persistent=False,
        )

    def forward_full(self, videos: torch.Tensor) -> torch.Tensor:
        return self.encoder.forward_features(videos).float()

    def tubelet_pair(self, videos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spatial = self.grid_size**2
        ctx = self.context_indices.to(videos.device)
        past = self.encoder.forward_features(videos, ctx)[:, -spatial:].float().mean(dim=1)
        future = self.encoder.forward_features(videos)[:, -spatial:].float().mean(dim=1)
        return past, future


def count_params_m(adapter: nn.Module) -> float:
    return sum(p.numel() for p in adapter.parameters()) / 1e6


def ridge_fit_predict(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    lam: float = RIDGE,
) -> torch.Tensor:
    """Scale-invariant closed-form ridge regression in float64."""
    tx, ty, vx = train_x.double(), train_y.double(), val_x.double()
    x_mean = tx.mean(dim=0)
    y_mean = ty.mean(dim=0)
    centered = tx - x_mean
    scale = centered.square().mean().sqrt().clamp_min(1e-8)
    centered = centered / scale
    cov = centered.T @ centered / len(centered)
    cov.diagonal().add_(lam)
    weights = torch.linalg.solve(cov, centered.T @ (ty - y_mean) / len(centered))
    return (((vx - x_mean) / scale) @ weights + y_mean).float()


def r2_score(pred: torch.Tensor, target: torch.Tensor) -> float | None:
    sse = (pred.double() - target.double()).square().sum(dim=0)
    centered = target.double() - target.double().mean(dim=0)
    sst = centered.square().sum(dim=0)
    valid = sst > 1e-12
    if not valid.any():
        return None
    return float((1.0 - sse[valid] / sst[valid]).mean())


def angular_error_deg(pred_f: torch.Tensor, true_f: torch.Tensor, min_norm: float = 0.5) -> float | None:
    mask = true_f.norm(dim=-1) >= min_norm
    if not mask.any():
        return None
    cos = functional.cosine_similarity(pred_f[mask].float(), true_f[mask].float(), dim=-1).clamp(-1.0, 1.0)
    return float(torch.rad2deg(torch.acos(cos)).mean())


def transform_fem_targets(fem_slice: torch.Tensor) -> dict[str, torch.Tensor]:
    """fem_slice: [N, 2, 11] or [M, 11]."""
    flat = fem_slice.reshape(-1, 11).float()
    return {
        "force_xyz": flat[:, 0:3],
        "force_norm": flat[:, 3:4],
        "torque_xyz": flat[:, 4:7],
        "energy_log10": torch.log10(flat[:, 7:8].clamp_min(1e-8)),
        "disp_mm": flat[:, 8:9] * 1000.0,
        "von_mises_log10": torch.log10(flat[:, 9:10].clamp_min(1.0)),
        "min_jacobian": flat[:, 10:11],
    }


def train_linear_classifier(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    num_classes: int,
    device: torch.device,
    seed: int,
    epochs: int = 30,
) -> float:
    torch.manual_seed(seed)
    x_tr, x_va = train_x.float(), val_x.float()
    y_tr, y_va = train_y.long(), val_y.long()
    counts = torch.bincount(y_tr, minlength=num_classes).float()
    if (counts == 0).any():
        return float("nan")
    class_weights = (counts.sum() / (num_classes * counts)).to(device)
    model = nn.Sequential(nn.LayerNorm(x_tr.shape[1]), nn.Linear(x_tr.shape[1], num_classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-3)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(x_tr), generator=rng).split(128):
            logits = model(x_tr[idx].to(device))
            loss = functional.cross_entropy(logits, y_tr[idx].to(device), weight=class_weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        preds = torch.cat([model(part.to(device)).argmax(dim=-1).cpu() for part in x_va.split(256)])
    recalls = []
    for cls in range(num_classes):
        mask = y_va == cls
        if mask.any():
            recalls.append(float((preds[mask] == cls).float().mean()))
    return float(sum(recalls) / len(recalls)) if recalls else float("nan")


def train_regression_probe(
    factory,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    device: torch.device,
    seed: int,
    epochs: int = 20,
) -> torch.Tensor:
    torch.manual_seed(seed)
    probe = factory().to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3)
    mean = train_y.mean(dim=0)
    std = train_y.std(dim=0, unbiased=False).clamp_min(1e-6)
    targets = (train_y - mean) / std
    rng = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(train_x), generator=rng).split(128):
            pred = probe(train_x[idx].float().to(device))
            loss = functional.mse_loss(pred, targets[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = torch.cat([probe(part.float().to(device)).cpu() for part in val_x.split(128)])
    return pred * std + mean


def measure_throughput(adapter: nn.Module, device: torch.device, batch_clips: int = 8) -> float:
    x = torch.randn(batch_clips * 2, 3, 16, 224, 224, device=device)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for _ in range(2):
            _ = adapter.forward_full(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.monotonic()
        iters = 6
        for _ in range(iters):
            _ = adapter.forward_full(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.monotonic() - t0) / iters
    return float(batch_clips / max(dt, 1e-9))


def extract_model_features(data_loader, adapter: nn.Module, device: torch.device, *, collect_labels: bool):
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
    with torch.no_grad():
        for batch in data_loader:
            video = torch.stack((batch.pop("left"), batch.pop("right")), dim=1).to(device, non_blocking=True)
            if not batch.pop("has_fem").all():
                raise ValueError("Benchmark requires FEM labels")
            if collect_labels:
                for k, v in batch.items():
                    labels.setdefault(k, []).append(v)
            images = video.flatten(0, 1)
            reversed_images = images.flip(dims=(2,))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                full = adapter.forward_full(images).float()
                rev_full = adapter.forward_full(reversed_images).float()
                tokens = full.unflatten(1, (adapter.temporal_size, spatial))
                store["pooled"].append(full.mean(dim=1).unflatten(0, (-1, 2)).cpu())
                store["reversed_pooled"].append(rev_full.mean(dim=1).unflatten(0, (-1, 2)).cpu())
                store["last_mean"].append(tokens[:, -1].mean(dim=1).unflatten(0, (-1, 2)).cpu())
                last_grid = tokens[:, -1].transpose(1, 2).unflatten(-1, (adapter.grid_size, adapter.grid_size))
                last_grid = functional.adaptive_avg_pool2d(last_grid, (7, 7)).flatten(2).transpose(1, 2)
                local = torch.cat((last_grid, coordinates.expand(len(last_grid), -1, -1)), dim=-1)
                store["local"].append(local.to(torch.float16).cpu())
                if adapter.__class__.__name__ == "DINOv3VideoAdapter":
                    past = tokens[:, -2].mean(dim=1)
                    future = tokens[:, -1].mean(dim=1)
                else:
                    past, future = adapter.tubelet_pair(images)
                store["past"].append(past.unflatten(0, (-1, 2)).cpu())
                store["future"].append(future.unflatten(0, (-1, 2)).cpu())
                unit = functional.normalize(tokens, dim=-1)
                cosine = unit.sum(dim=-2).square().sum(dim=-1) - unit.square().sum(dim=(-2, -1))
                store["cosine"].append((cosine / (spatial * (spatial - 1))).cpu())
    feats = {k: torch.cat(v) for k, v in store.items()}
    lbls = {k: torch.cat(v) for k, v in labels.items()} if collect_labels else None
    return feats, lbls


def clip_sources(data_loader) -> list[str]:
    fem = data_loader.dataset.fem
    return [fem._locate(idx)[0].left.source for idx in data_loader.dataset.indices]  # noqa: SLF001


def evaluate_model(
    name: str,
    adapter: nn.Module,
    tr_f: dict[str, torch.Tensor],
    va_f: dict[str, torch.Tensor],
    tr_l: dict[str, torch.Tensor],
    va_l: dict[str, torch.Tensor],
    tr_sources: list[str],
    va_sources: list[str],
    device: torch.device,
    seed: int,
) -> dict:
    # Flatten finger dimension where probes are per-finger
    tr_last_m = tr_f["last_mean"].flatten(0, 1)
    va_last_m = va_f["last_mean"].flatten(0, 1)
    tr_local = tr_f["local"].flatten(0, 1) if tr_f["local"].ndim == 4 else tr_f["local"]
    va_local = va_f["local"].flatten(0, 1) if va_f["local"].ndim == 4 else va_f["local"]
    tr_past = tr_f["past"].flatten(0, 1)
    va_past = va_f["past"].flatten(0, 1)
    tr_fut = tr_f["future"].flatten(0, 1)
    va_fut = va_f["future"].flatten(0, 1)

    tr_t = transform_fem_targets(tr_l["fem_label"][:, -1])
    va_t = transform_fem_targets(va_l["fem_label"][:, -1])
    tr_prev = transform_fem_targets(tr_l["fem_label"][:, -2])
    va_prev = transform_fem_targets(va_l["fem_label"][:, -2])

    # 1. Continuum mechanics (closed-form Ridge on last_mean + 20-epoch AttentiveProbe on local)
    mechanics_ridge = {}
    mechanics_attn = {}
    for key in ("force_xyz", "torque_xyz", "force_norm", "energy_log10", "disp_mm", "von_mises_log10", "min_jacobian"):
        p_ridge = ridge_fit_predict(tr_last_m, tr_t[key], va_last_m)
        mechanics_ridge[key] = {
            "mae": float((p_ridge - va_t[key]).abs().mean()),
            "r2": r2_score(p_ridge, va_t[key]),
        }
        p_attn = train_regression_probe(
            partial(AttentiveProbe, tr_local.shape[-1], tr_t[key].shape[1]),
            tr_local,
            tr_t[key],
            va_local,
            device,
            seed,
        )
        mechanics_attn[key] = {
            "mae": float((p_attn - va_t[key]).abs().mean()),
            "r2": r2_score(p_attn, va_t[key]),
        }
        if key == "force_xyz":
            mechanics_ridge["force_dir_err_deg"] = angular_error_deg(p_ridge, va_t[key])
            mechanics_attn["force_dir_err_deg"] = angular_error_deg(p_attn, va_t[key])

    # 2. Dual-finger grasp wrench (closed-form Ridge on [left, right] last_mean)
    tr_dual = tr_f["last_mean"].flatten(1)
    va_dual = va_f["last_mean"].flatten(1)
    tr_lf, tr_rf = tr_l["fem_label"][:, -1, 0], tr_l["fem_label"][:, -1, 1]
    va_lf, va_rf = va_l["fem_label"][:, -1, 0], va_l["fem_label"][:, -1, 1]
    dual_wrench = {}
    for mae_key, r2_key, ty, vy in [
        ("net_force_mae_N", "net_force_r2", tr_lf[:, 0:3] + tr_rf[:, 0:3], va_lf[:, 0:3] + va_rf[:, 0:3]),
        ("squeeze_force_mae_N", "squeeze_force_r2", tr_lf[:, 0:3] - tr_rf[:, 0:3], va_lf[:, 0:3] - va_rf[:, 0:3]),
        ("net_torque_mae_Nm", "net_torque_r2", tr_lf[:, 4:7] + tr_rf[:, 4:7], va_lf[:, 4:7] + va_rf[:, 4:7]),
    ]:
        pred = ridge_fit_predict(tr_dual, ty, va_dual)
        dual_wrench[mae_key] = float((pred - vy).abs().mean())
        dual_wrench[r2_key] = r2_score(pred, vy)

    # 3. Causal temporal dynamics (strictly causal `past` -> tubelet 7 deltas)
    temporal = {}
    for key in ("force_xyz", "torque_xyz", "energy_log10", "disp_mm"):
        d_tr = tr_t[key] - tr_prev[key]
        d_va = va_t[key] - va_prev[key]
        p_ridge = ridge_fit_predict(tr_past, d_tr, va_past)
        zero_mae = float(d_va.abs().mean())
        mae = float((p_ridge - d_va).abs().mean())
        temporal[f"delta_{key}"] = {
            "ridge_mae": mae,
            "zero_change_mae": zero_mae,
            "skill_vs_zero_pct": 100.0 * (1.0 - mae / zero_mae) if zero_mae > 0 else None,
        }
    lat_pred = ridge_fit_predict(tr_past, tr_fut, va_past)
    lat_mse = float((lat_pred - va_fut).square().mean())
    lat_mean = float((va_fut - tr_fut.mean(dim=0)).square().mean())
    lat_persist = float((va_past - va_fut).square().mean())
    temporal["latent_over_mean"] = lat_mse / lat_mean if lat_mean > 0 else None
    temporal["latent_over_persist"] = lat_mse / lat_persist if lat_persist > 0 else None

    # 3-class loading phase: unloading (< -0.1), steady (|dFz| <= 0.1), loading (> +0.1)
    def phase_labels(dfz: torch.Tensor) -> torch.Tensor:
        y = torch.ones(len(dfz), dtype=torch.long)
        y[dfz < -0.1] = 0
        y[dfz > 0.1] = 2
        return y

    tr_dfz = tr_t["force_xyz"][:, 2] - tr_prev["force_xyz"][:, 2]
    va_dfz = va_t["force_xyz"][:, 2] - va_prev["force_xyz"][:, 2]
    temporal["loading_phase_causal_bal_acc"] = train_linear_classifier(
        tr_past, phase_labels(tr_dfz), va_past, phase_labels(va_dfz), 3, device, seed
    )
    temporal["loading_phase_delta_repr_bal_acc"] = train_linear_classifier(
        tr_fut - tr_past, phase_labels(tr_dfz), va_fut - va_past, phase_labels(va_dfz), 3, device, seed
    )

    # Time arrow: forward vs reversed pooled clip embedding
    tr_fwd = tr_f["pooled"].flatten(1)
    tr_rev = tr_f["reversed_pooled"].flatten(1)
    va_fwd = va_f["pooled"].flatten(1)
    va_rev = va_f["reversed_pooled"].flatten(1)
    rel_diff = float(((va_fwd - va_rev).norm(dim=-1) / va_fwd.norm(dim=-1).clamp_min(1e-8)).mean())
    ta_tr_x = torch.cat([tr_fwd, tr_rev], dim=0)
    ta_tr_y = torch.cat([torch.ones(len(tr_fwd)), torch.zeros(len(tr_rev))]).long()
    ta_va_x = torch.cat([va_fwd, va_rev], dim=0)
    ta_va_y = torch.cat([torch.ones(len(va_fwd)), torch.zeros(len(va_rev))]).long()
    temporal["time_arrow_bal_acc"] = train_linear_classifier(ta_tr_x, ta_tr_y, ta_va_x, ta_va_y, 2, device, seed)
    temporal["time_arrow_rel_diff"] = rel_diff

    # 4. Scale-normalized next-action readout (Ridge + LayerNorm MLP)
    next_action = {"ridge_norm_mse": None, "ln_mlp_norm_mse": None}
    if "action" in tr_l and "action" in va_l:
        tr_m, va_m = tr_l["action_valid"], va_l["action_valid"]
        s_mean = tr_l["state"][tr_m].mean(dim=0)
        s_std = tr_l["state"][tr_m].std(dim=0, unbiased=False).clamp_min(1e-6)
        ax_tr = torch.cat([tr_f["pooled"].flatten(1)[tr_m], (tr_l["state"][tr_m] - s_mean) / s_std], dim=1)
        ax_va = torch.cat([va_f["pooled"].flatten(1)[va_m], (va_l["state"][va_m] - s_mean) / s_std], dim=1)
        ay_tr, ay_va = tr_l["action"][tr_m], va_l["action"][va_m]
        a_std = ay_tr.std(dim=0, unbiased=False)
        varying = a_std > 1e-6
        # Ridge
        a_pred_r = ridge_fit_predict(ax_tr, ay_tr, ax_va)
        err_r = (a_pred_r - ay_va).square()
        next_action["ridge_norm_mse"] = float((err_r[:, varying] / a_std[varying].square()).mean())
        # LayerNorm MLP (fair across arbitrary raw feature scales like V-JEPA2 norm=75)
        feat_dim = tr_f["pooled"].flatten(1).shape[1]
        tr_p_ln = functional.layer_norm(tr_f["pooled"].flatten(1)[tr_m].float(), (feat_dim,))
        va_p_ln = functional.layer_norm(va_f["pooled"].flatten(1)[va_m].float(), (feat_dim,))
        ax_tr_ln = torch.cat([tr_p_ln, (tr_l["state"][tr_m] - s_mean) / s_std], dim=1)
        ax_va_ln = torch.cat([va_p_ln, (va_l["state"][va_m] - s_mean) / s_std], dim=1)

        def mlp_factory():
            return nn.Sequential(nn.Linear(ax_tr_ln.shape[1], 128), nn.GELU(), nn.Linear(128, ay_tr.shape[1]))

        a_pred_m = train_regression_probe(mlp_factory, ax_tr_ln, ay_tr, ax_va_ln, device, seed)
        err_m = (a_pred_m - ay_va).square()
        next_action["ln_mlp_norm_mse"] = float((err_m[:, varying] / a_std[varying].square()).mean())

    # 5. Leave-tasks-out probe generalization (zero task & episode overlap between probe train/val)
    all_sources = tr_sources + va_sources
    unique_tasks = sorted(set(all_sources))
    held_tasks = set(unique_tasks[::4])
    all_last_m = torch.cat([tr_f["last_mean"], va_f["last_mean"]], dim=0)
    all_fem = torch.cat([tr_l["fem_label"][:, -1], va_l["fem_label"][:, -1]], dim=0)
    is_held = torch.tensor([src in held_tasks for src in all_sources], dtype=torch.bool)
    ct_tr_x = all_last_m[~is_held].flatten(0, 1)
    ct_va_x = all_last_m[is_held].flatten(0, 1)
    ct_tr_t = transform_fem_targets(all_fem[~is_held])
    ct_va_t = transform_fem_targets(all_fem[is_held])
    cross_task = {"train_tasks": len(unique_tasks) - len(held_tasks), "held_tasks": len(held_tasks)}
    for key in ("force_xyz", "torque_xyz", "energy_log10", "disp_mm", "min_jacobian"):
        p = ridge_fit_predict(ct_tr_x, ct_tr_t[key], ct_va_x)
        cross_task[key] = {
            "mae": float((p - ct_va_t[key]).abs().mean()),
            "r2": r2_score(p, ct_va_t[key]),
        }

    # 6. Geometry & efficiency
    geometry = {
        "embed_dim": int(adapter.embed_dim),
        "params_M": round(count_params_m(adapter), 2),
        "rankme": rankme(va_f["pooled"].flatten(1)),
        "spatial_cosine": float(va_f["cosine"].mean()),
        "feature_norm_mean": float(va_f["pooled"].norm(dim=-1).mean()),
        "throughput_clips_per_s": round(measure_throughput(adapter, device), 2),
    }
    return {
        "geometry": geometry,
        "mechanics_ridge": mechanics_ridge,
        "mechanics_attentive": mechanics_attn,
        "dual_wrench_ridge": dual_wrench,
        "temporal": temporal,
        "next_action": next_action,
        "cross_task_ridge": cross_task,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fem-config", type=Path, default=FEM_RUN / "config.yaml")
    parser.add_argument("--pure-config", type=Path, help="Defaults to pure_video checkpoint config")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-jepa", action="store_true", help="Evaluate default 5 SoftSim JEPA checkpoints")
    parser.add_argument(
        "--external",
        nargs="*",
        choices=("dinov3_vitb16", "dinov3_vitl16", "vjepa2_vitl"),
        default=[],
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
    parser.add_argument("--train-clips", type=int, default=1024)
    parser.add_argument("--val-clips", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    started = time.monotonic()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    fem_config = yaml.safe_load(args.fem_config.read_text())
    if args.pure_config is not None:
        pure_config = yaml.safe_load(args.pure_config.read_text())
    else:
        pure_config = checkpoint_payload(DEFAULT_JEPA_MODELS["pure_video"])["config"]

    train_loader = benchmark_loader(fem_config, pure_config, "train", args.train_clips, args)
    val_loader = benchmark_loader(fem_config, pure_config, "val", args.val_clips, args)
    if train_loader.dataset.packed.keys() & val_loader.dataset.packed.keys():
        raise ValueError("Train and validation episodes overlap")
    if len(train_loader.dataset.fem) != 286028 or len(val_loader.dataset.fem) != 16052:
        raise ValueError(
            f"Dataset size mismatch: train={len(train_loader.dataset.fem)} val={len(val_loader.dataset.fem)}"
        )
    tr_sources = clip_sources(train_loader)
    va_sources = clip_sources(val_loader)

    specs: list[tuple[str, str]] = []
    if args.include_jepa:
        specs.extend((name, "jepa") for name in DEFAULT_JEPA_MODELS)
    specs.extend((name, "external") for name in args.external)
    if not specs:
        parser.error("Specify --include-jepa and/or --external ...")

    results = {}
    tr_labels = None
    va_labels = None
    for idx, (name, kind) in enumerate(specs):
        print(f"[{idx + 1}/{len(specs)}] Evaluating {name} ({kind})", flush=True)
        if kind == "jepa":
            payload = checkpoint_payload(DEFAULT_JEPA_MODELS[name])
            adapter = JEPAVideoAdapter(load_backbone(payload, device))
            del payload
        else:
            adapter = build_adapters([name], args, device)[name]
        tr_f, lbls = extract_model_features(train_loader, adapter, device, collect_labels=tr_labels is None)
        if tr_labels is None:
            tr_labels = lbls
        va_f, lbls = extract_model_features(val_loader, adapter, device, collect_labels=va_labels is None)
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
            "note": (
                "Same 42-source episode split across all models. "
                "Cross-task split holds out sorted_tasks[::4] from the probe pool (pretraining saw all 42 tasks). "
                "Pooled 2D DINOv3 is architecturally invariant to frame reversal (expected time_arrow ~0.50)."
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
