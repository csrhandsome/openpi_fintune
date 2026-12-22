"""Train single-frame or spatiotemporal JEPA on verified LeRobot tactile videos."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data import RandomSampler
import tqdm
import yaml

from force_encoder.data import BalancedSourceSampler
from force_encoder.data import LeRobotTactileDataset
from force_encoder.data import PairedTactileFemDataset
from force_encoder.model import DualCameraForceJEPA
from force_encoder.model import ImageJEPA
from force_encoder.model import load_encoder
from openpi.training.tracking import init_tracking

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config/train/encoder/force_encoder_jepa.yaml"


def read_config(path: str | Path) -> dict:
    config = yaml.safe_load(Path(path).read_text())
    fem = config.pop("fem", {})
    fem_enabled = fem.get("enabled", False)
    if type(fem_enabled) is not bool:
        raise ValueError("fem.enabled must be a boolean")
    if fem_enabled:
        config["exp_name"] = fem["exp_name"]
        config["output_dir"] = fem["output_dir"]
        config["model"].update(model_type="dual_fem_jepa", fem_weight=fem["weight"])
        config["data"]["fem_stats_path"] = fem["stats_path"]
        fem_root = Path(fem["dataset_root"]).expanduser()
        for source in config["data"]["sources"]:
            source.update(root=str(fem_root / source["name"]), has_fem=True, skip_incomplete=False)
    for source in config["data"]["sources"]:
        root = Path(source["root"]).expanduser()
        source["root"] = str(root if root.is_absolute() else PROJECT_ROOT / root)
    if config["data"].get("fem_stats_path"):
        stats_path = Path(config["data"]["fem_stats_path"]).expanduser()
        config["data"]["fem_stats_path"] = str(stats_path if stats_path.is_absolute() else PROJECT_ROOT / stats_path)
    output = Path(config["output_dir"]).expanduser()
    config["output_dir"] = str(output if output.is_absolute() else PROJECT_ROOT / output)
    return config


def make_dataset(config: dict, split: str) -> LeRobotTactileDataset:
    model = config["model"]
    video_mode = model.get("input_mode", "single_frame") == "spatiotemporal"
    frames = model.get("num_frames", 1) if video_mode else 1
    data_cfg = {k: v for k, v in config["data"].items() if k != "fem_stats_path"}
    if model.get("model_type", "image_jepa") == "dual_fem_jepa":
        return PairedTactileFemDataset(
            **data_cfg,
            image_size=model["image_size"],
            split=split,
            seed=config["seed"],
            num_frames=frames,
            fem_dim=model.get("fem_dim", 11),
            tubelet_size=model.get("tubelet_size", 1) if video_mode else 1,
        )
    return LeRobotTactileDataset(
        **data_cfg, image_size=model["image_size"], split=split, seed=config["seed"], num_frames=frames
    )


def make_model(config: dict) -> ImageJEPA | DualCameraForceJEPA:
    model_cfg = dict(config["model"])
    model_type = model_cfg.pop("model_type", "image_jepa")
    if model_type == "dual_fem_jepa":
        model = DualCameraForceJEPA(**model_cfg)
        stats_path = config["data"].get("fem_stats_path")
        if stats_path:
            stats = json.loads(Path(stats_path).read_text())
            model.set_fem_stats(stats["mean"], stats["std"])
        return model
    if model_type != "image_jepa":
        raise ValueError(f"Unsupported model_type: {model_type!r}")
    return ImageJEPA(**model_cfg)


def _forward_batch(
    model: ImageJEPA | DualCameraForceJEPA,
    batch: torch.Tensor | dict[str, torch.Tensor],
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[dict[str, torch.Tensor], int]:
    if isinstance(batch, dict):
        left = batch["left"].to(device, non_blocking=True)
        right = batch["right"].to(device, non_blocking=True)
        fem_label = batch["fem_label"].to(device, non_blocking=True)
        has_fem = batch["has_fem"].to(device, non_blocking=True)
        metrics = model(left, right, fem_label=fem_label, has_fem=has_fem, generator=generator)
        return metrics, len(left)
    images = batch.to(device, non_blocking=True)
    return model(images, generator=generator), len(images)


def seed_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)


def amp_context(device: torch.device, precision: str):
    if precision == "fp32":
        return nullcontext()
    if precision != "bf16":
        raise ValueError("precision must be bf16 or fp32")
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support bf16; set precision=fp32")
    return torch.autocast(device.type, dtype=torch.bfloat16)


def check_tracking(config: dict) -> None:
    backend = config.get("tracking_backend", "none")
    if backend not in ("none", "wandb", "swanlab"):
        raise ValueError("tracking_backend must be none, wandb or swanlab")
    if backend == "none":
        return
    for key in ("name", "exp_name"):
        value = config.get(key)
        if not isinstance(value, str) or not value or value in {".", ".."} or Path(value).name != value:
            raise ValueError(f"{key} must be a nonempty directory name")
    project_name = config.get("project_name")
    if not isinstance(project_name, str) or not project_name or "/" in project_name or "\\" in project_name:
        raise ValueError("project_name must be a nonempty name")


def init_swanlab_metrics(config: dict, directory: Path, *, resuming: bool):
    import swanlab

    id_path = directory / "swanlab_id.txt"
    resume_options = {"id": id_path.read_text().strip(), "resume": "must"} if resuming else {}
    settings = swanlab.Settings(
        interactive=False,
        probe=swanlab.Settings.Probe(
            hardware=False,
            runtime=False,
            requirements=False,
            conda=False,
            git=False,
            swanlab=False,
            monitor=False,
        ),
        terminal=swanlab.Settings.Terminal(proxy_type="none"),
    )
    run = swanlab.init(
        project=config["project_name"],
        name=config["exp_name"],
        log_dir=str(directory / "swanlab"),
        public=False,
        mode="online",
        on_online_error="raise",
        settings=settings,
        **resume_options,
    )
    id_path.write_text(run.id + "\n")
    return swanlab


def log_record(record: dict, log, pbar, tracker) -> None:
    line = json.dumps(record)
    pbar.write(line)
    log.write(line + "\n")
    log.flush()
    if tracker is not None:
        tracker.log(record, step=record["step"])


def memory_stats(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {}
    gib = 1024**3
    return {
        "cuda_allocated_gib": torch.cuda.memory_allocated(device) / gib,
        "cuda_reserved_gib": torch.cuda.memory_reserved(device) / gib,
        "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / gib,
        "cuda_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / gib,
    }


def schedule(step: int, cfg: dict) -> tuple[float, float, float]:
    progress = min(step / max(1, cfg["max_steps"] - 1), 1.0)
    weight_decay = cfg["weight_decay"] + progress * (cfg["final_weight_decay"] - cfg["weight_decay"])
    momentum = cfg["ema_start"] + progress * (cfg["ema_end"] - cfg["ema_start"])
    if step < cfg["warmup_steps"]:
        lr = cfg["learning_rate"] * (step + 1) / max(1, cfg["warmup_steps"])
    else:
        decay = (step - cfg["warmup_steps"]) / max(1, cfg["max_steps"] - cfg["warmup_steps"] - 1)
        lr = cfg["min_learning_rate"] + 0.5 * (cfg["learning_rate"] - cfg["min_learning_rate"]) * (
            1 + math.cos(math.pi * min(decay, 1.0))
        )
    return lr, weight_decay, momentum


def save_checkpoint(path: Path, model: ImageJEPA, optimizer, step: int, config: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": model.model_config,
            "optimizer": optimizer.state_dict(),
            "step": step,
            "config": config,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "python_rng": random.getstate(),
        },
        temporary,
    )
    temporary.replace(path)


def link_checkpoint(source: Path, destination: Path) -> None:
    temporary = destination.with_suffix(".link")
    temporary.unlink(missing_ok=True)
    temporary.hardlink_to(source)
    temporary.replace(destination)


@torch.no_grad()
def validate(model: ImageJEPA | DualCameraForceJEPA, loader: DataLoader, device: torch.device, cfg: dict) -> dict:
    model.eval()
    generator = torch.Generator().manual_seed(12345)
    totals = {}
    samples = 0
    # Fixed validation masks without perturbing training's mask RNG.
    for index, batch in enumerate(loader):
        if index >= cfg["val_batches"]:
            break
        with amp_context(device, cfg["precision"]):
            metrics, batch_size = _forward_batch(model, batch, device, generator=generator)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value) * batch_size
        samples += batch_size
    model.train()
    if samples == 0:
        raise ValueError("Validation produced no images")
    return {f"val/{key}": value / samples for key, value in totals.items()}


def fem_training_loss(model, metrics, step, warmup, ratio):
    weight = model.fem_weight * (min((step + 1) / warmup, 1.0) if warmup else 1.0)
    fem = metrics["fem_loss"]
    if not fem.requires_grad:
        return
    prediction = model.jepa_weight * metrics["prediction_loss"]
    effective = fem.new_tensor(weight)
    if ratio is not None:
        reference = tuple(model.context_encoder.blocks.norm.parameters())
        primary = torch.autograd.grad(prediction, reference, retain_graph=True)
        auxiliary = torch.autograd.grad(fem, reference, retain_graph=True)
        primary_norm, auxiliary_norm = (
            torch.linalg.vector_norm(torch.cat([g.float().flatten() for g in grads])) for grads in (primary, auxiliary)
        )
        effective = torch.minimum(effective, ratio * primary_norm / auxiliary_norm.clamp_min(1e-12))
        metrics["fem_encoder_grad_ratio"] = effective * auxiliary_norm / primary_norm.clamp_min(1e-12)
    metrics["fem_effective_weight"] = effective
    metrics["loss"] = metrics["loss"] + (effective - model.fem_weight) * fem


def run(config: dict, *, resume: str | None = None, inspect: bool = False) -> None:
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    train_data = make_dataset(config, "train")
    val_data = make_dataset(config, "val")
    print(json.dumps({"train": train_data.summary, "val": val_data.summary}, indent=2), flush=True)
    if inspect:
        # Decode one sample per source; only shape/range statistics leave this process.
        for name, start, _end in train_data.source_ranges:
            sample = train_data[start]
            if isinstance(sample, dict):
                info = {
                    "source": name,
                    "left_shape": list(sample["left"].shape),
                    "right_shape": list(sample["right"].shape),
                    "fem_shape": list(sample["fem_label"].shape),
                    "has_fem": bool(sample["has_fem"]),
                    "finite": bool(
                        sample["left"].isfinite().all()
                        and sample["right"].isfinite().all()
                        and sample["fem_label"].isfinite().all()
                    ),
                }
            else:
                info = {"source": name, "shape": list(sample.shape), "finite": bool(sample.isfinite().all())}
            print(json.dumps(info), flush=True)
        return
    cfg = config["training"]
    initialization = cfg.get("initialize_encoder_from")
    fem_warmup = cfg.get("fem_warmup_steps", 0)
    fem_ratio = cfg.get("fem_encoder_grad_ratio")
    if type(fem_warmup) is not int or fem_warmup < 0:
        raise ValueError("fem_warmup_steps must be a nonnegative integer")
    if fem_ratio is not None and (not math.isfinite(fem_ratio) or fem_ratio <= 0):
        raise ValueError("fem_encoder_grad_ratio must be positive")
    if (fem_warmup or fem_ratio is not None) and config["model"].get("model_type") != "dual_fem_jepa":
        raise ValueError("FEM gradient settings require dual_fem_jepa")
    max_steps = cfg["max_steps"]
    num_epochs = cfg.get("num_epochs")
    configured_epoch_steps = cfg["steps_per_epoch"]
    if type(max_steps) is not int or max_steps == 0:
        raise ValueError("max_steps must be a nonzero integer")
    if max_steps < 0 and (type(num_epochs) is not int or num_epochs <= 0):
        raise ValueError("num_epochs must be a positive integer when max_steps is negative")
    if cfg["batch_size"] <= 0:
        raise ValueError("batch_size must be positive")
    if configured_epoch_steps is not None and (type(configured_epoch_steps) is not int or configured_epoch_steps <= 0):
        raise ValueError("steps_per_epoch must be a positive integer or null")
    full_pass = configured_epoch_steps is None
    steps_per_epoch = math.ceil(len(train_data) / cfg["batch_size"]) if full_pass else configured_epoch_steps
    total_steps = num_epochs * steps_per_epoch if max_steps < 0 else max_steps
    schedule_cfg = {**cfg, "max_steps": total_steps}
    save_every_epochs = cfg.get("save_every_epochs", 5)
    if type(save_every_epochs) is not int or save_every_epochs <= 0:
        raise ValueError("save_every_epochs must be a positive integer")
    save_interval = save_every_epochs * steps_per_epoch
    if min(cfg[key] for key in ("validate_every", "val_batches", "log_every")) <= 0:
        raise ValueError("Validation, checkpoint and log intervals must be positive")
    check_tracking(config)
    device = torch.device(cfg["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu for a small test")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "latest.pt").exists() and resume is None:
        raise FileExistsError(f"{output}/latest.pt exists; use --resume or a new --output-dir")
    model_cfg = config["model"]
    dual_camera = model_cfg.get("model_type") == "dual_fem_jepa"
    video_mode = model_cfg.get("input_mode", "single_frame") == "spatiotemporal"
    frames = model_cfg.get("num_frames", 1) if video_mode else 1
    tubelet = model_cfg.get("tubelet_size", 1) if video_mode else 1
    config["representation"] = {
        "input_mode": model_cfg.get("input_mode", "single_frame"),
        "num_frames": frames,
        "tubelet_size": tubelet,
        "temporal_tokens": frames // tubelet,
        "tokens_per_sample": (model_cfg["image_size"] // model_cfg["patch_size"]) ** 2 * (frames // tubelet),
        "clip_frame_step": config["data"].get("clip_frame_step", 1),
        "mask_type": "spatial_tube" if video_mode else "spatial_rectangle",
        "target_mode": model_cfg.get("target_mode", "ema"),
        "objective": (
            "masked_feature_mse_plus_sigreg"
            if model_cfg.get("target_mode", "ema") == "sigreg"
            else "masked_normalized_teacher_feature_mse"
        )
        + ("_plus_supervised_fem" if dual_camera else ""),
        "sigreg_population": "independent_clips_per_temporal_position",
        "samples_per_step": cfg["batch_size"],
        "frames_per_step": cfg["batch_size"] * frames * (2 if dual_camera else 1),
    }
    if dual_camera:
        config["representation"]["fem_label_alignment"] = "last_frame_of_each_tubelet"
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (output / "data_summary.json").write_text(
        json.dumps({"train": train_data.summary, "val": val_data.summary}, indent=2)
    )
    shuffle_generator = torch.Generator()
    if full_pass:
        sampler = RandomSampler(train_data, generator=shuffle_generator)
    else:
        sampler = BalancedSourceSampler(
            train_data, num_samples=steps_per_epoch * cfg["batch_size"], seed=config["seed"]
        )
    loader_kwargs = {
        "batch_size": cfg["batch_size"],
        "num_workers": cfg["num_workers"],
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
        "generator": torch.Generator().manual_seed(config["seed"]),
    }
    if cfg["num_workers"]:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2, multiprocessing_context="spawn")
    train_loader = DataLoader(train_data, sampler=sampler, drop_last=not full_pass, **loader_kwargs)
    # Balance validation too, so a large dataset cannot dominate the reported metric.
    val_sampler = BalancedSourceSampler(val_data, num_samples=cfg["val_batches"] * cfg["batch_size"], seed=12345)
    val_loader = DataLoader(val_data, sampler=val_sampler, **loader_kwargs)
    model = make_model(config)
    if initialization and not resume:
        encoder = load_encoder(initialization)
        model.context_encoder.load_state_dict(encoder.state_dict(), strict=True)
        if model.target_encoder is not None:
            model.target_encoder.load_state_dict(encoder.state_dict(), strict=True)
    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    decay = [p for p in parameters if p.ndim > 1]
    no_decay = [p for p in parameters if p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}], lr=cfg["learning_rate"]
    )
    start_step = 0
    if resume:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=True)
        previous_model = {
            "input_mode": "single_frame",
            "num_frames": 1,
            "tubelet_size": 1,
            "target_mode": "ema",
            "sigreg_weight": 0.09,
            "sigreg_knots": 17,
            "sigreg_num_proj": 1024,
            **checkpoint["model_config"],
        }
        if previous_model != model.model_config:
            raise ValueError("Resume model configuration differs from checkpoint")
        if checkpoint["config"]["data"] != config["data"] or checkpoint["config"]["seed"] != config["seed"]:
            raise ValueError("Resume data paths, sampling and split seed must match checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"]
        if start_step > total_steps:
            raise ValueError("Training step limit is smaller than the resumed step")
        previous_training = checkpoint["config"]["training"]
        if (
            previous_training["steps_per_epoch"] != configured_epoch_steps
            or previous_training["batch_size"] != cfg["batch_size"]
        ):
            raise ValueError("Resume steps_per_epoch and batch_size must match the checkpoint")
        torch.set_rng_state(checkpoint["torch_rng"])
        random.setstate(checkpoint["python_rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    print(
        json.dumps(
            {
                "device": str(device),
                "parameters": sum(p.numel() for p in parameters),
                "encoder_parameters": sum(p.numel() for p in model.context_encoder.parameters()),
                "total_parameters": sum(p.numel() for p in model.parameters()),
                "start_step": start_step,
                "total_steps": total_steps,
                "steps_per_epoch": steps_per_epoch,
                "initialization": "resume" if resume else ("pretrained_encoder" if initialization else "random"),
                "initialize_encoder_from": initialization,
                "resume_checkpoint": resume,
                "input_mode": model.context_encoder.input_mode,
                "target_mode": model.target_mode,
                "num_frames": model.context_encoder.num_frames,
                "tubelet_size": model.context_encoder.tubelet_size,
                "tokens_per_sample": model.context_encoder.pos_embed.shape[1],
            }
        ),
        flush=True,
    )
    step = start_step
    model.train()
    started = time.monotonic()
    tracking_init = init_tracking
    if config.get("tracking_backend") == "swanlab" and config.get("swanlab_metrics_only", False):
        tracking_init = init_swanlab_metrics
    tracker = tracking_init(config, output, resuming=resume is not None)
    try:
        with (
            tqdm.tqdm(total=total_steps, initial=start_step, desc="Training") as pbar,
            (output / "metrics.jsonl").open("a") as log,
        ):
            while step < total_steps:
                epoch, skip_batches = divmod(step, steps_per_epoch)
                if full_pass:
                    shuffle_generator.manual_seed(config["seed"] + epoch)
                else:
                    sampler.set_epoch(epoch)
                    remaining = total_steps - epoch * steps_per_epoch
                    sampler.num_samples = min(steps_per_epoch, remaining) * cfg["batch_size"]
                for batch_index, batch in enumerate(train_loader):
                    if batch_index < skip_batches:
                        continue
                    lr, weight_decay, momentum = schedule(step, schedule_cfg)
                    for index, group in enumerate(optimizer.param_groups):
                        group["lr"] = lr
                        group["weight_decay"] = weight_decay if index == 0 else 0.0
                    optimizer.zero_grad(set_to_none=True)
                    with amp_context(device, cfg["precision"]):
                        metrics, batch_size = _forward_batch(model, batch, device)
                    if fem_warmup or fem_ratio is not None:
                        fem_training_loss(model, metrics, step, fem_warmup, fem_ratio)
                    if not torch.isfinite(metrics["loss"]):
                        raise FloatingPointError(f"Nonfinite JEPA loss at step {step}")
                    metrics["loss"].backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, cfg["grad_clip"], error_if_nonfinite=True)
                    optimizer.step()
                    model.update_teacher(momentum)
                    step += 1
                    loss = float(metrics["loss"])
                    final = step == total_steps
                    if step == 1 or step % cfg["log_every"] == 0 or final:
                        record = {
                            "step": step,
                            "epoch": epoch + 1,
                            **{key: float(value) for key, value in metrics.items()},
                            "lr": lr,
                            "weight_decay": weight_decay,
                            "momentum": momentum if model.target_mode == "ema" else 0.0,
                            "grad_norm": float(grad_norm),
                            "elapsed_seconds": time.monotonic() - started,
                            "frames_per_step": batch_size * frames * (2 if dual_camera else 1),
                            **memory_stats(device),
                        }
                        log_record(record, log, pbar, tracker)
                    save_due = step % save_interval == 0 or final
                    if step % cfg["validate_every"] == 0 or final:
                        record = {"step": step, **validate(model, val_loader, device, cfg), **memory_stats(device)}
                        log_record(record, log, pbar, tracker)
                    if save_due:
                        latest = output / "latest.pt"
                        save_checkpoint(latest, model, optimizer, step, config)
                        snapshot = f"epoch_{epoch + 1:04d}.pt" if step % steps_per_epoch == 0 else f"step_{step:09d}.pt"
                        link_checkpoint(latest, output / snapshot)
                    pbar.update(1)
                    pbar.set_postfix({"loss": f"{loss:.4f}", "lr": f"{lr:.2e}", "step": step})
                    if final:
                        break
        print(f"Training completed at step {step}; checkpoint: {output / 'latest.pt'}", flush=True)
    finally:
        if tracker is not None:
            tracker.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--resume")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--output-dir")
    parser.add_argument("--input-mode", choices=("single_frame", "spatiotemporal"))
    parser.add_argument("--target-mode", choices=("ema", "sigreg"))
    parser.add_argument("--exp-name", help="Independent experiment name for SwanLab/W&B")
    parser.add_argument("--num-frames", type=int)
    parser.add_argument("--tubelet-size", type=int)
    for key in ("max-steps", "num-epochs", "batch-size", "num-workers", "val-batches", "steps-per-epoch"):
        parser.add_argument(f"--{key}", type=int)
    parser.add_argument("--max-episodes-per-source", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--precision", choices=("bf16", "fp32"))
    parser.add_argument("--tracking-backend", choices=("none", "wandb", "swanlab"))
    args = parser.parse_args()
    config = read_config(args.config)
    for key in ("input_mode", "target_mode", "num_frames", "tubelet_size"):
        if getattr(args, key) is not None:
            config["model"][key] = getattr(args, key)
    if args.exp_name is not None:
        config["exp_name"] = args.exp_name
    for key in (
        "max_steps",
        "num_epochs",
        "batch_size",
        "num_workers",
        "val_batches",
        "steps_per_epoch",
        "device",
        "precision",
    ):
        if getattr(args, key) is not None:
            config["training"][key] = getattr(args, key)
    if args.output_dir:
        config["output_dir"] = str(Path(args.output_dir).resolve())
    if args.max_episodes_per_source is not None:
        config["data"]["max_episodes_per_source"] = args.max_episodes_per_source
    if args.tracking_backend is not None:
        config["tracking_backend"] = args.tracking_backend
    run(config, resume=args.resume, inspect=args.inspect)


if __name__ == "__main__":
    main()
