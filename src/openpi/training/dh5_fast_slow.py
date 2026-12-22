"""Single-episode DH5 behavior cloning. Run python -m openpi.training.dh5_fast_slow ROOT EMA OUT."""

import argparse
import json
from pathlib import Path
import time

import av
import numpy as np
import torch
from torch import nn

from force_encoder.data import preprocess_image
from force_encoder.model import load_encoder

SIDES = ("left", "right")
CLIP = 16
SLOW_NS = 100_000_000
LATENCY_NS = 20_000_000
HORIZON_NS = 33_333_333


def past(times, ticks):
    times = np.asarray(times, dtype=np.int64)
    if not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("Missing or unordered sensor timestamps")
    return np.searchsorted(times, ticks, side="right") - 1


def read_rgb(path, count, size):
    with av.open(str(path)) as video:
        frames = [f.reformat(width=size, height=size, format="rgb24").to_ndarray() for f in video.decode(video=0)]
    if len(frames) != count:
        raise ValueError(f"{path}: {len(frames)} frames, expected {count}")
    return np.stack(frames)


def small(rgb):
    return torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div_(255)


def action_chunk(state_ts, ticks, state, horizon):
    """Sample future measured poses at 30 Hz relative to the current pose."""
    if horizon < 1:
        raise ValueError("Expected a positive horizon")
    targets = ticks[:, None] + HORIZON_NS * np.arange(1, horizon + 1)
    future = past(state_ts, targets - 1) + 1
    valid = (future < len(state_ts)).all(axis=1)
    future = future.clip(max=len(state_ts) - 1)
    valid &= (state_ts[future] - targets <= 20_000_000).all(axis=1)
    y = state[future].copy()
    y[:, :, :6] -= state[:, None, :6]
    y[:, :, 3:6] = np.arctan2(np.sin(y[:, :, 3:6]), np.cos(y[:, :, 3:6]))
    return (y[:, 0] if horizon == 1 else y), valid


def timeline(root, horizon=1):
    sync = json.loads((root / "episode_000000.sync.json").read_text())
    stream = sync["tactile_stream"]
    rows = list(map(json.loads, (root / stream["timestamps_path"]).read_text().splitlines()))
    trace = list(map(json.loads, (root / sync["action_trace"]).read_text().splitlines()))
    ticks = np.array([r["host_sample_monotonic_ns"] for r in trace])
    state_ts = np.array([r["state_sample_monotonic_ns"] for r in trace])
    if np.any(np.diff(ticks) <= 0) or np.any(state_ts > ticks):
        raise ValueError("Invalid state time")
    state = np.array([[*r["ee_pose"], r["gripper_position"]] for r in trace], dtype=np.float32)
    # Use the first measured state at or after the future target, never a held command.
    y, valid = action_chunk(state_ts, ticks, state, horizon)
    fast_idx = []
    slow_idx = []
    slow_ticks = np.arange(ticks[0], ticks[-1], SLOW_NS)
    for side in SIDES:
        side_rows = [x for x in rows if x["side"] == side]
        if [r["frame_index"] for r in side_rows] != list(range(stream["frame_counts"][side])):
            raise ValueError(f"Invalid {side} frame indices")
        ts = np.array([r["host_receive_monotonic_ns"] for r in side_rows])
        idx = past(ts, ticks)
        valid &= (idx >= 1) & (ticks - ts[idx] < 50_000_000)
        fast_idx.append(idx)
        slow_idx.append(past(ts, slow_ticks))
    ext = np.array([r["external_host_capture_monotonic_ns"] for r in sync["frame_records"]])
    ext_idx = past(ext, slow_ticks)
    ends = np.stack(slow_idx, axis=1)
    ok = (ends.min(axis=1) >= CLIP - 1) & (ext_idx >= 0)
    # The slow result is only available after its processing budget.
    cache = past(slow_ticks[ok] + LATENCY_NS, ticks)
    valid &= cache >= 0
    valid &= ticks - slow_ticks[ok][cache] < SLOW_NS + LATENCY_NS
    if not valid.any() or not np.isfinite(state).all():
        raise ValueError("No usable samples or invalid measurements")
    print(
        "trace Hz",
        (len(ticks) - 1) * 1e9 / (ticks[-1] - ticks[0]),
        "samples",
        valid.sum(),
        "slow clips",
        ok.sum(),
        flush=True,
    )
    return stream, ends[ok], ext_idx[ok], len(ext), np.stack(fast_idx, 1)[valid], cache[valid], state[valid], y[valid]


@torch.no_grad()
def prepare(root, checkpoint, *, horizon=1, encoder=None, scene_size=56):
    stream, ends, ext_idx, n_ext, idx, cache, state, y = timeline(root, horizon)
    exterior = list((root / "videos/observation.exterior_image").glob("*/*.mp4"))
    if len(exterior) != 1:
        raise ValueError("Expected one exterior video for this single-episode run")
    scene = small(read_rgb(exterior[0], n_ext, scene_size)[ext_idx])
    if encoder is None:
        encoder = load_encoder(checkpoint, "cuda").eval().requires_grad_(requires_grad=False).bfloat16()
    if encoder.num_frames != CLIP or encoder.image_size != 224:
        raise ValueError("Expected 16-frame 224px encoder")
    fast = []
    embeddings = []
    for k, side in enumerate(SIDES):
        path = root / stream["videos"][side]
        with av.open(str(path)) as video:
            images = [f.to_image().resize((224, 224), 3) for f in video.decode(video=0)]
        if len(images) != stream["frame_counts"][side]:
            raise ValueError(f"Video/index mismatch for {side}")
        rgb = small(np.stack([np.asarray(im.resize((56, 56))) for im in images]))
        fast.extend([rgb[idx[:, k]], rgb[idx[:, k]] - rgb[idx[:, k] - 1]])
        # Normalize only once per frame and keep the sliding windows on GPU.
        frames = torch.stack([preprocess_image(im).bfloat16() for im in images]).cuda()
        del images
        clips = torch.tensor(ends[:, k, None] - np.arange(CLIP - 1, -1, -1), device="cuda")
        features = [encoder(frames[batch].transpose(1, 2)).float() for batch in clips.split(4)]
        embeddings.append(torch.cat(features))
        del frames
    return (
        torch.cat(fast, 1).cuda(),
        torch.from_numpy(state).cuda(),
        torch.cat(embeddings, 1),
        scene.cuda(),
        torch.from_numpy(cache).cuda(),
        torch.from_numpy(y).cuda(),
    )


def cnn(channels):
    return nn.Sequential(
        nn.Conv2d(channels, 16, 5, 3),
        nn.SiLU(),
        nn.Conv2d(16, 32, 3, 2),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d(2),
        nn.Flatten(),
    )


class FastSlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.scene = cnn(3)
        self.slow = nn.Sequential(nn.LayerNorm(1664), nn.Linear(1664, 128), nn.SiLU())
        self.touch = cnn(12)
        self.head = nn.Sequential(nn.Linear(263, 128), nn.SiLU(), nn.Linear(128, 7))

    def context(self, embedding, scene):
        return self.slow(torch.cat([embedding, self.scene(scene)], 1))

    def forward(self, touch, state, context):
        return self.head(torch.cat([self.touch(touch), state, context], 1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.manual_seed(42)
    touch, state, features, scene, cache, y = prepare(args.root, args.checkpoint)
    model = FastSlow().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    stats = {}
    for name, x in [("state", state), ("action", y)]:
        mean = x.mean(0)
        std = x.std(0, unbiased=False).clamp_min(1e-4)
        stats[name] = (mean, std)
        x.sub_(mean).div_(std)
    losses = []
    for ids in torch.randperm(len(y), device="cuda").split(32):
        j = cache[ids]
        pred = model(touch[ids], state[ids], model.context(features[j], scene[j]))
        loss = nn.functional.mse_loss(pred, y[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
    model.eval()
    with torch.inference_mode():
        context = model.context(features, scene)
        x = touch[:1], state[:1], context[cache[:1]]
        timings = []
        for _ in range(110):
            t = time.perf_counter()
            pred = model(*x)
            torch.cuda.synchronize()
            timings.append((time.perf_counter() - t) * 1000)
        if not torch.isfinite(pred).all():
            raise ValueError("Nonfinite prediction")
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "policy.pt"
    torch.save(
        {
            "policy": model.state_dict(),
            "stats": stats,
            "encoder": str(args.checkpoint.resolve()),
            "horizon_ns": HORIZON_NS,
            "slow_ns": SLOW_NS,
            "latency_ns": LATENCY_NS,
        },
        path,
    )
    restored = FastSlow().cuda().eval()
    restored.load_state_dict(torch.load(path, weights_only=True)["policy"])
    with torch.no_grad():
        torch.testing.assert_close(restored(*x), pred)
    metrics = {
        "steps": len(losses),
        "samples": len(y),
        "train_mse": float(np.mean(losses)),
        "fast_ms_p50_p95": np.percentile(timings[10:], [50, 95]).tolist(),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == "__main__":
    main()
