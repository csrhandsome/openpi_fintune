"""Single-episode capacity trial. Train the PI0.5 or PI0 action expert with frozen video JEPA."""

import argparse
from datetime import UTC
from datetime import datetime
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as functional
import yaml

from force_encoder.model import load_encoder
from openpi.models.pi0_config import Pi0Config
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.models_pytorch.pi0_pytorch import make_attn_mask
from openpi.training import tracking
from openpi.training.base_weights import ensure_pytorch_base_weights
from openpi.training.dh5_fast_slow import FastSlow
from openpi.training.dh5_fast_slow import prepare


def expert_parameters(pi):
    """Select expert index 1 in each dual Gemma block, including all norms."""
    for layer in pi.llm.layers:
        for modules in (
            layer.attn.q_proj,
            layer.attn.k_proj,
            layer.attn.v_proj,
            layer.attn.o_proj,
            layer.pre_attention_norms,
            layer.pre_ffw_norms,
            layer.mlps,
        ):
            yield from modules[1].parameters()
    yield from pi.llm.final_norms[1].parameters()


def load_policy(config, path, device="cuda"):
    if config.is_lora or config.action_horizon < 2:
        raise ValueError("This trial requires a dense expert with an action chunk")
    with torch.device("meta"):
        pi = PI0Pytorch(config)
    pi.load_state_dict(load_file(path), strict=True, assign=True)
    pi.requires_grad_(requires_grad=False)
    for param in expert_parameters(pi):
        param.requires_grad_(requires_grad=True)
    conditioning = (
        (pi.time_mlp_in, pi.time_mlp_out) if pi.pi05 else (pi.state_proj, pi.action_time_mlp_in, pi.action_time_mlp_out)
    )
    for module in (pi.action_in_proj, pi.action_out_proj, *conditioning):
        module.requires_grad_(requires_grad=True)
    # FP32 trainable weights and Adam moments, BF16 frozen matrices and autocast.
    for name, param in pi.named_parameters():
        if not param.requires_grad and param.ndim >= 2 and not name.startswith(("img.stem", "img.pos_embedding")):
            param.data = param.data.bfloat16()
    return pi.to(device)


def tokenize_episode(config, prompt, state):
    tokenizer = PaligemmaTokenizer(config.max_token_len)
    discrete = config.pi05 and config.discrete_state_input
    states = state.detach().cpu().numpy() if discrete else [None]
    pairs = [tokenizer.tokenize(prompt, row) for row in states]
    ids, masks = (torch.from_numpy(np.stack(items)) for items in zip(*pairs, strict=True))
    length = int(masks.sum(1).max())
    if not discrete:
        ids, masks = ids.expand(len(state), -1), masks.expand(len(state), -1)
    return ids[:, :length], masks[:, :length]


class JointPolicy(nn.Module):
    def __init__(self, pi, *, add_pi05_state_projection=False):
        super().__init__()
        self.pi = pi
        # PI0.5 has discrete state in its prefix but no pretrained continuous projection.
        self.state_proj = (
            nn.Linear(7, pi.action_in_proj.out_features) if pi.pi05 and add_pi05_state_projection else None
        )
        self.fast = FastSlow()
        self.condition = nn.Linear(256, pi.action_in_proj.out_features)

    def forward(self, touch, state, features, scene, target, prompt_ids, prompt_mask):
        pi = self.pi
        context = self.fast.context(features, functional.avg_pool2d(scene, 4))
        tactile = self.fast.touch(touch)
        quick = self.fast.head(torch.cat([tactile, state, context], dim=1))
        fast_loss = functional.mse_loss(quick.float(), target[:, 0])
        condition = self.condition(torch.cat([context, tactile], dim=1))
        if self.state_proj is not None:
            condition = condition + self.state_proj(state)
        with torch.no_grad():
            prefix, _ = pi.img(scene.permute(0, 2, 3, 1) * 2 - 1)
            language = pi.llm.embed(prompt_ids)
            prefix = torch.cat([prefix, language], dim=1)
        pad = pi.action_dim - state.shape[-1]
        action = functional.pad(target, (0, pad))
        noise = torch.randn_like(action)
        t = torch.rand(len(state), device=state.device).pow(1 / 1.5) * 0.999 + 0.001
        noisy = torch.lerp(action, noise, t[:, None, None])
        suffix, _, ar, cond = pi.embed_suffix(SimpleNamespace(state=functional.pad(state, (0, pad))), noisy, t)
        # PI0 has a state token. PI0.5 can optionally encode it in the prefix.
        suffix = torch.cat([condition[:, None], suffix], dim=1)
        ar = functional.pad(ar, (prefix.shape[1] + 1, 0))
        ar[prefix.shape[1]] = True
        if not pi.pi05:
            ar[prefix.shape[1] + 1] = False
        valid = torch.ones(len(state), len(ar), device=state.device, dtype=torch.bool)
        valid[:, prefix.shape[1] - prompt_mask.shape[1] : prefix.shape[1]] = prompt_mask
        outputs, _ = pi.llm(
            [prefix, suffix],
            positions=valid.int().cumsum(1) - 1,
            mask=make_attn_mask(valid, ar),
            adarms_cond=[None, cond],
        )
        velocity = pi.velocity_from_suffix(outputs[1][:, -pi.action_horizon :])
        return functional.mse_loss(velocity.float(), noise - action), fast_loss


def training_groups(policy, encoder):
    pi = policy.pi
    expert = list(expert_parameters(pi))
    groups = {
        "expert": expert,
        "action_in": list(pi.action_in_proj.parameters()),
        "action_out": list(pi.action_out_proj.parameters()),
        "time": [*pi.time_mlp_in.parameters(), *pi.time_mlp_out.parameters()]
        if pi.pi05
        else [*pi.action_time_mlp_in.parameters(), *pi.action_time_mlp_out.parameters()],
        "slow": [*policy.fast.scene.parameters(), *policy.fast.slow.parameters()],
        "fusion": list(policy.condition.parameters()),
        "touch": list(policy.fast.touch.parameters()),
        "fast_head": list(policy.fast.head.parameters()),
    }
    if not pi.pi05:
        groups["state_pretrained"] = list(pi.state_proj.parameters())
    elif policy.state_proj is not None:
        groups["state_new"] = list(policy.state_proj.parameters())
    frozen = {
        "siglip": set(pi.img.parameters()),
        "paligemma": set(pi.llm.parameters()) - set(expert),
        "jepa": set(encoder.parameters()),
    }
    selected = {p for group in groups.values() for p in group}
    all_params = set(policy.parameters()) | set(encoder.parameters())
    if selected != {p for p in all_params if p.requires_grad} or selected != all_params - set.union(*frozen.values()):
        raise RuntimeError("Unexpected trainable parameters")
    return groups, frozen


def normalize(x):
    dims = tuple(range(x.ndim - 1))
    mean, std = x.mean(dims), x.std(dims, unbiased=False).clamp_min(1e-4)
    x.sub_(mean).div_(std)
    return mean, std


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    cfg = yaml.safe_load(parser.parse_args().config.read_text())
    config = Pi0Config(**cfg["model"])
    variant = "pi05" if config.pi05 else "pi0"
    if config.pi05 and config.discrete_state_input:
        variant += "_discrete"
    if config.pi05 and cfg["train"].get("add_pi05_state_projection", False):
        variant += "_stateproj"
    cfg["exp_name"] += f"_{variant}" + datetime.now(UTC).strftime("_%Y%m%d_%H%M%S")
    train, data = cfg["train"], cfg["data"]
    torch.manual_seed(train["seed"])
    out = Path(train["output"]) / cfg["exp_name"]
    out.mkdir(parents=True)
    print(out, flush=True)
    tasks = pd.read_parquet(Path(data["root"]) / "meta/tasks.parquet")
    if len(tasks) != 1:
        raise ValueError("This DH5 trial expects one task")
    cfg["prompt"] = str(tasks.index[0])
    if not train.get("weights"):
        base = SimpleNamespace(model=config, pytorch_weight_path=None, jax_weight_path=None)
        train["weights"] = ensure_pytorch_base_weights(base, is_main=True)
    cfg["model"].update(
        pi05=config.pi05, max_token_len=config.max_token_len, discrete_state_input=config.discrete_state_input
    )
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    encoder = load_encoder(data["encoder"], "cuda").bfloat16()
    touch, state, features, scene, cache, y = prepare(
        Path(data["root"]), data["encoder"], horizon=config.action_horizon, encoder=encoder, scene_size=224
    )
    stats = {"state": normalize(state), "action": normalize(y)}
    pi = load_policy(config, train["weights"])
    tokens, masks = tokenize_episode(config, cfg["prompt"], state)
    tokens, masks = tokens.cuda(), masks.cuda()
    policy = JointPolicy(pi, add_pi05_state_projection=train.get("add_pi05_state_projection", False)).cuda()
    pi.img.eval()
    params = [p for p in policy.parameters() if p.requires_grad]
    groups, frozen = training_groups(policy, encoder)
    expert = groups["expert"]
    print(
        "expert",
        sum(p.numel() for p in expert),
        "trainable",
        sum(p.numel() for p in params),
        "JEPA resident",
        sum(p.numel() for p in encoder.parameters()),
        flush=True,
    )
    opt = torch.optim.AdamW(params, lr=train["lr"], fused=True)
    sdk = tracking.init_tracking(cfg, out, resuming=False)
    try:
        for step in range(1, train["steps"] + 1):
            start = time.perf_counter()
            ids = torch.randint(len(y), (train["batch_size"],), device="cuda")
            j = cache[ids]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                flow, fast = policy(touch[ids], state[ids], features[j], scene[j], y[ids], tokens[ids], masks[ids])
            (flow + fast).backward()
            norm = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if step == 1:
                if any(p.grad is None for p in params):
                    raise RuntimeError("Disconnected trainable parameter")
                before = {p: p.detach().clone() for p in params}
                versions = {p: p._version for group in frozen.values() for p in group}  # noqa: SLF001
            opt.step()
            if step == 1:
                audit = {}
                for name, group in (groups | frozen).items():
                    if name in frozen:
                        count = sum(p.grad is None and p._version == versions[p] for p in group)  # noqa: SLF001
                        check = "frozen"
                    else:
                        count = sum(not torch.equal(p, before[p]) for p in group)
                        check = "updated"
                    audit[name] = {check: count, "tensors": len(group), "parameters": sum(p.numel() for p in group)}
                del before, versions
                print("parameter audit", audit, flush=True)
                (out / "audit.json").write_text(json.dumps(audit, indent=2))
                if any(row.get("updated", row.get("frozen")) != row["tensors"] for row in audit.values()):
                    raise RuntimeError("Incomplete parameter audit")
            torch.cuda.synchronize()
            metrics = {
                "flow_loss": flow.item(),
                "fast_mse": fast.item(),
                "grad_norm": norm.item(),
                "step_seconds": time.perf_counter() - start,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }
            print(step, metrics, flush=True)
            with (out / "metrics.jsonl").open("a") as f:
                print(json.dumps(dict(step=step, **metrics)), file=f)
            if sdk:
                sdk.log(metrics, step=step)
        torch.save(
            {
                "trainable": {k: p.detach() for k, p in policy.named_parameters() if p.requires_grad},
                "stats": stats,
                "config": cfg,
            },
            out / "policy.pt",
        )
    finally:
        if sdk:
            sdk.finish()


if __name__ == "__main__":
    main()
