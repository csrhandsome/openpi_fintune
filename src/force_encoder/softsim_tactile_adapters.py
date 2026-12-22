"""Standalone frozen adapters for Sparsh (DINO/V-JEPA) and AnyTouch 2 tactile SSL models.

Implements exact architecture and preprocessing from the official releases so they
run cleanly on the aligned SoftSim advantage benchmark without depending on legacy
third_party decorator imports or xFormers.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

ANYTOUCH2_SENSOR_IDS = {
    "gelsight": 0,
    "digit": 1,
    "gelslim": 2,
    "gelsight_mini": 3,
    "duragel": 4,
    "dm": 5,
    "universal": -1,
}


def unnormalize_imagenet(x: torch.Tensor) -> torch.Tensor:
    """Convert ImageNet-normalized [..., C, ...] tensor back to RGB [0, 1]."""
    shape = [1] * x.ndim
    shape[1] = 3
    mean = x.new_tensor(IMAGENET_MEAN).view(*shape)
    std = x.new_tensor(IMAGENET_STD).view(*shape)
    return (x * std + mean).clamp(0.0, 1.0)


def normalize_clip(x01: torch.Tensor) -> torch.Tensor:
    """Normalize [0, 1] RGB tensor with OpenAI/DataComp CLIP mean/std."""
    shape = [1] * x01.ndim
    shape[1] = 3
    mean = x01.new_tensor(CLIP_MEAN).view(*shape)
    std = x01.new_tensor(CLIP_STD).view(*shape)
    return (x01 - mean) / std


def apply_bg_diff(videos_imagenet: torch.Tensor, bg_imagenet: torch.Tensor | None, offset: float) -> torch.Tensor:
    """Unnormalize SoftSim clip and apply Sparsh/AnyTouch2 background subtraction."""
    rgb = unnormalize_imagenet(videos_imagenet)
    if bg_imagenet is None:
        return rgb
    bg = unnormalize_imagenet(bg_imagenet)
    return (rgb - bg.unsqueeze(2) + offset).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Minimal exact Sparsh ViT (matches facebook/sparsh-{dino,vjepa}-base weights)
# ---------------------------------------------------------------------------


def _create_ndgrid(resolution: Sequence[int], device: torch.device) -> torch.Tensor:
    axes = [torch.arange(0, res, dtype=torch.float32, device=device) for res in resolution]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    return grid.reshape(-1, len(resolution))


class _SparshSinusoidalEmbed(nn.Module):
    def __init__(self, size: Sequence[int], stride: Sequence[int], embed_dim: int = 768):
        super().__init__()
        self.patches_resolution = [s // st for s, st in zip(size, stride)]
        self.embed_dim = embed_dim
        num_bands = math.ceil(embed_dim / (2 * len(size)))
        freqs = torch.linspace(0.0, 1.0, steps=num_bands + 1)[:-1]
        bands = torch.stack([10000.0**-freqs for _ in range(len(size))], dim=0)
        self.register_buffer("frequency_bands", bands)
        self._cache: dict[torch.device, torch.Tensor] = {}

    def forward(self, device: torch.device) -> torch.Tensor:
        if device not in self._cache:
            grid = _create_ndgrid(self.patches_resolution, device=device)
            feats = grid[..., None] * self.frequency_bands.to(device=device, dtype=torch.float32)
            encoded = torch.cat([torch.sin(feats), torch.cos(feats)], dim=-1).flatten(-2, -1)
            self._cache[device] = encoded[..., : self.embed_dim]
        return self._cache[device]


class _SparshPatchEmbed(nn.Module):
    def __init__(self, in_chans: int, embed_dim: int, patch_size: int = 16, tubelet_size: int | None = None):
        super().__init__()
        if tubelet_size is None:
            self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        else:
            self.proj = nn.Conv3d(
                in_chans,
                embed_dim,
                kernel_size=(tubelet_size, patch_size, patch_size),
                stride=(tubelet_size, patch_size, patch_size),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _SparshLayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _SparshAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 12):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, seq, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = functional.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(bsz, seq, dim))


class _SparshMlp(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _SparshBlock(nn.Module):
    def __init__(self, dim: int = 768, num_heads: int = 12, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _SparshAttention(dim, num_heads=num_heads)
        self.ls1 = _SparshLayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _SparshMlp(dim, mlp_ratio=mlp_ratio)
        self.ls2 = _SparshLayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class SparshViT(nn.Module):
    """Exact inference architecture for facebook/sparsh-{dino,vjepa}-base."""

    def __init__(
        self,
        *,
        is_video: bool,
        in_chans: int,
        img_size: int = 224,
        patch_size: int = 16,
        num_frames: int = 4,
        tubelet_size: int = 2,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        num_register_tokens: int = 1,
    ):
        super().__init__()
        self.is_video = is_video
        self.num_register_tokens = num_register_tokens
        self.embed_dim = embed_dim
        self.patch_embed = _SparshPatchEmbed(
            in_chans=in_chans,
            embed_dim=embed_dim,
            patch_size=patch_size,
            tubelet_size=tubelet_size if is_video else None,
        )
        self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim))
        if is_video:
            # Matches Sparsh VisionTransformer: stride = [num_frames // tubelet_size, patch, patch]
            self.pos_embed = _SparshSinusoidalEmbed(
                [num_frames, img_size, img_size],
                [num_frames // tubelet_size, patch_size, patch_size],
                embed_dim=embed_dim,
            )
        else:
            self.pos_embed = _SparshSinusoidalEmbed(
                [img_size, img_size],
                [patch_size, patch_size],
                embed_dim=embed_dim,
            )
        self.blocks = nn.ModuleList([_SparshBlock(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward_patches(self, x: torch.Tensor) -> torch.Tensor:
        pos = self.pos_embed(x.device).to(dtype=x.dtype).unsqueeze(0)
        tokens = self.patch_embed(x) + pos
        regs = self.register_tokens.expand(tokens.shape[0], -1, -1).to(dtype=tokens.dtype)
        tokens = torch.cat((regs, tokens), dim=1)
        for blk in self.blocks:
            tokens = blk(tokens)
        return self.norm(tokens)[:, self.num_register_tokens :]


class SparshDinoAdapter(nn.Module):
    """Wraps frozen Sparsh DINO-Base (6-channel [I_t, I_{t-prev}], bg-subtracted)."""

    def __init__(self, model: SparshViT, *, bg_subtract: bool = True, chunk_size: int = 32):
        super().__init__()
        self.model = model
        self.embed_dim = model.embed_dim
        self.grid_size = 14
        self.temporal_size = 8
        self.tubelet_size = 2
        self.bg_subtract = bg_subtract
        self.chunk_size = chunk_size
        self.accepts_bg = True

    def _run_chunks(self, pairs: torch.Tensor) -> torch.Tensor:
        outs = []
        for start in range(0, len(pairs), self.chunk_size):
            outs.append(self.model.forward_patches(pairs[start : start + self.chunk_size]))
        return torch.cat(outs, dim=0)

    def _prep(self, videos: torch.Tensor, bg: torch.Tensor | None) -> torch.Tensor:
        return apply_bg_diff(videos, bg if self.bg_subtract else None, offset=0.5)

    def _pair_at(self, rgb: torch.Tensor, t_idx: int) -> torch.Tensor:
        # SoftSim clip stride is 2 raw frames -> delta=2 clip steps is 4 raw frames (closest to Sparsh stride=5).
        prev_idx = max(0, t_idx - 2)
        return torch.cat((rgb[:, :, t_idx], rgb[:, :, prev_idx]), dim=1)

    def forward_full(self, videos: torch.Tensor, bg: torch.Tensor | None = None) -> torch.Tensor:
        # videos: [B, 3, 16, 224, 224] -> [B, 8 * 196, 768]
        rgb = self._prep(videos, bg)
        bsz = rgb.shape[0]
        pairs = torch.stack([self._pair_at(rgb, 2 * k + 1) for k in range(self.temporal_size)], dim=1)
        tokens = self._run_chunks(pairs.flatten(0, 1)).float()
        return tokens.reshape(bsz, self.temporal_size * self.grid_size**2, self.embed_dim)

    def tubelet_pair(self, videos: torch.Tensor, bg: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = self._prep(videos, bg)
        bsz = rgb.shape[0]
        pairs = torch.cat((self._pair_at(rgb, 13), self._pair_at(rgb, 15)), dim=0)
        tokens = self._run_chunks(pairs).float().mean(dim=1)
        return tokens[:bsz], tokens[bsz:]


class SparshVjepaAdapter(nn.Module):
    """Wraps frozen Sparsh V-JEPA-Base (4-frame RGB clips, tubelet_size=2, bg-subtracted)."""

    def __init__(self, model: SparshViT, *, bg_subtract: bool = True, chunk_size: int = 32):
        super().__init__()
        self.model = model
        self.embed_dim = model.embed_dim
        self.grid_size = 14
        self.temporal_size = 8
        self.tubelet_size = 2
        self.bg_subtract = bg_subtract
        self.chunk_size = chunk_size
        self.accepts_bg = True

    def _run_chunks(self, clips: torch.Tensor) -> torch.Tensor:
        outs = []
        for start in range(0, len(clips), self.chunk_size):
            outs.append(self.model.forward_patches(clips[start : start + self.chunk_size]))
        return torch.cat(outs, dim=0)

    def _prep(self, videos: torch.Tensor, bg: torch.Tensor | None) -> torch.Tensor:
        return apply_bg_diff(videos, bg if self.bg_subtract else None, offset=0.5)

    def forward_full(self, videos: torch.Tensor, bg: torch.Tensor | None = None) -> torch.Tensor:
        # Process 4 non-overlapping 4-frame windows -> 4 * 2 = 8 tubelets of 196 patches.
        rgb = self._prep(videos, bg)
        bsz = rgb.shape[0]
        windows = rgb.reshape(bsz, 3, 4, 4, 224, 224).permute(0, 2, 1, 3, 4, 5).flatten(0, 1)
        tokens = self._run_chunks(windows).float()
        return tokens.reshape(bsz, self.temporal_size * self.grid_size**2, self.embed_dim)

    def tubelet_pair(self, videos: torch.Tensor, bg: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # Strictly causal: past sees frames [10,11,12,13] (last tubelet=[12,13]), future sees [12,13,14,15].
        rgb = self._prep(videos, bg)
        bsz = rgb.shape[0]
        spatial = self.grid_size**2
        clips = torch.cat((rgb[:, :, 10:14], rgb[:, :, 12:16]), dim=0)
        tokens = self._run_chunks(clips)[:, -spatial:].float().mean(dim=1)
        return tokens[:bsz], tokens[bsz:]


# ---------------------------------------------------------------------------
# AnyTouch 2 (4-frame TactileVideoMAE built on CLIP-ViT-B/16)
# ---------------------------------------------------------------------------


class AnyTouch2Adapter(nn.Module):
    """Wraps frozen AnyTouch 2 4-frame encoder (probe=True pre-projection 768D patches)."""

    def __init__(
        self,
        vision_model: nn.Module,
        sensor_token: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        sensor_name: str = "gelsight_mini",
        bg_subtract: bool = True,
        chunk_size: int = 32,
    ):
        super().__init__()
        if sensor_name not in ANYTOUCH2_SENSOR_IDS:
            raise ValueError(f"Unknown AnyTouch2 sensor_name: {sensor_name}")
        self.touch_model = vision_model
        self.register_buffer("sensor_token", sensor_token)
        self.register_buffer("new_position_ids", position_ids)
        self.sensor_id = ANYTOUCH2_SENSOR_IDS[sensor_name]
        self.embed_dim = 768
        self.grid_size = 14
        self.temporal_size = 8
        self.tubelet_size = 2
        self.bg_subtract = bg_subtract
        self.chunk_size = chunk_size
        self.accepts_bg = True

    def _forward_clips(self, clips: torch.Tensor) -> torch.Tensor:
        # clips: [N, 3, 4, 224, 224] -> [N, 2 * 196, 768]
        outs = []
        emb = self.touch_model.embeddings
        pos_emb = emb.position_embedding(self.new_position_ids)  # [1, 393, 768]
        sensor_emb_one = self.sensor_token[self.sensor_id].unsqueeze(0)  # [1, 5, 768]
        for start in range(0, len(clips), self.chunk_size):
            chunk = clips[start : start + self.chunk_size]
            bsz = chunk.shape[0]
            dtype = emb.patch_embedding.weight.dtype
            patches = emb.patch_embedding(chunk.to(dtype=dtype)).flatten(2).transpose(1, 2)
            patches = patches + pos_emb[:, 1:, :].to(dtype=dtype)
            cls_emb = (emb.class_embedding + pos_emb[:, 0, :]).expand(bsz, 1, -1).to(dtype=dtype)
            s_emb = sensor_emb_one.expand(bsz, -1, -1).to(dtype=dtype)
            hidden = torch.cat((cls_emb, s_emb, patches), dim=1)
            hidden = self.touch_model.pre_layrnorm(hidden)
            enc_out = self.touch_model.encoder(inputs_embeds=hidden)
            last = enc_out[0] if isinstance(enc_out, tuple) else enc_out.last_hidden_state
            outs.append(last[:, 6:, :])
        return torch.cat(outs, dim=0)

    def _prep(self, videos: torch.Tensor, bg: torch.Tensor | None) -> torch.Tensor:
        rgb = apply_bg_diff(videos, bg if self.bg_subtract else None, offset=130.0 / 255.0)
        return normalize_clip(rgb)

    def forward_full(self, videos: torch.Tensor, bg: torch.Tensor | None = None) -> torch.Tensor:
        clip_norm = self._prep(videos, bg)
        bsz = clip_norm.shape[0]
        windows = clip_norm.reshape(bsz, 3, 4, 4, 224, 224).permute(0, 2, 1, 3, 4, 5).flatten(0, 1)
        tokens = self._forward_clips(windows).float()
        return tokens.reshape(bsz, self.temporal_size * self.grid_size**2, self.embed_dim)

    def tubelet_pair(self, videos: torch.Tensor, bg: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        clip_norm = self._prep(videos, bg)
        bsz = clip_norm.shape[0]
        spatial = self.grid_size**2
        clips = torch.cat((clip_norm[:, :, 10:14], clip_norm[:, :, 12:16]), dim=0)
        tokens = self._forward_clips(clips)[:, -spatial:].float().mean(dim=1)
        return tokens[:bsz], tokens[bsz:]


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_sparsh_adapter(variant: str, weights_path: Path, device: torch.device) -> nn.Module:
    from safetensors.torch import load_file

    is_video = variant == "sparsh_vjepa_base"
    model = SparshViT(
        is_video=is_video,
        in_chans=3 if is_video else 6,
        img_size=224,
        patch_size=16,
        num_frames=4,
        tubelet_size=2,
        embed_dim=768,
        depth=12,
        num_heads=12,
        num_register_tokens=1,
    )
    sd = load_file(str(weights_path))
    model.load_state_dict(sd, strict=True)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = model.to(device=device, dtype=dtype).eval().requires_grad_(requires_grad=False)
    return SparshVjepaAdapter(model) if is_video else SparshDinoAdapter(model)


def load_anytouch2_adapter(
    ckpt_path: Path,
    device: torch.device,
    *,
    sensor_name: str = "gelsight_mini",
    bg_subtract: bool = True,
) -> AnyTouch2Adapter:
    from transformers import CLIPVisionConfig
    from transformers.models.clip.modeling_clip import CLIPVisionTransformer

    cfg = CLIPVisionConfig(
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=12,
        num_attention_heads=12,
        image_size=224,
        patch_size=16,
        num_channels=3,
        hidden_act="gelu",
        layer_norm_eps=1e-5,
    )
    vision_model = CLIPVisionTransformer(cfg)
    vision_model.embeddings.patch_embedding = nn.Conv3d(
        in_channels=3,
        out_channels=768,
        kernel_size=(2, 16, 16),
        stride=(2, 16, 16),
        bias=False,
    )
    vision_model.embeddings.position_embedding = nn.Embedding(393, 768)

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw.get("model", raw) if isinstance(raw, dict) else raw
    prefix = "touch_mae_model.touch_model."
    vision_sd = {
        k[len(prefix) :]: v
        for k, v in sd.items()
        if k.startswith(prefix) and "decoder" not in k and "mask_token" not in k
    }
    vision_model.load_state_dict(vision_sd, strict=True)
    sensor_token = sd["touch_mae_model.sensor_token"].clone()
    position_ids = sd["touch_mae_model.new_position_ids"].clone()
    del raw, sd, vision_sd

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    vision_model = vision_model.to(device=device, dtype=dtype).eval().requires_grad_(requires_grad=False)
    sensor_token = sensor_token.to(device=device, dtype=dtype)
    position_ids = position_ids.to(device=device, dtype=torch.long)
    return AnyTouch2Adapter(
        vision_model,
        sensor_token,
        position_ids,
        sensor_name=sensor_name,
        bg_subtract=bg_subtract,
    )
