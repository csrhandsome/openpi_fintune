"""Unit tests for external DINOv3 / V-JEPA2 SoftSim benchmark adapters."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from force_encoder.softsim_external_benchmark import DINOV3_SPECS
from force_encoder.softsim_external_benchmark import DINOv3VideoAdapter
from force_encoder.softsim_external_benchmark import VJEPA2VideoAdapter
from force_encoder.softsim_external_benchmark import convert_dinov3_state_dict


class _FakeDINOv3(nn.Module):
    def __init__(self, dim: int, num_prefix: int = 5, num_patches: int = 196):
        super().__init__()
        self.dim = dim
        self.num_prefix = num_prefix
        self.num_patches = num_patches
        self.proj = nn.Linear(3, dim)

    def forward(self, pixel_values: torch.Tensor):
        bsz = pixel_values.shape[0]
        mean_rgb = pixel_values.mean(dim=(-1, -2))
        patch = self.proj(mean_rgb).unsqueeze(1).expand(bsz, self.num_patches, self.dim)
        prefix = torch.zeros(bsz, self.num_prefix, self.dim, dtype=patch.dtype, device=patch.device)
        return SimpleNamespace(last_hidden_state=torch.cat([prefix, patch], dim=1))


class _FakeVJEPA2Encoder(nn.Module):
    def __init__(self, dim: int, tubelet_size: int = 2, num_patches: int = 196):
        super().__init__()
        self.dim = dim
        self.tubelet_size = tubelet_size
        self.num_patches = num_patches
        self.proj = nn.Linear(3, dim)

    def forward(self, pixel_values_videos: torch.Tensor):
        # pixel_values_videos: [B, T, C, H, W]
        bsz, frames, _, _, _ = pixel_values_videos.shape
        tubelets = frames // self.tubelet_size
        grouped = pixel_values_videos.reshape(bsz, tubelets, self.tubelet_size, 3, *pixel_values_videos.shape[-2:])
        mean_rgb = grouped.mean(dim=(2, 4, 5))
        tokens = self.proj(mean_rgb).unsqueeze(2).expand(bsz, tubelets, self.num_patches, self.dim).flatten(1, 2)
        return SimpleNamespace(last_hidden_state=tokens)


def _synthetic_dinov3_raw_sd(dim: int, inter: int, layers: int, num_reg: int = 4) -> dict[str, torch.Tensor]:
    sd = {
        "cls_token": torch.randn(1, 1, dim),
        "mask_token": torch.randn(1, dim),
        "storage_tokens": torch.randn(1, num_reg, dim),
        "patch_embed.proj.weight": torch.randn(dim, 3, 16, 16),
        "patch_embed.proj.bias": torch.randn(dim),
        "rope_embed.periods": torch.linspace(1.0, 100.0, 16),
        "norm.weight": torch.ones(dim),
        "norm.bias": torch.zeros(dim),
    }
    for i in range(layers):
        p = f"blocks.{i}"
        qkv_bias = torch.randn(3 * dim)
        qkv_bias[dim : 2 * dim] = 0.0
        sd.update(
            {
                f"{p}.norm1.weight": torch.ones(dim),
                f"{p}.norm1.bias": torch.zeros(dim),
                f"{p}.norm2.weight": torch.ones(dim),
                f"{p}.norm2.bias": torch.zeros(dim),
                f"{p}.attn.qkv.weight": torch.randn(3 * dim, dim),
                f"{p}.attn.qkv.bias": qkv_bias,
                f"{p}.attn.qkv.bias_mask": torch.zeros(3 * dim),
                f"{p}.attn.proj.weight": torch.randn(dim, dim),
                f"{p}.attn.proj.bias": torch.randn(dim),
                f"{p}.ls1.gamma": torch.ones(dim),
                f"{p}.ls2.gamma": torch.ones(dim),
                f"{p}.mlp.fc1.weight": torch.randn(inter, dim),
                f"{p}.mlp.fc1.bias": torch.randn(inter),
                f"{p}.mlp.fc2.weight": torch.randn(dim, inter),
                f"{p}.mlp.fc2.bias": torch.randn(dim),
            }
        )
    return sd


def test_convert_dinov3_state_dict_maps_all_keys():
    spec = {**DINOV3_SPECS["dinov3_vitb16"], "num_hidden_layers": 2}
    raw = _synthetic_dinov3_raw_sd(spec["hidden_size"], spec["intermediate_size"], spec["num_hidden_layers"])
    converted = convert_dinov3_state_dict(raw, spec)
    assert "model.layer.0.attention.k_proj.bias" not in converted
    assert converted["model.layer.1.attention.q_proj.weight"].shape == (768, 768)
    assert converted["embeddings.register_tokens"].shape == (1, 4, 768)
    assert converted["embeddings.mask_token"].shape == (1, 1, 768)


def test_convert_dinov3_rejects_nonzero_key_bias():
    spec = {**DINOV3_SPECS["dinov3_vitb16"], "num_hidden_layers": 1}
    raw = _synthetic_dinov3_raw_sd(spec["hidden_size"], spec["intermediate_size"], 1)
    raw["blocks.0.attn.qkv.bias"][768] = 0.5
    with pytest.raises(ValueError, match="non-zero key bias"):
        convert_dinov3_state_dict(raw, spec)


def test_dinov3_adapter_tubelet_pair_matches_full():
    spec = DINOV3_SPECS["dinov3_vitb16"]
    adapter = DINOv3VideoAdapter(_FakeDINOv3(768), spec, frame_chunk=8)
    video = torch.randn(2, 3, 16, 224, 224)
    full = adapter.forward_full(video)
    assert full.shape == (2, 8 * 196, 768)
    past, future = adapter.tubelet_pair(video)
    tokens = full.unflatten(1, (8, 196))
    torch.testing.assert_close(past, tokens[:, -2].mean(dim=1))
    torch.testing.assert_close(future, tokens[:, -1].mean(dim=1))


def test_vjepa2_adapter_tubelet_pair_is_causal():
    adapter = VJEPA2VideoAdapter(_FakeVJEPA2Encoder(1024), 1024, clip_chunk=2)
    video = torch.randn(2, 3, 16, 224, 224)
    perturbed = video.clone()
    perturbed[:, :, -2:] += 10.0
    full = adapter.forward_full(video)
    assert full.shape == (2, 8 * 196, 1024)
    past_a, future_a = adapter.tubelet_pair(video)
    past_b, future_b = adapter.tubelet_pair(perturbed)
    torch.testing.assert_close(past_a, past_b)
    assert not torch.allclose(future_a, future_b)
