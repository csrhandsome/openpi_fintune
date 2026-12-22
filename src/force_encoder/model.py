"""Image/video JEPA with rectangular tube targets and an EMA teacher.

Inputs are RGB tensors normalized by the dataset. Mask indices are sampled on
CPU, shared by a minibatch, and moved to the image device before use. Sharing
indices keeps all sequences dense without padding or exposing masked pixels.
"""

import copy
from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional

from force_encoder.sigreg import SIGReg


@dataclass(frozen=True)
class JEPAMasks:
    context: torch.Tensor
    targets: tuple[torch.Tensor, ...]


def sample_masks(
    grid_size: int,
    *,
    num_local_targets: int = 2,
    num_global_targets: int = 2,
    local_scale: tuple[float, float] = (0.05, 0.10),
    global_scale: tuple[float, float] = (0.15, 0.20),
    max_target_overlap: float = 0.25,
    generator: torch.Generator | None = None,
) -> JEPAMasks:
    """Sample rectangles, retaining at least one context patch.

    Pairwise intersection divided by the smaller rectangle's area is bounded
    by ``max_target_overlap``. Random search is followed by an exhaustive
    fallback for the next rectangle. Unsatisfiable settings fail explicitly;
    neither overlap nor context exclusion is silently relaxed.
    """
    if grid_size < 2:
        raise ValueError("JEPA requires a patch grid of at least 2 by 2")
    if num_local_targets < 0 or num_global_targets < 0 or num_local_targets + num_global_targets == 0:
        raise ValueError("At least one target rectangle is required")
    if not 0 <= max_target_overlap <= 1:
        raise ValueError("max_target_overlap must be between 0 and 1")
    total = grid_size**2
    target_sets: list[set[int]] = []
    occupied: set[int] = set()
    scales = [local_scale] * num_local_targets + [global_scale] * num_global_targets
    for scale in scales:
        if len(scale) != 2 or not 0 < scale[0] <= scale[1] <= 1:
            raise ValueError(f"Invalid target area scale: {scale}")
        min_area = max(1, round(total * scale[0]))
        max_area = max(min_area, round(total * scale[1]))
        shapes = [
            (height, width)
            for height in range(1, grid_size + 1)
            for width in range(1, grid_size + 1)
            if min_area <= height * width <= max_area and 0.5 <= height / width <= 2.0
        ]
        if not shapes:
            raise ValueError(f"No rectangular patch mask fits scale {scale} on a {grid_size} by {grid_size} grid")

        def acceptable(candidate: set[int]) -> bool:
            return len(occupied | candidate) < total and all(
                len(previous & candidate) / min(len(previous), len(candidate)) <= max_target_overlap
                for previous in target_sets
            )

        def rectangle(height: int, width: int, top: int, left: int) -> set[int]:
            return {row * grid_size + col for row in range(top, top + height) for col in range(left, left + width)}

        chosen = None
        for _ in range(128):
            height, width = shapes[int(torch.randint(len(shapes), (), generator=generator))]
            top = int(torch.randint(grid_size - height + 1, (), generator=generator))
            left = int(torch.randint(grid_size - width + 1, (), generator=generator))
            candidate = rectangle(height, width, top, left)
            if acceptable(candidate):
                chosen = candidate
                break
        if chosen is None:
            for index in torch.randperm(len(shapes), generator=generator).tolist():
                height, width = shapes[index]
                for top in range(grid_size - height + 1):
                    for left in range(grid_size - width + 1):
                        candidate = rectangle(height, width, top, left)
                        if acceptable(candidate):
                            chosen = candidate
                            break
                    if chosen is not None:
                        break
                if chosen is not None:
                    break
        if chosen is None:
            raise ValueError(
                "Could not place JEPA target rectangles while preserving context and overlap bounds; "
                "reduce target count/area or increase max_target_overlap"
            )
        occupied.update(chosen)
        target_sets.append(chosen)
    return JEPAMasks(
        context=torch.tensor(sorted(set(range(total)) - occupied), dtype=torch.long),
        targets=tuple(torch.tensor(sorted(target), dtype=torch.long) for target in target_sets),
    )


def _position_embedding(grid_size: int, dim: int) -> torch.Tensor:
    if dim % 4:
        raise ValueError("Embedding dimensions must be divisible by four for 2D sinusoidal positions")
    axis = torch.arange(grid_size, dtype=torch.float32)
    row, col = torch.meshgrid(axis, axis, indexing="ij")
    frequency = 1.0 / (10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4)))
    positions = [coordinate.flatten()[:, None] * frequency for coordinate in (row, col)]
    return torch.cat([value for position in positions for value in (position.sin(), position.cos())], dim=-1)[None]


def _spatiotemporal_position_embedding(grid_size: int, time_steps: int, dim: int) -> torch.Tensor:
    spatial = _position_embedding(grid_size, dim)
    if time_steps == 1:
        return spatial
    frequency = 1.0 / (10000 ** (torch.arange(dim // 2, dtype=torch.float32) / (dim // 2)))
    phase = torch.arange(time_steps, dtype=torch.float32)[:, None] * frequency
    temporal = torch.cat((phase.sin(), phase.cos()), dim=-1)
    return (spatial[:, None] + temporal[None, :, None]).flatten(1, 2)


def _transformer(dim: int, depth: int, heads: int, mlp_ratio: float) -> nn.TransformerEncoder:
    if depth < 1 or dim % heads:
        raise ValueError("Transformer depth must be positive and dimension divisible by number of heads")
    layer = nn.TransformerEncoderLayer(
        d_model=dim,
        nhead=heads,
        dim_feedforward=int(dim * mlp_ratio),
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    transformer = nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(dim), enable_nested_tensor=False)
    # TransformerEncoder clones the first layer; initialize each clone independently.
    for module in transformer.modules():
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.MultiheadAttention):
            nn.init.xavier_uniform_(module.in_proj_weight)
    return transformer


class ImageEncoder(nn.Module):
    """Vision transformer exposing pooled embeddings and image/video patch tokens.

    ``forward(images)`` returns ``[B, D]`` mean-pooled embeddings.
    Video input is ``[B, 3, num_frames, H, W]``. Tokens are flattened in
    time/row/column order: ``[B, (T/tubelet_size)*(H/P)*(W/P), D]``.
    """

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 192,
        depth: int = 12,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        input_mode: str = "single_frame",
        num_frames: int = 1,
        tubelet_size: int = 1,
    ):
        super().__init__()
        if image_size <= 0 or patch_size <= 0 or image_size % patch_size:
            raise ValueError("image_size must be positive and divisible by patch_size")
        if input_mode not in {"single_frame", "spatiotemporal"}:
            raise ValueError("input_mode must be single_frame or spatiotemporal")
        if input_mode == "single_frame":
            num_frames, tubelet_size = 1, 1
        if num_frames < 1 or tubelet_size < 1 or num_frames % tubelet_size:
            raise ValueError("num_frames must be positive and divisible by tubelet_size")
        if input_mode == "spatiotemporal" and (num_frames < 2 or num_frames // tubelet_size < 2):
            raise ValueError("spatiotemporal mode needs at least two temporal tokens per spatial position")
        self.input_mode = input_mode
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.temporal_size = num_frames // tubelet_size
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.grid_size = image_size // patch_size
        self.config = {
            "image_size": image_size,
            "patch_size": patch_size,
            "embed_dim": embed_dim,
            "depth": depth,
            "num_heads": num_heads,
            "mlp_ratio": mlp_ratio,
            "input_mode": input_mode,
            "num_frames": num_frames,
            "tubelet_size": tubelet_size,
        }
        if input_mode == "single_frame":
            self.patch_embed = nn.Conv2d(3, embed_dim, patch_size, stride=patch_size)
        else:
            kernel = (tubelet_size, patch_size, patch_size)
            self.patch_embed = nn.Conv3d(3, embed_dim, kernel, stride=kernel)
        self.register_buffer(
            "pos_embed", _spatiotemporal_position_embedding(self.grid_size, self.temporal_size, embed_dim)
        )
        self.blocks = _transformer(embed_dim, depth, num_heads, mlp_ratio)

    def forward_features(self, images: torch.Tensor, indices: torch.Tensor | None = None) -> torch.Tensor:
        expected = (3, self.image_size, self.image_size)
        if self.input_mode == "spatiotemporal":
            expected = (3, self.num_frames, self.image_size, self.image_size)
        if tuple(images.shape[1:]) != expected:
            raise ValueError(f"Expected RGB input [B, {expected}], got {images.shape}")
        tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
        tokens = tokens + self.pos_embed.to(dtype=tokens.dtype)
        if indices is not None:
            tokens = tokens.index_select(1, indices)
        return self.blocks(tokens)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.forward_features(images).mean(dim=1)


class ImageJEPA(nn.Module):
    """Masked image/video prediction with an EMA teacher or shared-encoder SIGReg."""

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 192,
        depth: int = 12,
        num_heads: int = 3,
        predictor_depth: int = 4,
        predictor_dim: int = 192,
        mlp_ratio: float = 4.0,
        num_local_targets: int = 2,
        num_global_targets: int = 2,
        local_scale: tuple[float, float] = (0.05, 0.10),
        global_scale: tuple[float, float] = (0.15, 0.20),
        max_target_overlap: float = 0.25,
        input_mode: str = "single_frame",
        num_frames: int = 1,
        tubelet_size: int = 1,
        target_mode: str = "ema",
        sigreg_weight: float = 0.09,
        sigreg_knots: int = 17,
        sigreg_num_proj: int = 1024,
    ):
        super().__init__()
        self.context_encoder = ImageEncoder(
            image_size, patch_size, embed_dim, depth, num_heads, mlp_ratio, input_mode, num_frames, tubelet_size
        )
        if target_mode not in {"ema", "sigreg"}:
            raise ValueError("target_mode must be ema or sigreg")
        if not math.isfinite(sigreg_weight) or sigreg_weight <= 0:
            raise ValueError("sigreg_weight must be finite and positive")
        self.target_mode = target_mode
        self.sigreg_weight = sigreg_weight
        self.target_encoder = (
            copy.deepcopy(self.context_encoder).requires_grad_(requires_grad=False).eval()
            if target_mode == "ema"
            else None
        )
        if target_mode == "sigreg":
            self.target_projector = nn.Sequential(
                nn.Linear(embed_dim, embed_dim * 2),
                nn.BatchNorm1d(embed_dim * 2),
                nn.GELU(),
                nn.Linear(embed_dim * 2, embed_dim),
            )
            self.sigreg = SIGReg(sigreg_knots, sigreg_num_proj)
        self.context_projection = nn.Linear(embed_dim, predictor_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_dim))
        self.register_buffer(
            "predictor_pos_embed",
            _spatiotemporal_position_embedding(
                self.context_encoder.grid_size, self.context_encoder.temporal_size, predictor_dim
            ),
        )
        self.predictor = _transformer(predictor_dim, predictor_depth, num_heads, mlp_ratio)
        self.prediction_head = nn.Linear(predictor_dim, embed_dim)
        self.mask_config = {
            "num_local_targets": num_local_targets,
            "num_global_targets": num_global_targets,
            "local_scale": local_scale,
            "global_scale": global_scale,
            "max_target_overlap": max_target_overlap,
        }
        self.model_config = {
            **self.context_encoder.config,
            "predictor_depth": predictor_depth,
            "predictor_dim": predictor_dim,
            **self.mask_config,
            "target_mode": target_mode,
            "sigreg_weight": sigreg_weight,
            "sigreg_knots": sigreg_knots,
            "sigreg_num_proj": sigreg_num_proj,
        }

    def train(self, mode: bool = True):  # noqa: FBT001, FBT002
        super().train(mode)
        if self.target_encoder is not None:
            self.target_encoder.eval()
        return self

    def sample_masks(self, generator: torch.Generator | None = None) -> JEPAMasks:
        masks = sample_masks(self.context_encoder.grid_size, generator=generator, **self.mask_config)
        # V-JEPA-style tubes: hide a spatial region at every temporal position,
        # preventing the same patch in a neighbouring frame from being exposed.
        offsets = torch.arange(self.context_encoder.temporal_size) * self.context_encoder.grid_size**2

        def expand(indices):
            return (offsets[:, None] + indices[None]).flatten()

        return JEPAMasks(expand(masks.context), tuple(expand(target) for target in masks.targets))

    def forward(self, images: torch.Tensor, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        masks = self.sample_masks(generator)
        context_indices = masks.context.to(images.device)
        target_indices = torch.unique(torch.cat(masks.targets)).to(images.device)
        if self.target_mode == "ema":
            with torch.no_grad():
                targets = self.target_encoder.forward_features(images).index_select(1, target_indices)
                targets = functional.layer_norm(targets.float(), (targets.shape[-1],))
            regularization = images.new_zeros((), dtype=torch.float32)
        else:
            # One encoder, no EMA copy and no stop-gradient on the full-input branch.
            full = self.context_encoder.forward_features(images)
            full = self.target_projector(full.flatten(0, 1)).reshape_as(full).float()
            targets = full.index_select(1, target_indices)
            # Average spatial tokens, then regularize each temporal position across
            # independent clips. Temporal/positional diversity cannot fake batch diversity.
            populations = full.reshape(len(images), self.context_encoder.temporal_size, -1, full.shape[-1]).mean(2)
            regularization = self.sigreg(populations.transpose(0, 1), generator=generator)
        context = self.context_projection(self.context_encoder.forward_features(images, context_indices))
        position = self.predictor_pos_embed.to(dtype=context.dtype)
        context = context + position.index_select(1, context_indices)
        target_tokens = self.mask_token.to(dtype=context.dtype) + position.index_select(1, target_indices)
        target_tokens = target_tokens.expand(images.shape[0], -1, -1)
        predictions = self.predictor(torch.cat((context, target_tokens), dim=1))[:, context.shape[1] :]
        predictions = self.prediction_head(predictions)
        detached = predictions.detach().float()
        time_steps = self.context_encoder.temporal_size
        prediction_loss = functional.mse_loss(predictions.float(), targets)
        return {
            "loss": prediction_loss + self.sigreg_weight * regularization,
            "prediction_loss": prediction_loss,
            "sigreg_loss": regularization.detach(),
            "target_std": targets.flatten(0, 1).std(dim=0, unbiased=False).mean().detach(),
            "prediction_std": predictions.detach().float().flatten(0, 1).std(dim=0, unbiased=False).mean(),
            # Keep sample diversity separate from spatial/temporal variation.
            "target_sample_std": targets.std(dim=0, unbiased=False).mean().detach(),
            "prediction_sample_std": detached.std(dim=0, unbiased=False).mean(),
            "target_temporal_std": targets.reshape(len(images), time_steps, -1, targets.shape[-1])
            .std(dim=1, unbiased=False)
            .mean()
            .detach(),
            "prediction_temporal_std": detached.reshape(len(images), time_steps, -1, detached.shape[-1])
            .std(dim=1, unbiased=False)
            .mean(),
            "context_tokens": images.new_tensor(context_indices.numel()),
            "target_tokens": images.new_tensor(target_indices.numel()),
        }

    @torch.no_grad()
    def update_teacher(self, momentum: float):
        if not math.isfinite(momentum) or not 0 <= momentum <= 1:
            raise ValueError("Teacher momentum must be between 0 and 1")
        if self.target_encoder is None:
            return
        for teacher, student in zip(self.target_encoder.parameters(), self.context_encoder.parameters(), strict=True):
            teacher.lerp_(student, 1.0 - momentum)
        for teacher, student in zip(self.target_encoder.buffers(), self.context_encoder.buffers(), strict=True):
            teacher.copy_(student)

    @torch.no_grad()
    def encode(self, images: torch.Tensor, *, pool: bool = True, use_teacher: bool = True) -> torch.Tensor:
        encoder = self.target_encoder if use_teacher and self.target_encoder is not None else self.context_encoder
        tokens = encoder.forward_features(images)
        return tokens.mean(dim=1) if pool else tokens


def load_encoder(checkpoint: str | Path, device: str | torch.device = "cpu") -> ImageEncoder:
    """Load the EMA encoder, or the online SIGReg backbone, ready for inference.

    Checkpoints contain ``model_config`` and ``model`` (the full JEPA state
    dictionary). Only encoder weights are loaded; optimizer state is unused.
    Apply the training RGB resize and normalization before calling the encoder.
    """
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model_config = payload["model_config"]
    encoder_keys = (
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
    config = {key: model_config[key] for key in encoder_keys if key in model_config}
    encoder = ImageEncoder(**config)
    state = payload["model"]
    prefix = "context_encoder." if model_config.get("target_mode", "ema") == "sigreg" else "target_encoder."
    encoder.load_state_dict({key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)})
    return encoder.to(device).eval().requires_grad_(requires_grad=False)


class DualCameraForceJEPA(nn.Module):
    """Dual-camera V-JEPA with EMA/SIGReg targets and optional FEM supervision.

    Left and right internal gripper cameras share ``context_encoder`` (and
    ``target_encoder`` in EMA mode). Branch A performs masked spatiotemporal
    JEPA prediction across both camera views; Branch B supervises the online
    encoder on simulation samples with 11-D per-finger FEM labels at each
    tubelet's last sampled frame.
    """

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 192,
        depth: int = 12,
        num_heads: int = 3,
        predictor_depth: int = 4,
        predictor_dim: int = 192,
        mlp_ratio: float = 4.0,
        num_local_targets: int = 2,
        num_global_targets: int = 2,
        local_scale: tuple[float, float] = (0.05, 0.10),
        global_scale: tuple[float, float] = (0.15, 0.20),
        max_target_overlap: float = 0.25,
        input_mode: str = "single_frame",
        num_frames: int = 1,
        tubelet_size: int = 1,
        target_mode: str = "ema",
        sigreg_weight: float = 0.09,
        sigreg_knots: int = 17,
        sigreg_num_proj: int = 1024,
        fem_dim: int = 11,
        jepa_weight: float = 1.0,
        fem_weight: float = 1.0,
        jepa_loss_type: str = "mse",
        fem_loss_type: str = "smooth_l1",
        fem_pooling: str = "mean",
        fem_supervision: str = "all_tubelets",
    ) -> None:
        super().__init__()
        if target_mode not in {"ema", "sigreg"}:
            raise ValueError("target_mode must be ema or sigreg")
        if jepa_loss_type not in {"mse", "l1"}:
            raise ValueError("jepa_loss_type must be mse or l1")
        if fem_loss_type not in {"mse", "smooth_l1"}:
            raise ValueError("fem_loss_type must be mse or smooth_l1")
        if not math.isfinite(sigreg_weight) or sigreg_weight <= 0:
            raise ValueError("sigreg_weight must be finite and positive")
        if fem_dim < 1:
            raise ValueError("fem_dim must be positive")

        self.context_encoder = ImageEncoder(
            image_size, patch_size, embed_dim, depth, num_heads, mlp_ratio, input_mode, num_frames, tubelet_size
        )
        self.target_mode = target_mode
        self.sigreg_weight = sigreg_weight
        self.fem_dim = fem_dim
        self.jepa_weight = jepa_weight
        self.fem_weight = fem_weight
        self.jepa_loss_type = jepa_loss_type
        if fem_pooling not in {"mean", "attention"}:
            raise ValueError("fem_pooling must be mean or attention")
        if fem_supervision not in {"last_tubelet", "all_tubelets"}:
            raise ValueError("fem_supervision must be last_tubelet or all_tubelets")
        self.fem_loss_type = fem_loss_type
        self.fem_supervision = fem_supervision
        self.fem_attention = nn.Linear(embed_dim, 1, bias=False) if fem_pooling == "attention" else None
        if self.fem_attention is not None:
            nn.init.zeros_(self.fem_attention.weight)

        self.target_encoder = (
            copy.deepcopy(self.context_encoder).requires_grad_(requires_grad=False).eval()
            if target_mode == "ema"
            else None
        )
        if target_mode == "sigreg":
            self.target_projector = nn.Sequential(
                nn.Linear(embed_dim, embed_dim * 2),
                nn.BatchNorm1d(embed_dim * 2),
                nn.GELU(),
                nn.Linear(embed_dim * 2, embed_dim),
            )
            self.sigreg = SIGReg(sigreg_knots, sigreg_num_proj)

        self.context_projection = nn.Linear(embed_dim, predictor_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_dim))
        self.cam_embed = nn.Parameter(torch.zeros(2, 1, predictor_dim))
        nn.init.trunc_normal_(self.cam_embed, std=0.02)
        self.register_buffer(
            "predictor_pos_embed",
            _spatiotemporal_position_embedding(
                self.context_encoder.grid_size, self.context_encoder.temporal_size, predictor_dim
            ),
        )
        self.predictor = _transformer(predictor_dim, predictor_depth, num_heads, mlp_ratio)
        self.prediction_head = nn.Linear(predictor_dim, embed_dim)

        # Symmetric per-finger FEM head: takes [z_self, z_other] -> fem_dim.
        self.fem_head = nn.Sequential(
            nn.LayerNorm(2 * embed_dim),
            nn.Linear(2 * embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, fem_dim),
        )
        self.register_buffer("fem_mean", torch.zeros(fem_dim, dtype=torch.float32))
        self.register_buffer("fem_std", torch.ones(fem_dim, dtype=torch.float32))

        self.mask_config = {
            "num_local_targets": num_local_targets,
            "num_global_targets": num_global_targets,
            "local_scale": local_scale,
            "global_scale": global_scale,
            "max_target_overlap": max_target_overlap,
        }
        self.model_config = {
            "model_type": "dual_fem_jepa",
            **self.context_encoder.config,
            "predictor_depth": predictor_depth,
            "predictor_dim": predictor_dim,
            **self.mask_config,
            "target_mode": target_mode,
            "sigreg_weight": sigreg_weight,
            "sigreg_knots": sigreg_knots,
            "sigreg_num_proj": sigreg_num_proj,
            "fem_dim": fem_dim,
            "jepa_weight": jepa_weight,
            "fem_weight": fem_weight,
            "jepa_loss_type": jepa_loss_type,
            "fem_loss_type": fem_loss_type,
            **({"fem_pooling": fem_pooling} if fem_pooling != "mean" else {}),
            **({"fem_supervision": fem_supervision} if fem_supervision != "all_tubelets" else {}),
        }

    def pool_fem_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = tokens.unflatten(1, (self.context_encoder.temporal_size, -1))
        if self.fem_attention is None:
            return tokens.mean(dim=2)
        weights = self.fem_attention(tokens).float().softmax(dim=2).to(tokens.dtype)
        return (weights * tokens).sum(dim=2)

    def set_fem_stats(self, mean: torch.Tensor | list[float], std: torch.Tensor | list[float]) -> None:
        mean_t = torch.as_tensor(mean, dtype=torch.float32, device=self.fem_mean.device)
        std_t = torch.as_tensor(std, dtype=torch.float32, device=self.fem_std.device).clamp_min(1e-6)
        if mean_t.shape != (self.fem_dim,) or std_t.shape != (self.fem_dim,):
            raise ValueError(f"Expected FEM stats shape ({self.fem_dim},), got {mean_t.shape} and {std_t.shape}")
        self.fem_mean.copy_(mean_t)
        self.fem_std.copy_(std_t)

    def train(self, mode: bool = True):  # noqa: FBT001, FBT002
        super().train(mode)
        if self.target_encoder is not None:
            self.target_encoder.eval()
        return self

    def sample_masks(self, generator: torch.Generator | None = None) -> JEPAMasks:
        masks = sample_masks(self.context_encoder.grid_size, generator=generator, **self.mask_config)
        offsets = torch.arange(self.context_encoder.temporal_size) * self.context_encoder.grid_size**2

        def expand(indices):
            return (offsets[:, None] + indices[None]).flatten()

        return JEPAMasks(expand(masks.context), tuple(expand(target) for target in masks.targets))

    def forward(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        fem_label: torch.Tensor | None = None,
        has_fem: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        if left.shape != right.shape:
            raise ValueError(f"Left and right camera shapes must match, got {left.shape} and {right.shape}")
        batch_size = left.shape[0]
        both = torch.cat((left, right), dim=0)

        masks = self.sample_masks(generator)
        context_indices = masks.context.to(left.device)
        target_indices = torch.unique(torch.cat(masks.targets)).to(left.device)

        if self.target_mode == "ema":
            with torch.no_grad():
                targets = self.target_encoder.forward_features(both).index_select(1, target_indices)
                targets = functional.layer_norm(targets.float(), (targets.shape[-1],))
            regularization = left.new_zeros((), dtype=torch.float32)
        else:
            full = self.context_encoder.forward_features(both)
            full = self.target_projector(full.flatten(0, 1)).reshape_as(full).float()
            targets = full.index_select(1, target_indices)
            populations = full.reshape(len(both), self.context_encoder.temporal_size, -1, full.shape[-1]).mean(2)
            regularization = self.sigreg(populations.transpose(0, 1), generator=generator)

        ctx_both = self.context_projection(self.context_encoder.forward_features(both, context_indices))
        ctx_left, ctx_right = ctx_both.chunk(2, dim=0)
        position = self.predictor_pos_embed.to(dtype=ctx_left.dtype)
        ctx_pos = position.index_select(1, context_indices)
        tgt_pos = position.index_select(1, target_indices)
        cam_l = self.cam_embed[0:1].to(dtype=ctx_left.dtype)
        cam_r = self.cam_embed[1:2].to(dtype=ctx_left.dtype)

        ctx_left = ctx_left + ctx_pos + cam_l
        ctx_right = ctx_right + ctx_pos + cam_r
        tgt_left = (self.mask_token.to(dtype=ctx_left.dtype) + tgt_pos + cam_l).expand(batch_size, -1, -1)
        tgt_right = (self.mask_token.to(dtype=ctx_left.dtype) + tgt_pos + cam_r).expand(batch_size, -1, -1)

        n_ctx = ctx_left.shape[1] + ctx_right.shape[1]
        seq = torch.cat((ctx_left, ctx_right, tgt_left, tgt_right), dim=1)
        pred_tokens = self.predictor(seq)[:, n_ctx:]
        pred_left, pred_right = pred_tokens.chunk(2, dim=1)
        predictions = self.prediction_head(torch.cat((pred_left, pred_right), dim=0))

        if self.jepa_loss_type == "l1":
            prediction_loss = functional.l1_loss(predictions.float(), targets)
        else:
            prediction_loss = functional.mse_loss(predictions.float(), targets)

        # Branch B: FEM supervision per tubelet on unmasked online features.
        time_steps = self.context_encoder.temporal_size
        fem_loss = left.new_zeros((), dtype=torch.float32)
        fem_mae = left.new_zeros((), dtype=torch.float32)
        fem_valid_fraction = left.new_zeros((), dtype=torch.float32)
        if fem_label is not None and has_fem is not None:
            expected_shape = (batch_size, time_steps, 2, self.fem_dim)
            if fem_label.shape != expected_shape:
                raise ValueError(f"Expected FEM labels shaped {expected_shape}, got {tuple(fem_label.shape)}")
            valid = has_fem.bool()
            fem_valid_fraction = valid.float().mean().detach()
            if valid.any():
                z_left = self.pool_fem_tokens(self.context_encoder.forward_features(left[valid]))
                z_right = self.pool_fem_tokens(self.context_encoder.forward_features(right[valid]))
                pred_fem_left = self.fem_head(torch.cat((z_left, z_right), dim=-1))
                pred_fem_right = self.fem_head(torch.cat((z_right, z_left), dim=-1))
                pred_fem = torch.stack((pred_fem_left, pred_fem_right), dim=2).float()
                target_fem = (fem_label[valid].float() - self.fem_mean) / self.fem_std.clamp_min(1e-6)
                if self.fem_supervision == "last_tubelet":
                    pred_fem, target_fem = pred_fem[:, -1:], target_fem[:, -1:]
                if self.fem_loss_type == "mse":
                    fem_loss = functional.mse_loss(pred_fem, target_fem)
                else:
                    fem_loss = functional.smooth_l1_loss(pred_fem, target_fem)
                fem_mae = functional.l1_loss(pred_fem.detach(), target_fem)

        jepa_loss = prediction_loss + self.sigreg_weight * regularization
        total_loss = self.jepa_weight * jepa_loss + self.fem_weight * fem_loss
        detached = predictions.detach().float()
        return {
            "loss": total_loss,
            "prediction_loss": prediction_loss,
            "sigreg_loss": regularization.detach(),
            "fem_loss": fem_loss,
            "fem_mae_norm": fem_mae,
            "fem_valid_fraction": fem_valid_fraction,
            "target_std": targets.flatten(0, 1).std(dim=0, unbiased=False).mean().detach(),
            "prediction_std": detached.flatten(0, 1).std(dim=0, unbiased=False).mean(),
            "target_sample_std": targets.std(dim=0, unbiased=False).mean().detach(),
            "prediction_sample_std": detached.std(dim=0, unbiased=False).mean(),
            "target_temporal_std": targets.reshape(len(both), time_steps, -1, targets.shape[-1])
            .std(dim=1, unbiased=False)
            .mean()
            .detach(),
            "prediction_temporal_std": detached.reshape(len(both), time_steps, -1, detached.shape[-1])
            .std(dim=1, unbiased=False)
            .mean(),
            "context_tokens": left.new_tensor(context_indices.numel()),
            "target_tokens": left.new_tensor(target_indices.numel()),
        }

    @torch.no_grad()
    def update_teacher(self, momentum: float) -> None:
        if not math.isfinite(momentum) or not 0 <= momentum <= 1:
            raise ValueError("Teacher momentum must be between 0 and 1")
        if self.target_encoder is None:
            return
        for teacher, student in zip(self.target_encoder.parameters(), self.context_encoder.parameters(), strict=True):
            teacher.lerp_(student, 1.0 - momentum)
        for teacher, student in zip(self.target_encoder.buffers(), self.context_encoder.buffers(), strict=True):
            teacher.copy_(student)

    @torch.no_grad()
    def encode(
        self, left: torch.Tensor, right: torch.Tensor, *, pool: bool = True, use_teacher: bool = True
    ) -> torch.Tensor:
        """Encode paired left/right camera clips into a joint [B, 2, D] or [B, 2, N, D] tensor."""
        encoder = self.target_encoder if use_teacher and self.target_encoder is not None else self.context_encoder
        both = torch.cat((left, right), dim=0)
        tokens = encoder.forward_features(both)
        if pool:
            tokens = tokens.mean(dim=1)
        z_left, z_right = tokens.chunk(2, dim=0)
        return torch.stack((z_left, z_right), dim=1)
