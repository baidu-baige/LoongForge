# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Frozen VAP input processing. Video and history use different temporal windows."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from loongforge.models.embodied.input_masks import require_all

from ...diffusion.schedule import RectifiedFlow
from ...diffusion.timesteps import UniformShift
from ...geometry import Phase
from ...heads import HiddenStateRef
from ...losses import StagedMean, WeightedSampleMaskedMean
from ...spec.batch_inputs import BatchInputs, DeclaresBatchInputs
from ...streams.conditions import ConditionSpec
from ...streams.source_cache import SourceCache
from ...streams.sources import ActionChunk, BatchSource, SourceContext
from .config import MEMORY_TOKENS_PER_SLOT, VAP_VIEWS, PtfConfig, WallWm20VapConfig, validate_vap_geometry
from .noising import ACTION_REDUCER, CHUNK_AXIS, CHUNK_RNG, PairedLossStages, PairedNoising, Role

if TYPE_CHECKING:
    from ...geometry import LabelView, TokenLayout
    from ...spec.world import WorldModelSpec

__all__ = ["PairedActions", "PairedVisibility", "PrefixAttentionMasks", "PromptFeatures", "QwenTextCache",
           "VideoWindows", "validate_vap_spec"]


class QwenTextCache:
    """Validated CPU features keyed by the exact rendered prompt, including EOS."""

    def __init__(self, path: str, config: WallWm20VapConfig) -> None:
        raw = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
        if not isinstance(raw, dict) or raw.get("format") != "vap.qwen35.raw_text.v1":
            raise ValueError("Expected a vap.qwen35.raw_text.v1 cache")
        meta = raw["metadata"]
        self.features: Mapping[str, Tensor] = raw["features"]
        self.lengths: Mapping[str, int] = raw["lengths"]
        cache_length = config.tokenizer_max_len
        self.capacity = config.text_capacity
        shape = (1, cache_length, config.text_feature_hidden_dim)
        if (meta.get("seq_len"), meta.get("hidden_dim")) != shape[1:]:
            raise ValueError("Cached sequence length or Qwen width differs from the model configuration")
        if meta.get("model_type") not in ("qwen3_5", "qwen3_5_text") or meta.get("recipe") not in (
            "plain_text_eos_last_hidden_v1", "plain_text_head_truncate_eos_last_hidden_v1",
        ):
            raise ValueError("Unsupported Qwen3.5 cache recipe")
        if not self.features or self.features.keys() != self.lengths.keys():
            raise ValueError("Cache must have a length for every prompt")
        # Upstream hashes metadata and raw bytes, independent of torch serialization.
        digest = hashlib.sha256(json.dumps(meta, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())
        for prompt in sorted(self.features):
            t, length = self.features[prompt], self.lengths[prompt]
            if not isinstance(prompt, str) or type(length) is not int or not 0 < length <= cache_length:
                raise ValueError("Invalid cache prompt or length")
            if not isinstance(t, Tensor) or t.dtype != torch.bfloat16 or t.shape != shape:
                raise ValueError(f"Expected BF16 text features with shape {shape}")
            if not t.isfinite().all() or t[:, length:].count_nonzero():
                raise ValueError("Nonfinite Qwen features or nonzero cache padding")
            key = json.dumps([prompt, length], ensure_ascii=False).encode()
            digest.update(len(key).to_bytes(8, "little"))
            digest.update(key)
            digest.update(t.contiguous().view(torch.uint8).numpy().tobytes())
        if raw.get("cache_id") != digest.hexdigest() or raw["cache_id"] != config.text_feature_cache_id:
            raise ValueError("Qwen cache checksum differs from the file or configured text_feature_cache_id")

    def prompt_length(self, prompt: str) -> int:
        """Check only prompts used by this recipe, before sending features to the device."""
        if prompt not in self.lengths:
            raise ValueError(f"Qwen cache miss for {prompt!r}")
        length = self.lengths[prompt]
        if length > self.capacity:
            raise ValueError(f"Qwen prompt needs {length} tokens, exceeding text_capacity={self.capacity}: {prompt!r}")
        return length

    def lookup(self, prompts: Sequence[str]) -> tuple[Tensor, Tensor]:
        """Construct validity from lengths, including any valid all-zero embeddings."""
        if isinstance(prompts, str) or not prompts:
            raise ValueError("Expected a nonempty batch of prompts")
        lengths = torch.tensor([self.prompt_length(p) for p in prompts], device="cpu")
        # Only padding beyond the validated prefix can be discarded. EOS counts as a valid token.
        features = torch.cat([self.features[p][:, :self.capacity] for p in prompts])
        return features, torch.arange(self.capacity, device="cpu")[None] < lengths[:, None]


@dataclass(frozen=True)
class PairedVisibility:
    """Keep the robust prefix visible only to its conditioning branch and noisy A1."""

    robust_a0: bool

    def __call__(self, q: LabelView, k: LabelView) -> Tensor:
        qr, kr = q.get("ptf_role"), k.get("ptf_role")
        qs, ks = q.get("stage"), k.get("stage")
        clean = (kr == Role.CLEAN) & (
            ((qr == Role.CLEAN) & (ks <= qs)) | ((qr == Role.NOISY) & (ks < qs)))
        noisy = (qr == Role.NOISY) & (kr == Role.NOISY) & (qs == ks)
        if self.robust_a0:
            a1 = (qr == Role.NOISY) & (qs == 2)
            clean = (clean & ~(a1 & (ks == 0))) | ((a1 | (qr == Role.ROBUST)) & (kr == Role.ROBUST))
        return (kr == Role.CONDITION) | clean | noisy


@dataclass(frozen=True)
class PrefixAttentionMasks:
    """Expand text and retained memory slots into the physical token order."""

    text_capacity: int
    memory_slots: int

    def __call__(self, batch: Mapping[str, Any], spec: WorldModelSpec, layout: TokenLayout,
                 clean_streams: Mapping[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        capacity = self.text_capacity
        text = batch["text_valid"][:, :capacity]
        keys = F.pad(text, (0, layout.total - text.size(1)), value=True)
        keys[:, text.size(1):capacity] = False
        slots = self.memory_slots
        if slots:
            memory = keys[:, capacity:capacity + slots * MEMORY_TOKENS_PER_SLOT]
            memory.unflatten(1, (slots, -1)).copy_(batch["memory_valid"].unsqueeze(-1))
        return keys, {"video_text": keys[:, :layout.range_of("video_text").stop]}


@dataclass(frozen=True)
class PromptFeatures(SourceCache):
    """Read supplied features first, then an online text encoder or a bound CPU cache."""

    cache: QwenTextCache | None = None

    def bind(self, config: WallWm20VapConfig) -> PromptFeatures:
        path = config.text_feature_cache_path
        return PromptFeatures(QwenTextCache(path, config)) if path else self

    def fill(self, sample: Mapping[str, Any], *, condition: ConditionSpec, encoder: nn.Module | None,
             batch_size: int, device: torch.device, dtype: torch.dtype) -> Mapping[str, Any]:
        key, mask = condition.source_key, condition.mask_key
        if key in sample:
            if sample.get(mask) is None:
                raise KeyError(f"{mask} is required with {key}")
            _check_binary(sample[mask], mask)
            return sample
        if encoder is not None:
            text, valid = encoder(sample["prompt"])
        elif self.cache is not None:
            text, valid = self.cache.lookup(sample["prompt"])
        else:
            raise ValueError(f"VAP needs {key} and {mask}, a Qwen3.5 cache or an online encoder")
        return {**sample, key: text, mask: valid}


def _check_binary(value: Tensor, key: str) -> None:
    if value.dtype != torch.bool:
        if value.is_complex():
            raise ValueError(f"{key} must be boolean or binary")
        require_all((value == 0) | (value == 1), f"{key} must be boolean or binary")


def _check_integral(value: Tensor, key: str) -> None:
    if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
        raise ValueError(f"{key} must contain integers")


_ACTIONS = ActionChunk()


@dataclass(frozen=True)
class PairedActions(BatchSource, DeclaresBatchInputs):
    """Keep recipe weights in FP32 even if the model casts its parameters."""

    dimension_weights: tuple[float, ...] = ()

    @property
    def batch_inputs(self) -> BatchInputs:
        return (("action_dof_mask", torch.bool),)

    def __call__(self, ctx: SourceContext) -> Tensor | Mapping[str, Tensor]:
        _check_binary(ctx.require("action_dof_mask"), "action_dof_mask")
        action = _ACTIONS(ctx)
        if not self.dimension_weights:
            return action
        weights = torch.tensor(self.dimension_weights, dtype=torch.float32, device=ctx.device)
        return {ctx.key: action, "action_loss_dimension_weights": weights}


def _pixels(frames: Tensor) -> Tensor:
    """Match the reference auto range for RGB bytes and floating-point observations."""
    if frames.dtype != torch.uint8 and not frames.is_floating_point():
        raise ValueError("VAP expects uint8 or floating RGB frames")
    pixels = frames.float()
    if frames.is_floating_point():
        low, high = torch.aminmax(pixels)
        require_all((low >= 0) & (high <= 255), "Expected finite RGB pixels in [0, 1] or [0, 255]")
    else:
        high = frames.amax()
    scale = torch.where(high <= 1, 2.0, 2.0 / 255.0)
    return (pixels * scale - 1).to(torch.bfloat16)


@dataclass(frozen=True)
class VideoWindows(BatchSource, DeclaresBatchInputs):
    """Encode complete camera windows and independent one-frame histories with the same VAE."""

    memory_slots: int = 0

    @property
    def batch_inputs(self) -> BatchInputs:
        keys = (("video_camera_ids", torch.long),)
        if not self.memory_slots:
            return keys
        return keys + (("memory_valid", torch.bool), ("memory_age_steps", torch.long), ("memory_latents", None))

    @property
    def requires_tower(self) -> bool:
        return True

    def __call__(self, ctx: SourceContext) -> Tensor | Mapping[str, Tensor]:
        _check_integral(ctx.require("video_camera_ids"), "video_camera_ids")
        grid = ctx.geometry
        video = ctx.require().to(ctx.device)
        if video.shape[1:] != (VAP_VIEWS, 3, grid.num_frames, grid.frame_height, grid.frame_width):
            raise ValueError("Expected video [B, views, 3, frames, height, width] matching VAP geometry")
        latents = ctx.run_tower(_pixels(video.flatten(0, 1)))
        if latents.shape != (video.shape[0] * VAP_VIEWS, grid.latent_channels, *grid.latent_grid):
            raise ValueError("VAP VAE output does not match the single-view latent grid")
        latents = latents.unflatten(0, (video.shape[0], VAP_VIEWS))
        if not self.memory_slots:
            return latents
        return {ctx.key: latents, "memory_latents": _memory(ctx, self.memory_slots)}


def _memory(ctx: SourceContext, slots: int) -> Tensor:
    grid = ctx.geometry
    _check_integral(ctx.require("memory_age_steps"), "memory_age_steps")
    valid = ctx.require("memory_valid")
    _check_binary(valid, "memory_valid")
    valid = valid.bool()
    pixels = ctx.require("memory_video").to(ctx.device)
    size = valid.shape[0]
    if valid.shape != (size, slots) or valid.dtype != torch.bool:
        raise ValueError("Expected boolean memory_valid [B, slots]")
    require_all(valid[:, 0], "Expected memory_valid with the episode anchor present")
    if pixels.shape != (size, 1, 3, slots, grid.frame_height, grid.frame_width):
        raise ValueError("Expected memory_video [B, 1, 3, slots, height, width] for view1")
    # Determine the compact length on the host. Index the two axes separately
    # to avoid a contiguous copy of the entire transposed video bank.
    indices = valid.flatten().nonzero(as_tuple=True)[0].to(device=pixels.device, non_blocking=True)
    observations = pixels[:, 0].transpose(1, 2)[indices // slots, indices % slots]
    encoded = ctx.run_tower(_pixels(observations.unsqueeze(2)))
    if encoded.shape != (len(observations), grid.latent_channels, 1, *grid.latent_grid[1:]):
        raise ValueError("The memory VAE must preserve a one-frame window")
    bank = encoded.new_zeros((size, slots, grid.latent_channels, *grid.latent_grid[1:]))
    bank.flatten(0, 1).index_copy_(0, indices, encoded.squeeze(2))
    return bank.transpose(1, 2).unsqueeze(1)


def validate_vap_spec(spec: WorldModelSpec) -> None:
    """Check the resolved components before creating modules or loading weights."""
    if len(spec.losses) != 2 or {term.head for term in spec.losses} != {"action_flow", "video_flow"}:
        raise ValueError("VAP requires one flow loss on each head")
    if spec.diffusion is None or spec.diffusion.timestep_streams != ("video_text", "action"):
        raise ValueError("VAP requires diffusion timesteps for both video_text and action")
    policy = spec.diffusion.joint_noising
    if not isinstance(policy, PairedNoising):
        raise ValueError("VAP requires joint noising")
    layout = spec.layout_transform
    if layout is None or not isinstance(layout, type(policy.layout)):
        raise ValueError("VAP requires the paired layout transform")
    validate_vap_geometry(spec.geometry, layout.memory_slots)
    if (not isinstance(spec.staged_loss, StagedMean)
            or not isinstance(spec.staged_loss.split, PairedLossStages)
            or spec.staged_loss.split.scale != policy.ptf.ar_loss_scale):
        raise ValueError("VAP requires paired loss stages with the configured scale")
    _validate_paired_topology(spec, policy.ptf)
    _validate_paired_schedule(spec)
    windows = spec.stream("video_text").source
    if isinstance(windows, VideoWindows) and windows.memory_slots != layout.memory_slots:
        raise ValueError("Video source memory slots must match the paired layout")
    if spec.condition("text").token_capacity != layout.text_capacity:
        raise ValueError("Text token_capacity must match the paired layout")
    if policy.layout != layout:
        raise ValueError("Joint noising must match the paired layout")
    masks = spec.attention_masks
    if isinstance(masks, PrefixAttentionMasks) and (
            masks.text_capacity != layout.text_capacity or masks.memory_slots != layout.memory_slots):
        raise ValueError("Prefix attention masks must match the paired layout")
    _validate_flow_losses(spec)


def _validate_paired_topology(spec: WorldModelSpec, ptf: PtfConfig) -> None:
    # Layer execution and optimizer grouping pair the two local blocks at each joint layer.
    if len(spec.attention_groups) != 1 or any(
            s.num_layers != spec.attention_groups[0].num_layers for s in spec.streams):
        raise ValueError("VAP requires one-to-one participation in every joint layer")
    layout = spec.layout_transform
    robust_a0 = layout.robust_a0
    if spec.attention_masks is None:
        raise ValueError("VAP requires attention_masks for text and memory validity")
    if robust_a0 and not (
            ptf.action_prefix_noise_probability or ptf.action_prefix_embedding_dropout_rate):
        raise ValueError("robust_a0 requires prefix noise or embedding dropout")
    if ptf.memory_history_dropout_probability and layout.memory_slots < 2:
        raise ValueError("History dropout requires a history slot after the anchor")
    if spec.stream("video_text").batch_key != "video" or spec.stream("action").batch_key != "action":
        raise ValueError("VAP requires the video and action batch keys")
    if (len(spec.conditions) != 1 or spec.conditions[0].name != "text" or not spec.conditions[0].enabled
            or spec.conditions[0].source_key != "text_hidden" or spec.conditions[0].mask_key != "text_valid"):
        raise ValueError("VAP requires the text condition from text_hidden and text_valid")
    if (spec.head("video_flow").output_width != math.prod(spec.geometry.patch_size) * spec.geometry.latent_channels
            or spec.head("action_flow").output_width != spec.geometry.action_dim):
        raise ValueError("VAP head output widths must match the video patch and action dimensions")
    if (spec.head("video_flow").source != HiddenStateRef("video_text", phase=Phase.FUTURE)
            or spec.head("action_flow").source != HiddenStateRef("action")):
        raise ValueError("VAP heads must select noisy video and the complete physical action sequence")


def _validate_paired_schedule(spec: WorldModelSpec) -> None:
    if not isinstance(spec.diffusion.schedule, RectifiedFlow):
        raise ValueError("VAP requires a RectifiedFlow schedule")
    expected = PairedVisibility(spec.layout_transform.robust_a0)
    for name, sampler in spec.diffusion.timesteps:
        visibility = spec.visibility_of(name)
        if visibility is None or visibility.predicate != expected:
            raise ValueError(f"VAP visibility for {name} must match the paired layout")
        if sampler.broadcast != CHUNK_AXIS or sampler.rng != CHUNK_RNG:
            raise ValueError(f"VAP diffusion.{name} requires paired chunk timesteps and FP32 t_first draws")
        if not isinstance(sampler.distribution, UniformShift) or not math.isfinite(sampler.distribution.shift):
            raise ValueError(f"VAP diffusion.{name} requires a finite uniform shift")


def _validate_flow_losses(spec: WorldModelSpec) -> None:
    source = spec.stream("action").source
    action, = spec.losses_of(head="action_flow")
    for term in spec.losses:
        if (term.head == "action_flow" and isinstance(term.reducer, WeightedSampleMaskedMean)
                and term.reducer != ACTION_REDUCER):
            raise ValueError(f"VAP action loss requires dim_weight_key={ACTION_REDUCER.dim_weight_key!r}")
        if not math.isfinite(term.weight):
            raise ValueError(f"VAP loss {term.name} requires a finite weight")
        if (term.gate is not None or term.weight_of is not None or not term.uses_stream_target
                or spec.effective_loss_mask(term) is not None):
            raise ValueError("VAP only supports raw flow targets and the paired action DOF mask")
    if isinstance(source, PairedActions) and source.dimension_weights and action.reducer != ACTION_REDUCER:
        raise ValueError("VAP action loss must consume the configured action dimension weights")
