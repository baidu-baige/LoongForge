# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Joint DiT streams for paired video windows and chunked actions.

The video input packs memory, a shared initial frame, a full reference
window of future frames and its noisy counterpart. The text prefix has
separate attention projections and shares the video FFN.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

import torch
from einops import rearrange
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from ...geometry import GeometrySpec
from ...geometry.layout import TokenLayout
from ..conditions import ConditionBus, InjectionKind
from ..spec import DEFAULT_WAN_SLOTS, StreamSpec
from ..state import QKV, StreamState
from .wan_dit import NormFactory, WanSplitDiTBlock, rope_freqs_4d, sinusoidal_embedding
from .wan_streams import build_time_layers

if TYPE_CHECKING:
    from ...spec.world import WorldModelSpec

__all__ = ["ChunkedActionStream", "PairedConditions", "PairedModality", "PairedVideoTextStream", "video_prefix_lengths"]


class PairedModality(IntEnum):
    """Sources in physical storage order."""

    TEXT = 0
    MEMORY = 1
    VIDEO = 2
    ACTION = 3


def video_prefix_lengths(layout: TokenLayout, stream: str) -> tuple[int, int]:
    """Return the sizes of the leading text and pooled memory segments."""
    span = layout.range_of(stream)
    ids = layout.labels_of("modality")[span.start:span.stop]
    text = int((ids == PairedModality.TEXT).sum())
    memory = int((ids == PairedModality.MEMORY).sum())
    if (not text or not (ids[:text] == PairedModality.TEXT).all()
            or not (ids[text:text + memory] == PairedModality.MEMORY).all()
            or not (ids[text + memory:] == PairedModality.VIDEO).all()):
        raise ValueError(f"{stream!r} expects a text prefix, optional memory, then video tokens")
    return text, memory


@dataclass(kw_only=True)
class PairedConditions(ConditionBus):
    """Per-batch camera IDs, memory ages and an optional action embedding scale.

    The prefix range is local to the action segment and uses a half-open interval.
    """

    camera_ids: Tensor
    memory_age: Tensor | None
    prefix_scale: Tensor | None
    prefix_range: tuple[int, int]


class _TimeConditioner(nn.Module):
    """One invocation per stream, including the shared zero-time text slot."""

    def __init__(self, spec: StreamSpec) -> None:
        super().__init__()
        self.frequency_dim = spec.timestep_embed_width
        self.slot_count = spec.modulation_slots.width
        self.time_embedding, self.time_projection = build_time_layers(spec)

    def forward(self, times: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        phase = sinusoidal_embedding(self.frequency_dim, times.float().flatten())
        embedding = self.time_embedding(phase.view(*times.shape, -1).to(dtype))
        return embedding, self.time_projection(embedding).unflatten(-1, (self.slot_count, -1))


class _PairedStream(nn.Module):
    def __init__(self, spec: StreamSpec, geometry: GeometrySpec, layout: TokenLayout,
                 axes: tuple[int, ...], qk_norm_cls: NormFactory, text_length: int = 0) -> None:
        super().__init__()
        # The two callable halves consume contiguous groups in the Wan slot order.
        if spec.modulation_slots.names != DEFAULT_WAN_SLOTS.names:
            raise ValueError(f"Paired stream {spec.name!r} requires modulation slots {DEFAULT_WAN_SLOTS.names}")
        if not spec.needs_timestep or spec.cross_kv_slots or spec.token_timestep is not None:
            raise ValueError("Paired streams expect pre-expanded timesteps and no cross-attention slots")
        if len(axes) != 4 or sum(axes) != spec.head_dim:
            raise ValueError("Paired streams require four RoPE axes spanning the head width")
        self.name = spec.name
        self.geometry = geometry
        self._layout = layout
        self.axes = tuple(axes)
        self.blocks = nn.ModuleList(WanSplitDiTBlock(spec, text_length, qk_norm_cls) for _ in range(spec.num_layers))
        self.time = _TimeConditioner(spec)

    def _reset_positions(self, device: torch.device) -> None:
        """Materialize this stream's coordinates from the shared static layout."""
        raise NotImplementedError

    def _apply(self, fn, recurse=True):
        # to_empty discards nonpersistent buffers even on the same device.
        previous = self.positions
        super()._apply(fn, recurse=recurse)
        if self.positions is not previous and not self.positions.is_meta:
            self._reset_positions(self.positions.device)
        return self

    def input_modules(self) -> tuple[nn.Module, ...]:
        """List the callable input modules in sharding order before the joint layers."""
        return self.time.time_embedding, self.time.time_projection

    def pre_attn(self, state: StreamState, *, local_layer_id: int) -> QKV:
        block = self.blocks[local_layer_id]
        slots = state.modulation[:, :, :2] + block.modulation[:, None, :2].to(state.hidden)
        # Keep tensor arguments and outputs visible to sharding hooks at both module boundaries.
        return QKV(*block.pre_attn_module(state.hidden, slots, state.extras["rope"]))

    def post_attn(self, state: StreamState, attn_out: Tensor, *, local_layer_id: int) -> StreamState:
        block = self.blocks[local_layer_id]
        slots = state.modulation[:, :, 2:] + block.modulation[:, None, 2:].to(state.hidden)
        return state.replace_hidden(block.post_attn_module(state.hidden, attn_out, slots))

    def finalize(self, state: StreamState) -> StreamState:
        return state


class _IdentityEmbedding(nn.Module):
    def __init__(self, width: int, camera_id_vocab_size: int = 0) -> None:
        super().__init__()
        self.modality = nn.Parameter(torch.zeros(1, 1, width))
        self.camera = nn.Embedding(camera_id_vocab_size, width) if camera_id_vocab_size else None
        if self.camera is not None:
            nn.init.zeros_(self.camera.weight)

    def forward(self, x: Tensor, cameras: Tensor | None = None) -> Tensor:
        if self.camera is not None:
            x = x + self.camera(cameras)
        return x + self.modality.to(x)


class _TextProjector(nn.Module):
    def __init__(self, input_width: int, width: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(input_width, eps=1e-6)
        self.proj = nn.Sequential(nn.Linear(input_width, width), nn.SiLU(), nn.Linear(width, width))
        self.modality = nn.Parameter(torch.zeros(1, 1, width))

    def forward(self, x: Tensor, valid: Tensor) -> Tensor:
        invalid = ~valid.unsqueeze(-1)
        projected = self.proj(self.norm(x.masked_fill(invalid, 0)))
        return (projected + self.modality.to(projected)).masked_fill(invalid, 0)


class ChunkedActionStream(_PairedStream):
    """Use the same local time coordinates for every copy of a chunk."""

    def __init__(self, *, spec: StreamSpec, geometry: GeometrySpec, world: WorldModelSpec,
                 axes: tuple[int, ...], qk_norm_cls: NormFactory) -> None:
        super().__init__(spec, geometry, world.build_layout(), axes, qk_norm_cls)
        width = spec.residual_width
        self.action_encoder = nn.Sequential(nn.Linear(geometry.action_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.action_identity = _IdentityEmbedding(width)
        self._reset_positions(self.action_identity.modality.device)

    def input_modules(self) -> tuple[nn.Module, ...]:
        return self.action_encoder, self.action_identity, *super().input_modules()

    def _reset_positions(self, device: torch.device) -> None:
        steps = self.geometry.action_video_freq_ratio
        span = self._layout.range_of(self.name)
        chunks = self._layout.labels_of("chunk")[span.start:span.stop]
        tau = torch.arange(len(chunks), device=chunks.device) % steps + 1
        zeros = torch.zeros_like(tau)
        positions = torch.stack((chunks * steps, tau, zeros, zeros), dim=-1)
        self.register_buffer("positions", positions.to(device), persistent=False)

    def prepare(self, x: Tensor, *, timestep: Tensor | None = None,
                conditions: ConditionBus | None = None) -> StreamState:
        if timestep is None or timestep.shape != x.shape[:2]:
            raise ValueError(f"{self.name!r} requires one timestep per action token")
        hidden = self.action_identity(self.action_encoder(x))
        if isinstance(conditions, PairedConditions) and conditions.prefix_scale is not None:
            start, stop = conditions.prefix_range
            if not 0 <= start < stop <= hidden.shape[1]:
                raise ValueError(f"Invalid action prefix range {(start, stop)} for {hidden.shape[1]} tokens")
            scale = conditions.prefix_scale.to(hidden)
            prefix = hidden[:, start:stop] * scale
            hidden = torch.cat((hidden[:, :start], prefix, hidden[:, stop:]), dim=1)
        embedding, modulation = self.time(timestep, hidden.dtype)
        rope = rope_freqs_4d(self.positions[None].expand(x.shape[0], -1, -1), self.axes)
        return StreamState(self.name, hidden, modulation, {"t_embed": embedding, "rope": rope})


class PairedVideoTextStream(_PairedStream):
    """Encode the current, clean, noisy and memory frames in one Conv3d call."""

    def __init__(self, *, spec: StreamSpec, geometry: GeometrySpec, world: WorldModelSpec,
                 axes: tuple[int, ...], qk_norm_cls: NormFactory, text_slot: str,
                 camera_vocab_size: int, memory_grid: tuple[int, int]) -> None:
        layout = world.build_layout()
        text_length, memory_tokens = video_prefix_lengths(layout, spec.name)
        text = world.condition(text_slot)
        if (text.kind != InjectionKind.CONCAT_TOKENS or spec.name not in text.targets or not text.enabled
                or not text.require_mask or text.width is None):
            raise ValueError(f"{text_slot!r} must provide masked text tokens for {spec.name!r}")
        if len(memory_grid) != 2 or any(type(n) is not int or n <= 0 for n in memory_grid):
            raise ValueError("Expected two positive memory grid dimensions")
        memory_slots, remainder = divmod(memory_tokens, math.prod(memory_grid))
        if remainder:
            raise ValueError("Each memory slot must occupy a full pooled grid")
        if not geometry.num_chunks or geometry.patch_size[0] != 1:
            raise ValueError("Paired windows require action chunks and unit temporal patches")
        frames_per_chunk, extra = divmod(geometry.window_latent_frames - 1, geometry.num_chunks)
        if extra or not frames_per_chunk or geometry.action_video_freq_ratio % frames_per_chunk:
            raise ValueError("Expected equal future chunks and whole control steps per latent frame")
        super().__init__(spec, geometry, layout, axes, qk_norm_cls, text_length)
        self.text_slot = text_slot
        self.text_capacity = text_length
        self.memory_grid = tuple(memory_grid)
        self.memory_tokens = memory_tokens
        self.memory_slots = memory_slots
        self.frames_per_chunk = frames_per_chunk
        width = spec.residual_width
        self.video_patch_embedding = nn.Conv3d(geometry.latent_channels, width, geometry.patch_size,
                                               stride=geometry.patch_size)
        self.video_identity = _IdentityEmbedding(width, camera_id_vocab_size=camera_vocab_size)
        self.text_input_projector = _TextProjector(text.width, width)
        self._reset_positions(self.video_patch_embedding.weight.device)

    def input_modules(self) -> tuple[nn.Module, ...]:
        return self.video_patch_embedding, self.video_identity, self.text_input_projector, *super().input_modules()

    def _reset_positions(self, device: torch.device) -> None:
        labels = self._layout
        geometry = self.geometry
        span = labels.range_of(self.name)
        region = slice(span.start, span.stop)
        frame = labels.labels_of("frame")[region]
        f = self.frames_per_chunk
        chunk = ((frame - 1) // f).clamp_min(0)
        steps = geometry.action_video_freq_ratio
        tau = (frame - chunk * f).clamp_min(0) * (steps // f)
        positions = torch.stack((chunk * steps, tau, labels.labels_of("row")[region],
                                 labels.labels_of("col")[region]), dim=-1)
        positions[:self.text_capacity] = 0
        self.register_buffer("positions", positions.to(device), persistent=False)
        views = labels.labels_of("view")[span.start + self.text_capacity:span.stop]
        self.register_buffer("camera_index", views.to(device, copy=True), persistent=False)

    def _patchify(self, x: Tensor) -> Tensor:
        slots = self.memory_slots
        # Convolve both full windows before dropping the last reference chunk.
        # Changing the convolution batch can affect BF16 rounding.
        frames = self.geometry.window_latent_frames
        clean = x[:, :, :, :slots + frames]
        noisy = torch.cat((x[:, :, :, :slots + 1], x[:, :, :, slots + frames:]), dim=3)
        windows = torch.cat((clean, noisy), dim=0)
        projected = self.video_patch_embedding(windows.flatten(0, 1))
        patches, noisy_patches = projected.unflatten(0, (2, x.shape[0], x.shape[1])).unbind(0)
        reference_end = slots + frames - self.frames_per_chunk
        main = torch.cat((patches[:, :, :, slots:reference_end],
                          noisy_patches[:, :, :, slots + 1:]), dim=3)
        initial = rearrange(main[:, :, :, :1], "b v d t h w -> b (v t h w) d")
        future = rearrange(main[:, :, :, 1:], "b v d (e f) h w -> b (e v f h w) d", f=self.frames_per_chunk)
        if not slots:
            return torch.cat((initial, future), dim=1)
        history = rearrange(patches[:, 0, :, :slots], "b d m h w -> (b m) d h w")
        pooled = F.adaptive_avg_pool2d(history, self.memory_grid)
        memory = rearrange(pooled, "(b m) d h w -> b (m h w) d", m=slots)
        return torch.cat((memory, initial, future), dim=1)

    def _rope(self, valid: Tensor, ages: Tensor | None) -> tuple[Tensor, Tensor]:
        """Fill per-sample text offsets and history times on a copy of the static coordinates."""
        length = self.text_capacity
        positions = self.positions.unsqueeze(0).expand(valid.shape[0], -1, -1).clone()
        order = valid.cumsum(1) - valid.sum(1, keepdim=True) - 1
        positions[:, :length, 0] = order.masked_fill(~valid, 0)
        if self.memory_slots:
            if ages is None:
                raise ValueError("Memory tokens require per-slot ages")
            times = -ages.repeat_interleave(math.prod(self.memory_grid), dim=1)
            positions[:, length:length + self.memory_tokens, 0] = times
        return rope_freqs_4d(positions, self.axes)

    def prepare(self, x: Tensor, *, timestep: Tensor | None = None,
                conditions: ConditionBus | None = None) -> StreamState:
        if timestep is None or timestep.shape != (x.shape[0], self.camera_index.numel()):
            raise ValueError(f"{self.name!r} requires one timestep per non-text token")
        if not isinstance(conditions, PairedConditions):
            raise ValueError(f"{self.name!r} requires camera IDs from PairedConditions")
        text = conditions.require(self.text_slot)
        if text.key_valid is None or text.value.shape[1] != self.text_capacity:
            raise ValueError(f"{self.text_slot!r} must provide {self.text_capacity} tokens with a validity mask")
        context = self.text_input_projector(text.value, text.key_valid)
        cameras = conditions.camera_ids.index_select(1, self.camera_index)
        video = self.video_identity(self._patchify(x), cameras)
        length = self.text_capacity
        # Project the shared zero timestep once, then broadcast it over the text prefix.
        times = torch.cat((timestep, timestep.new_zeros((x.shape[0], 1))), dim=1)
        embedding, modulation = self.time(times, video.dtype)
        emb = torch.cat((embedding[:, -1:].expand(-1, length, -1), embedding[:, :-1]), dim=1)
        mod = torch.cat((modulation[:, -1:].expand(-1, length, -1, -1), modulation[:, :-1]), dim=1)
        return StreamState(self.name, torch.cat((context, video), dim=1), mod,
                           {"t_embed": emb, "rope": self._rope(text.key_valid, conditions.memory_age)})
