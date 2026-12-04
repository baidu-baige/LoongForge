# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Wan stream extensions for InternW0-Delta queries and conditioning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from ....geometry import GeometrySpec
from ....streams.blocks.wan_dit import SlottedCrossAttention, sinusoidal_embedding
from ....streams.blocks.wan_streams import ActionStream, WanVideoStream, build_context_projector
from ....streams.conditions import ConditionBus, ConditionSpec
from ....streams.encoders import TokenEncoder
from ....streams.spec import StreamSpec
from ....streams.state import StreamState

if TYPE_CHECKING:
    from ...world import WorldModelSpec


class InternW0CrossAttention(SlottedCrossAttention):
    """Materialize one contiguous key-mask row per query, as in the community path."""

    def _attend(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None) -> Tensor:
        if mask is not None:
            mask = mask.expand(-1, -1, q.shape[-2], -1).contiguous()
        return super()._attend(q, k, v, mask)


class InternW0ProprioEncoder(TokenEncoder):
    """Keep the Linear bias and the token type embedding separately trainable."""

    def __init__(self, *, spec: ConditionSpec, geometry: GeometrySpec,
                 world: WorldModelSpec) -> None:
        del geometry, world
        if spec.source_width is None or spec.width is None:
            raise ValueError(f"condition {spec.name!r} needs both proprio widths")
        super().__init__(spec.source_width, spec.width)
        self.type_embedding = nn.Parameter(self.bias.new_zeros(spec.width))

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x) + self.type_embedding


class InternW0ActionStream(ActionStream):
    """Project action inputs in community order and retain checkpoint projectors."""

    def __init__(self, *, spec: StreamSpec, geometry: GeometrySpec,
                 world: WorldModelSpec, **kwargs: Any) -> None:
        super().__init__(spec=spec, geometry=geometry, world=world, **kwargs)
        if "vlm" in spec.cross_kv_slots:
            text_width = world.condition("text").width
            assert text_width is not None
            # Community VLM checkpoints retain the frozen text projector.
            self.context_embedding["text"] = build_context_projector(
                "mlp2", in_width=text_width, out_width=spec.residual_width).requires_grad_(False)

    def prepare(self, x: Tensor, *, timestep: Tensor | None = None,
                conditions: ConditionBus | None = None) -> StreamState:
        """Project time before the action and context embeddings."""
        t_embed, modulation = self._embed_timestep(timestep)
        tokens = self._embed(x, conditions)
        return self._build_state(tokens, self._embed_context(conditions), t_embed, modulation)


@dataclass
class InternW0DeltaConditions(ConditionBus):
    """Condition bus carrying the per-sample video query validity mask."""

    video_query_valid: Tensor | None = None


def _axis_rope_freqs(dim: int, positions: Tensor, base_dtype: torch.dtype) -> Tensor:
    """Build complex RoPE frequencies for arbitrary float positions."""
    if dim <= 0 or dim % 2:
        raise ValueError(f"RoPE axis dimension must be positive and even, got {dim}")
    positions = positions.to(dtype=torch.float64)
    bases = 1.0 / (
        10000.0
        ** (
            torch.arange(
                0,
                dim,
                2,
                dtype=torch.float64,
                device="cpu",
            )
            / dim
        )
    )
    phase = positions[:, None] * bases.to(dtype=base_dtype, device=positions.device)
    return torch.polar(torch.ones_like(phase), phase)


def _video_rope_freqs(
    *,
    head_dim: int,
    geometry: GeometrySpec,
    current_frame_index: int,
    base_dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Build RoPE for real frames, alignment padding, and the delta query."""
    frames, height, width = geometry.patch_grid
    sixth = head_dim // 6
    temporal_dim = head_dim - 4 * sixth
    spatial_dim = 2 * sixth
    time = torch.arange(frames + 1, device=device, dtype=torch.float64)
    time[-1] = current_frame_index + 0.5
    temporal = _axis_rope_freqs(temporal_dim, time, base_dtype)
    rows = _axis_rope_freqs(spatial_dim, torch.arange(height, device=device), base_dtype)
    columns = _axis_rope_freqs(spatial_dim, torch.arange(width, device=device), base_dtype)
    grid = (frames + 1, height, width, -1)
    freqs = torch.cat((temporal[:, None, None].expand(grid),
                       rows[None, :, None].expand(grid),
                       columns[None, None, :].expand(grid)), dim=-1).reshape(-1, 1, head_dim // 2)
    real = geometry.video_seq_len
    padding = freqs.new_ones((geometry.padded_seq_len - real, 1, head_dim // 2))
    return torch.cat((freqs[:real], padding, freqs[real:]))


class InternW0DeltaVideoStream(WanVideoStream):
    """WAN video stream with one static spatial future-delta query map."""

    def __init__(
        self,
        *,
        spec: StreamSpec,
        geometry: GeometrySpec,
        world: WorldModelSpec,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            spec=spec,
            geometry=geometry,
            world=world,
            **kwargs,
        )
        timestep = spec.token_timestep
        if timestep is None:
            raise ValueError(
                "InternW0DeltaVideoStream requires token_timestep so the "
                "future-delta query can identify the current frame"
            )
        if timestep.clean_prefix < 1:
            raise ValueError(
                "InternW0DeltaVideoStream requires clean_prefix >= 1"
            )
        num_tokens = geometry.tokens_per_frame
        reference = next(self.parameters())
        self.future_delta_queries = nn.Parameter(
            torch.randn(
                1,
                num_tokens,
                spec.residual_width,
                device=reference.device,
                dtype=reference.dtype,
            )
            / spec.residual_width**0.5
        )
        self.future_delta_num_tokens = num_tokens

        self._rope_base_dtype = torch.float64
        self._freqs = self._build_rope_freqs(self._freqs.device)

    def _build_rope_freqs(self, device: torch.device) -> Tensor:
        return _video_rope_freqs(
            head_dim=self.spec.head_dim,
            geometry=self.geometry,
            current_frame_index=self.spec.token_timestep.clean_prefix - 1,
            base_dtype=self._rope_base_dtype,
            device=device,
        )

    def set_rope_base_dtype(self, dtype: torch.dtype) -> None:
        """Match the community factory's cast of frequency bases."""
        self._rope_base_dtype = dtype
        self._freqs = self._build_rope_freqs(self._freqs.device)

    def _append_queries(self, tokens: Tensor) -> Tensor:
        """Append the learned query map to the real video tokens."""
        queries = self.future_delta_queries.to(
            device=tokens.device,
            dtype=tokens.dtype,
        ).expand(tokens.shape[0], -1, -1)
        return torch.cat((tokens, queries), dim=1)

    def _expand_timestep(self, timestep: Tensor) -> Tensor:
        """Append zero modulation timesteps for the static query map."""
        values = super()._expand_timestep(timestep)
        query_zeros = values.new_zeros(
            (values.shape[0], self.geometry.tokens_per_frame)
        )
        return torch.cat((values, query_zeros), dim=1)

    def _append_query_modulation(self, real: Tensor, real_modulation: Tensor) -> Tensor:
        """Project one zero timestep per sample and broadcast over query rows."""
        assert self.spec.timestep_embed_width is not None
        assert self.time_embedding is not None
        assert self.time_projection is not None
        weight_dtype = self.time_embedding[0].weight.dtype
        slots = (self.spec.modulation_slots.width, self.spec.residual_width)
        zeros = real.new_zeros(real.shape[0])
        query = self.time_embedding(sinusoidal_embedding(
            self.spec.timestep_embed_width, zeros).to(weight_dtype))
        query_modulation = self.time_projection(query).unflatten(-1, slots)
        query_modulation = query_modulation[:, None].expand(
            -1, self.geometry.tokens_per_frame, -1, -1)
        return torch.cat((real_modulation, query_modulation), dim=1).contiguous()

    def _query_valid(
        self,
        conditions: ConditionBus | None,
        *,
        batch_size: int,
        token_count: int,
        device: torch.device,
    ) -> Tensor | None:
        if not isinstance(conditions, InternW0DeltaConditions):
            return None
        value = conditions.video_query_valid
        if value is None:
            return None
        if value.ndim != 2 or tuple(value.shape) != (batch_size, token_count):
            raise ValueError(
                "InternW0 video_query_valid must have shape "
                f"[B,{token_count}], got {tuple(value.shape)}"
            )
        return value.to(device=device, dtype=torch.bool)

    def prepare(
        self,
        x: Tensor,
        *,
        timestep: Tensor | None = None,
        conditions: ConditionBus | None = None,
    ) -> StreamState:
        if timestep is None:
            raise ValueError("InternW0 video stream has needs_timestep=True but received no timestep")
        if self._freqs.device != x.device:
            self._freqs = self._build_rope_freqs(x.device)
        # The community creates these branches in this order. ZeRO's
        # overlapping reducer buckets their gradients as autograd emits them.
        t_embed, real_modulation = self._project_timestep(super()._expand_timestep(timestep))
        tokens = self._embed(x, conditions)
        context = self._embed_context(conditions)
        tokens = self._append_queries(tokens)
        modulation = self._append_query_modulation(t_embed, real_modulation)
        state = self._build_state(tokens, context, t_embed, modulation)
        query_valid = self._query_valid(
            conditions,
            batch_size=state.hidden.shape[0],
            token_count=state.hidden.shape[1],
            device=state.hidden.device,
        )
        if query_valid is not None:
            state.extras["query_valid"] = query_valid
        return self._masked_state(state)

    @staticmethod
    def _masked_state(state: StreamState) -> StreamState:
        valid = state.extras.get("query_valid")
        if valid is None:
            return state
        return state.replace_hidden(
            state.hidden.masked_fill(~valid.unsqueeze(-1), 0.0)
        )

    def pre_attn(self, state: StreamState, *, local_layer_id: int):
        """Zero invalid spatial query rows before Q/K/V projection."""
        return super().pre_attn(
            self._masked_state(state),
            local_layer_id=local_layer_id,
        )

    def post_attn(
        self,
        state: StreamState,
        attn_out: Tensor,
        *,
        local_layer_id: int,
    ) -> StreamState:
        """Zero invalid rows after the complete DiT block."""
        updated = super().post_attn(
            self._masked_state(state),
            attn_out,
            local_layer_id=local_layer_id,
        )
        return self._masked_state(updated)
