# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""InternW0-Delta's trainable context parameters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch import Tensor, nn

from ....geometry import GeometrySpec
from ....streams.blocks import ActionStream, build_context_projector
from ....streams.conditions import ConditionBus, ConditionSpec
from ....streams.encoders import TokenEncoder
from ....streams.spec import StreamSpec
from ....streams.state import StreamState
from .blocks import InternW0DiTBlock

if TYPE_CHECKING:
    from ...world import WorldModelSpec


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
    """Action stream using the community DiT block."""

    _block_cls = InternW0DiTBlock

    def prepare(
        self, x: Tensor, *, timestep: Tensor | None = None, conditions: ConditionBus | None = None,
    ) -> StreamState:
        """Project time before the action and context embeddings."""
        if timestep is None or self.time_embedding is None:
            return super().prepare(x, timestep=timestep, conditions=conditions)
        t_embed, modulation = self._prepare_timestep(timestep)
        tokens = self._embed(x, conditions)
        return self._build_state(tokens, self._embed_context(conditions), t_embed, modulation)


class InternW0VLMActionStream(InternW0ActionStream):
    """Read raw VLM tokens through the action blocks' K/V projections."""

    def __init__(self, *, spec: StreamSpec, geometry: GeometrySpec,
                 world: WorldModelSpec, **kwargs: Any) -> None:
        super().__init__(spec=spec, geometry=geometry, world=world, **kwargs)
        text_width, vlm_width = world.condition("text").width, world.condition("vlm").width
        assert text_width is not None and vlm_width is not None
        self.context_embedding["vlm"] = nn.Identity()
        # Community checkpoints retain this projector when VLM is active.
        self.context_embedding["text"] = build_context_projector(
            "mlp2", in_width=text_width, out_width=spec.residual_width).requires_grad_(False)
        for block in self.blocks:
            kv = block.cross_attn.kv["vlm"]
            attn_width = kv.k.out_features
            ref = kv.k.weight
            kv.k = nn.Linear(vlm_width, attn_width, device=ref.device, dtype=ref.dtype)
            kv.v = nn.Linear(vlm_width, attn_width, device=ref.device, dtype=ref.dtype)
