# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Training core for a single diffusion stream conditioned on a vision-language tower."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor, nn

from ..losses.protocols import ReduceInputs, ReducerContext
from ..spec.arch import ArchSpec
from ..spec.core import build
from ..streams.conditions import InjectionKind
from ..streams.sources import ConditionedChunk


class VlmTowerDitCore(nn.Module):
    """Own the trainable condition encoder, denoiser and category-aware output head."""

    @classmethod
    def from_spec(cls, spec: ArchSpec, **options: Any) -> VlmTowerDitCore:
        # This topology has no stream engine or joint-attention block options.
        return cls(spec)

    def __init__(self, spec: ArchSpec):
        super().__init__()
        conditions = [c for c in spec.conditions if c.enabled]
        if len(spec.streams) != 1 or len(conditions) != 1 or len(spec.heads) != 1 or spec.diffusion is None:
            raise ValueError("Tower DiT requires one stream, one condition, one head and diffusion")
        self.spec = spec
        self.stream, self.condition, self.head = spec.streams[0], conditions[0], spec.heads[0]
        if not isinstance(self.stream.source, ConditionedChunk):
            raise TypeError("Tower DiT requires a ConditionedChunk source")
        self.source = self.stream.source
        if self.condition.kind != InjectionKind.CROSS_ATTENTION or not self.condition.mask_key:
            raise ValueError("Tower DiT requires a masked cross-attention condition")
        if spec.attention_backend not in ("dense", "sdpa"):
            raise ValueError("Tower DiT requires dense or sdpa attention")
        for term in spec.losses:
            if term.head != self.head.name or any(item is not None for item in (
                term.gate, term.weight_of, term.target_fn, term.target_key, term.target_ref,
            )):
                raise ValueError("Tower DiT supports direct velocity supervision only")
        common = dict(geometry=spec.geometry, world=spec)
        encoder = self.condition.encoder
        self.condition_encoders = nn.ModuleDict({
            self.condition.name: nn.Identity() if encoder is None else build(encoder, spec=self.condition, **common),
        })
        self.blocks = nn.ModuleDict({self.stream.name: build(self.stream.impl, spec=self.stream, **common)})
        self.heads = nn.ModuleDict({self.head.name: build(self.head.impl, spec=self.head, **common)})

    def frozen_module_paths(self) -> tuple[str, ...]:
        return ()

    def forward(self, batch: Mapping[str, Any], *, noise: Tensor | None = None,
                timestep: Tensor | None = None) -> tuple[Tensor, dict[str, Any]]:
        """Draw flow inputs after VL and state dropout, in training RNG order."""
        clean = batch[self.stream.batch_key]
        category = batch[self.source.category_key]
        block = self.blocks[self.stream.name]
        features = self.condition_encoders[self.condition.name](batch[self.condition.source_key])
        state = block.encode_state(batch[self.source.state_key], category)
        diffusion = self.spec.diffusion
        if noise is None:
            noise = torch.randn_like(clean)
        if timestep is None:
            timestep = diffusion.sampler_for(self.stream.name).sample(
                clean.shape[0], device=clean.device, dtype=clean.dtype)
        if timestep.shape != clean.shape[:1] or noise.shape != clean.shape:
            raise ValueError("Expected one timestep per sample and noise matching the action chunk")
        time = timestep[:, None, None]
        noisy = diffusion.schedule.add_noise(clean, noise, time)
        target = diffusion.schedule.target(clean, noise, time)
        masks = alternating_masks(batch[self.condition.mask_key], batch[self.source.image_key],
                                  self.stream.num_layers, block.attend_text_every_n_blocks)
        hidden = block(noisy, timestep, category, state, features, masks)
        prediction = self.heads[self.head.name](hidden, category)[:, -self.spec.geometry.action_horizon:]
        return self.compute_losses(prediction, target, batch)

    def compute_losses(self, prediction: Tensor, target: Tensor,
                       batch: Mapping[str, Any]) -> tuple[Tensor, dict[str, Any]]:
        metrics = {}
        terms = []
        for loss in self.spec.losses:
            mask = self.spec.effective_loss_mask(loss, is_stream_target=True)
            valid = None if mask is None else mask.valid(batch, target, stream=self.stream.name, temporal_stride=1)
            inputs = ReduceInputs(prediction, target, valid_mask=valid, context=ReducerContext(batch=batch))
            value = loss.reducer(loss.objective, inputs)
            weight = loss.weight_at(int(batch.get("global_step", 0)))
            metrics[f"loss_{loss.name}"] = value.detach()
            metrics[f"{loss.name}/weight"] = weight
            terms.append(value * weight)
        total = sum(terms)
        metrics["loss"] = total.detach()
        return total, metrics


def alternating_masks(valid: Tensor, images: Tensor, depth: int, interval: int) -> tuple[Tensor | None, ...]:
    """Alternate cross/self layers; count the text interval in cross layers only."""
    if interval < 1:
        raise ValueError("attend_text_every_n_blocks must be positive")
    if valid.ndim != 2 or valid.shape != images.shape:
        raise ValueError("Tower masks must share shape [batch, tokens]")
    text = valid.bool() & ~images.bool()
    visual = valid.bool() & images.bool()
    masks = []
    for index in range(depth):
        if index % 2:
            masks.append(None)
        else:
            masks.append(text if index % (2 * interval) == 0 else visual)
    return tuple(masks)
