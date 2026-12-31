# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shell for a frozen vision-language tower and a trainable diffusion transformer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from ...streams.sources import SampleCondition, SourceContext
from ..base import ArchModelBase, ArchModelConfig
from ..vlm_tower_dit_core import VlmTowerDitCore


@dataclass(frozen=True)
class VlmTowerDitFamilyConfig(ArchModelConfig):
    """Tower loading options shared by vision-language conditioned DiTs."""

    model_name: str = ""
    select_layer: int = 16


class VlmTowerDitFamilyBase(ArchModelBase):
    """Keep the tower out of the training graph and route its masks with its features."""

    config_cls = VlmTowerDitFamilyConfig
    core_cls = VlmTowerDitCore

    def _model_device(self) -> torch.device:
        return next(self.core.parameters()).device

    def encode_batch(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        stream, condition, source = self.core.stream, self.core.condition, self.core.source
        common = dict(sample=sample, geometry=self.spec.geometry, dtype=self._dtype, resolve_device=self._model_device)
        chunk = source(SourceContext(key=stream.batch_key, label=stream.name, **common))
        encoded = {stream.batch_key: chunk}
        if "global_step" in sample:
            encoded["global_step"] = sample["global_step"]
        for key, dtype in source.batch_inputs:
            encoded[key] = sample[key].to(device=chunk.device, dtype=dtype or chunk.dtype)
        for key, dtype in self.spec.batch_inputs:
            if key in sample and key != condition.mask_key:
                encoded[key] = sample[key].to(device=chunk.device, dtype=dtype)

        @torch.no_grad()
        def encode(pixels: Tensor, **kwargs: Any) -> Tensor:
            name = next(key for key, binding in self.tower_sources.items() if binding.condition == condition.name)
            tower = self.get_submodule(name)
            features, valid, images = tower(pixels, **kwargs)
            encoded[condition.mask_key] = valid.bool()
            encoded[source.image_key] = images.bool()
            return features.to(dtype=chunk.dtype)

        ctx = SourceContext(key=condition.source_key, label=condition.name, anchor=chunk, condition=condition,
                            encode=encode, declares_tower=condition.source_encoder is not None, **common)
        encoded[ctx.key] = (condition.source or SampleCondition())(ctx)
        for key in (condition.mask_key, source.image_key):
            if key not in encoded:
                encoded[key] = sample[key].to(device=chunk.device, dtype=torch.bool)
        self._run_batch_checks(encoded)
        return encoded

    def forward(self, batch: Any, iteration: int | None = None) -> tuple[Tensor, dict[str, Any]]:
        if self.batch_source is not None:
            batch = self.batch_source(batch, spec=self.spec, device=self._model_device())
        total, metrics = self.core(self.encode_batch(self._sample_at_step(batch, iteration)))
        return total, self._publish_metrics(total, metrics)
