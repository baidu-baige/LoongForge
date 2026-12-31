# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Adapt the existing collator and route image and text inputs to a frozen tower."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from ...streams.sources import BatchSource, SourceContext


@dataclass(frozen=True)
class Gr00tBatchSource:
    def __call__(self, batch: Any, *, spec, device: torch.device) -> dict[str, Any]:
        return dict(batch) if isinstance(batch, Mapping) else batch.to_model_inputs()


@dataclass(frozen=True)
class Gr00tVlSource(BatchSource):
    @property
    def requires_tower(self) -> bool:
        return True

    def __call__(self, ctx: SourceContext) -> Tensor:
        keys = ("input_ids", "attention_mask", "image_grid_thw")
        optional = ("mm_token_type_ids", "position_ids")
        inputs = {key: ctx.require(key).to(ctx.device) for key in keys + optional
                  if key in keys or ctx.sample.get(key) is not None}
        return ctx.run_tower(ctx.require("pixel_values").to(ctx.device), **inputs)


@dataclass(frozen=True)
class ActionMask:
    """The collator already accounts for both padded steps and padded dimensions."""

    batch_keys = ("action_mask",)
    mask_kind = "element"

    def valid(self, batch: Mapping[str, Tensor], raw: Tensor, *, stream: str, temporal_stride: int = 1) -> Tensor:
        mask = batch["action_mask"]
        if mask.shape != raw.shape:
            raise ValueError("action_mask must match the full action tensor")
        return mask.bool()
