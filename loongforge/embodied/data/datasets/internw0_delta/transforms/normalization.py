# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Field normalization matching community SingleFieldLinearNormalizer."""

from __future__ import annotations

from collections.abc import Mapping

import torch


class InternW0FieldNormalizer:
    """Normalize semantic fields before scattering, including constant ranges."""

    def __init__(self, stats: Mapping, mode: str, *, passthrough: tuple[int, ...] = ()):
        aliases = {"min_max": "min/max", "q99": "q01/q99", "mean_std": "z-score"}
        mode = aliases.get(mode, mode)
        values = {}
        for key in ("min", "max", "q01", "q99", "mean", "std"):
            value = stats.get(key, stats.get(f"global_{key}"))
            if value is not None:
                values[key] = torch.as_tensor(value, dtype=torch.float32).clone()
        if mode == "z-score":
            scale = 1.0 / (values["std"] + 1e-8)
            offset = -values["mean"] / (values["std"] + 1e-8)
        else:
            if mode not in {"min/max", "q01/q99"}:
                raise ValueError(f"Unsupported InternW0 field normalization mode: {mode}")
            low, high = ("min", "max") if mode == "min/max" else ("q01", "q99")
            minimum, maximum = values[low], values[high]
            span = maximum - minimum
            ignore = span < 1e-4
            span = span.clone()
            span[ignore] = 2.0
            scale = 2.0 / span
            offset = -1.0 - scale * minimum
            offset[ignore] = -minimum[ignore]
        if scale.ndim != 1 or offset.shape != scale.shape:
            raise ValueError("InternW0 field stats must be 1D global statistics")
        if passthrough:
            if min(passthrough) < 0 or max(passthrough) >= scale.numel():
                raise ValueError("InternW0 field passthrough dimensions exceed stats width")
            scale[list(passthrough)] = 1.0
            offset[list(passthrough)] = 0.0
        self.scale, self.offset = scale, offset

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != self.scale.numel():
            raise ValueError(
                f"InternW0 semantic field width {value.shape[-1]} does not match stats width {self.scale.numel()}"
            )
        return (value * self.scale.to(value) + self.offset.to(value)).clamp(-5.0, 5.0)
