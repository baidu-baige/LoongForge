# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""
Normalizer - Multi-mode normalizer for state/action data.

Supports normalization modes:
  - q99:     2*(x - q01) / (q99 - q01) - 1  → [-1, 1] (NO clamp, values can exceed)
  - min_max: 2*(x - min) / (max - min) - 1  → [-1, 1]
  - mean_std: (x - mean) / std              → unbounded
  - scale:   x / max(|min|, |max|)          → [-1, 1]
  - binary:  x > threshold                  → {0, 1}
  - identity: no normalization

Statistics dict format:
    {"mean": [...], "std": [...], "min": [...], "max": [...], "q01": [...], "q99": [...]}

Degenerate case handling: eps-based (zero-range denominators replaced with eps).
"""

from collections.abc import Mapping, Sequence
from typing import Any, Dict

import numpy as np
import torch


LINEAR_NORM_MODE_ALIASES: Dict[str, str] = {
    "min_max": "min/max",
    "q99": "q01/q99",
    "mean_std": "z-score",
}
CANONICAL_LINEAR_NORM_MODES: frozenset[str] = frozenset({"min/max", "q01/q99", "z-score"})


def compute_linear_norm_params(
    stat: Mapping[str, Any],
    *,
    mode: str,
    eps: float = 1e-4,
    degenerate_span: float = 2.0,
    std_eps: float = 1e-8,
    passthrough: Sequence[int] = (),
    dtype: torch.dtype = torch.float32,
    allow_aliases: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute affine ``(scale, offset)`` parameters for linear normalization.

    Resolves both plain keys (``min``/``max``/``q01``/``q99``/``mean``/``std``)
    and ``global_*`` aliases, handles degenerate spans (``< eps`` replaced with
    ``degenerate_span``), and optionally overrides ``passthrough`` dimensions to
    ``scale=1.0, offset=0.0``.
    """
    canonical_mode = LINEAR_NORM_MODE_ALIASES.get(mode, mode) if allow_aliases else mode
    if canonical_mode not in CANONICAL_LINEAR_NORM_MODES:
        raise ValueError(f"Unsupported linear normalization mode: {mode!r}")

    def _read(key: str) -> torch.Tensor:
        raw = stat.get(key)
        if raw is None:
            raw = stat.get(f"global_{key}")
        if raw is None:
            raise KeyError(f"Missing normalization statistic {key!r} (or 'global_{key}')")
        return torch.as_tensor(raw, dtype=dtype).clone()

    if canonical_mode == "z-score":
        std = _read("std")
        mean = _read("mean")
        denom = std + std_eps
        scale = 1.0 / denom
        offset = -mean / denom
    else:
        low_key, high_key = ("min", "max") if canonical_mode == "min/max" else ("q01", "q99")
        minimum = _read(low_key)
        maximum = _read(high_key)
        span = (maximum - minimum).clone()
        ignore = span < eps
        span[ignore] = degenerate_span
        scale = 2.0 / span
        offset = -1.0 - scale * minimum
        offset[ignore] = -minimum[ignore]

    if passthrough:
        if scale.ndim != 1:
            raise ValueError("Passthrough dimensions require 1D normalization statistics")
        if min(passthrough) < 0 or max(passthrough) >= scale.numel():
            raise ValueError("Passthrough dimensions exceed stats width")
        idx = list(passthrough)
        scale = scale.clone()
        offset = offset.clone()
        scale[idx] = 1.0
        offset[idx] = 0.0
    return scale, offset


class Normalizer:
    """General normalizer, supports forward/inverse."""

    VALID_MODES = ["q99", "min_max", "mean_std", "binary", "scale", "identity"]

    def __init__(self, mode: str, statistics: Dict[str, np.ndarray], binary_threshold: float = 0.5, eps: float = 1e-8):
        """
        Args:
            mode: Normalization mode (q99, min_max, mean_std, binary, scale, identity)
            statistics: Dataset statistics dictionary
            binary_threshold: Threshold for binary mode
            eps: Epsilon for zero-range denominator handling (matches base framework)
        """
        assert mode in self.VALID_MODES, f"Invalid mode: {mode}. Valid: {self.VALID_MODES}"
        self.mode = mode
        self.binary_threshold = binary_threshold
        self.eps = eps

        # Convert to tensors
        self.statistics = {}
        for key, value in statistics.items():
            if isinstance(value, np.ndarray):
                self.statistics[key] = torch.from_numpy(value).float()
            elif isinstance(value, (list, tuple)):
                self.statistics[key] = torch.tensor(value, dtype=torch.float32)
            elif isinstance(value, torch.Tensor):
                self.statistics[key] = value.float()
            else:
                self.statistics[key] = torch.tensor(value, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize."""
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)

        if self.mode == "identity":
            return x

        if self.mode == "q99":
            q01 = self.statistics["q01"].to(x.dtype)
            q99 = self.statistics["q99"].to(x.dtype)
            denom = q99 - q01
            denom = torch.where(denom == 0, torch.tensor(self.eps, dtype=x.dtype), denom)
            return 2.0 * (x - q01) / denom - 1.0

        elif self.mode == "min_max":
            mn = self.statistics["min"].to(x.dtype)
            mx = self.statistics["max"].to(x.dtype)
            denom = mx - mn
            denom = torch.where(denom == 0, torch.tensor(self.eps, dtype=x.dtype), denom)
            return 2.0 * (x - mn) / denom - 1.0

        elif self.mode == "mean_std":
            mean = self.statistics["mean"].to(x.dtype)
            std = self.statistics["std"].to(x.dtype)
            std = torch.where(std == 0, torch.tensor(self.eps, dtype=x.dtype), std)
            return (x - mean) / std

        elif self.mode == "binary":
            return (x > self.binary_threshold).to(x.dtype)

        elif self.mode == "scale":
            mn = self.statistics["min"].to(x.dtype)
            mx = self.statistics["max"].to(x.dtype)
            abs_max = torch.max(torch.abs(mn), torch.abs(mx))
            denom = torch.where(abs_max == 0, torch.tensor(self.eps, dtype=x.dtype), abs_max)
            return x / denom

        raise ValueError(f"Invalid mode: {self.mode}")

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Denormalize (used during inference)."""
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)

        if self.mode == "identity":
            return x

        if self.mode == "q99":
            q01 = self.statistics["q01"].to(x.dtype)
            q99 = self.statistics["q99"].to(x.dtype)
            return (x + 1) / 2 * (q99 - q01) + q01

        elif self.mode == "min_max":
            mn = self.statistics["min"].to(x.dtype)
            mx = self.statistics["max"].to(x.dtype)
            return (x + 1) / 2 * (mx - mn) + mn

        elif self.mode == "mean_std":
            mean = self.statistics["mean"].to(x.dtype)
            std = self.statistics["std"].to(x.dtype)
            return x * std + mean

        elif self.mode == "binary":
            return (x > self.binary_threshold).to(x.dtype)

        elif self.mode == "scale":
            mn = self.statistics["min"].to(x.dtype)
            mx = self.statistics["max"].to(x.dtype)
            abs_max = torch.max(torch.abs(mn), torch.abs(mx))
            return x * abs_max

        raise ValueError(f"Invalid mode: {self.mode}")

    def __call__(self, x, inverse=False):
        return self.inverse(x) if inverse else self.forward(x)
