# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``triton_rope_pair``: a ``rope_apply_fn`` backed by the fused Triton kernel in ``rope_triton.py``."""

from __future__ import annotations

from torch import Tensor

__all__ = ["triton_rope_pair"]


def triton_rope_pair(q: Tensor, k: Tensor, freqs: Tensor) -> tuple[Tensor, Tensor]:
    """Fused interleaved RoPE on ``[B, L, H, D]`` queries and keys, with ``[L, 1, D / 2]`` complex frequencies."""
    from .rope_triton import apply_triton_rope_pair

    return apply_triton_rope_pair(q, k, freqs[None])
