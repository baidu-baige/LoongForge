# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Structural spec for the ``single_stream`` family."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class SingleStreamSpec:
    """Validated structural spec for a single-trunk multi-segment Wan model."""

    model_type: str
    patch_size: Tuple[int, int, int] = (1, 2, 2)
    latent_channels: int = 48
    action_dim: int = 30
    text_dim: int = 4096
    freq_dim: int = 256
    hidden_size: int = 3072
    num_heads: int = 24
    head_dim: int = 128
    ffn_width: int = 14336
    num_layers: int = 30
    eps: float = 1e-6
    cross_attn_norm: bool = True
    rope_max_seq_len: int = 1024
    num_train_timesteps: int = 1000
    video_shift: float = 5.0
    action_shift: float = 1.0
    sigma_min: float = 0.0
    extra_one_step: bool = True
    noisy_cond_prob: float = 0.5
    action_noisy_cond_prob: float = 0.0
    video_loss_weight: float = 1.0
    action_loss_weight: float = 1.0
    window_size: int = 64
    chunk_size: int = 4
    random_window: bool = True
    attention_backend: str = "sdpa"
    pad_multiple: int = 128
    recompute_granularity: Optional[str] = None

    def __post_init__(self) -> None:
        if len(self.patch_size) != 3 or any(p <= 0 for p in self.patch_size):
            raise ValueError(
                f"SingleStreamSpec.patch_size must be 3 positive ints, "
                f"got {self.patch_size}"
            )
        if self.hidden_size != self.num_heads * self.head_dim:
            raise ValueError(
                f"SingleStreamSpec.hidden_size ({self.hidden_size}) != "
                f"num_heads * head_dim ({self.num_heads} * {self.head_dim})"
            )
        if self.attention_backend not in ("sdpa", "flex"):
            raise ValueError(
                f"SingleStreamSpec.attention_backend must be 'sdpa' or 'flex', "
                f"got {self.attention_backend!r}"
            )
        if self.chunk_size <= 0 or self.window_size <= 0:
            raise ValueError(
                f"chunk_size ({self.chunk_size}) and window_size "
                f"({self.window_size}) must be positive"
            )
        if self.pad_multiple <= 0:
            raise ValueError(f"pad_multiple must be positive, got {self.pad_multiple}")
