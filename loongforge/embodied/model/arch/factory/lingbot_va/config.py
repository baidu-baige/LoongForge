# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Typed model configuration for LingBot-VA on the ``single_stream`` arch stack."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from ..families.single_stream import SingleStreamConfig

__all__ = ["LingbotVaConfig"]


@dataclass(frozen=True)
class LingbotVaConfig(SingleStreamConfig):
    """``--model-name lingbot_va_libero``: LingBot-VA on ``single_stream``."""

    model_type: str = "lingbot_va"
    patch_size: Tuple[int, int, int] = (1, 2, 2)
    latent_channels: int = 48
    action_dim: int = 30
    text_dim: int = 4096
    freq_dim: int = 256
    hidden_size: int = 3072
    num_heads: int = 24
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
    pad_multiple: int = 128
    recompute_granularity: Optional[str] = None
