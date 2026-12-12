# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``lingbot_va`` provider: LingBot-VA on the ``single_stream`` family.

Registers under ``lingbot_va``; the legacy implementation answers to
``legacy_lingbot_va`` (``LingBotVAEmbodiedModel``). Only model-specific numbers
live here; the shared single-trunk implementation lives in
``factory/families/single_stream.py``.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from ...spec.core import register_provider
from ...spec.overrides import reject_config
from ..families.single_stream import SingleStreamSpec

__all__ = ["lingbot_va_provider"]


@register_provider("lingbot_va")
def lingbot_va_provider(
    config: Any = None,
    *,
    patch_size: Tuple[int, int, int] = (1, 2, 2),
    latent_channels: int = 48,
    action_dim: int = 30,
    text_dim: int = 4096,
    freq_dim: int = 256,
    hidden_size: int = 3072,
    num_heads: int = 24,
    ffn_width: int = 14336,
    num_layers: int = 30,
    eps: float = 1e-6,
    cross_attn_norm: bool = True,
    rope_max_seq_len: int = 1024,
    num_train_timesteps: int = 1000,
    video_shift: float = 5.0,
    action_shift: float = 1.0,
    sigma_min: float = 0.0,
    extra_one_step: bool = True,
    noisy_cond_prob: float = 0.5,
    action_noisy_cond_prob: float = 0.0,
    video_loss_weight: float = 1.0,
    action_loss_weight: float = 1.0,
    window_size: int = 64,
    chunk_size: int = 4,
    random_window: bool = True,
    attention_backend: str = "sdpa",
    pad_multiple: int = 128,
    recompute_granularity: Optional[str] = None,
) -> SingleStreamSpec:
    """Build the validated ``SingleStreamSpec`` for ``lingbot_va``."""
    reject_config("lingbot_va", config)
    if hidden_size % num_heads != 0:
        raise ValueError(
            f"provider('lingbot_va'): hidden_size ({hidden_size}) must be "
            f"divisible by num_heads ({num_heads})"
        )
    return SingleStreamSpec(
        model_type="lingbot_va",
        patch_size=tuple(int(p) for p in patch_size),
        latent_channels=int(latent_channels),
        action_dim=int(action_dim),
        text_dim=int(text_dim),
        freq_dim=int(freq_dim),
        hidden_size=int(hidden_size),
        num_heads=int(num_heads),
        head_dim=int(hidden_size) // int(num_heads),
        ffn_width=int(ffn_width),
        num_layers=int(num_layers),
        eps=float(eps),
        cross_attn_norm=bool(cross_attn_norm),
        rope_max_seq_len=int(rope_max_seq_len),
        num_train_timesteps=int(num_train_timesteps),
        video_shift=float(video_shift),
        action_shift=float(action_shift),
        sigma_min=float(sigma_min),
        extra_one_step=bool(extra_one_step),
        noisy_cond_prob=float(noisy_cond_prob),
        action_noisy_cond_prob=float(action_noisy_cond_prob),
        video_loss_weight=float(video_loss_weight),
        action_loss_weight=float(action_loss_weight),
        window_size=int(window_size),
        chunk_size=int(chunk_size),
        random_window=bool(random_window),
        attention_backend=str(attention_backend),
        pad_multiple=int(pad_multiple),
        recompute_granularity=recompute_granularity,
    )
