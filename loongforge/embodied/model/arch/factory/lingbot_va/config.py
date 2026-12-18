# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LingBot-VA on arch: the ``--model-name arch_lingbot_va_{libero,robotwin}`` entry.

The legacy implementation keeps its ``lingbot_va`` key. The topology lives in
this package's ``spec.py``; this config only moves numbers. The DiT weights
arrive through ``--pretrained-checkpoint`` (a Diffusers ``transformer/``
directory); there are no frozen towers, because the dataset ships cached
video latents and text embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from ..families import DualStreamWanConfig

__all__ = ["LingbotVaConfig"]


@dataclass(frozen=True)
class LingbotVaConfig(DualStreamWanConfig):
    """``model:`` section of the arch LingBot-VA entries.

    Attributes:
        hidden_size: Trunk width.
        num_heads: Attention heads; ``hidden_size / num_heads`` is the head width.
        ffn_width: FFN width.
        num_layers: Trunk depth.
        eps: Norm epsilon.
        cross_attn_norm: Whether the cross-attention norm is affine.
        freq_dim: Sinusoidal timestep feature width.
        text_dim: Width of the cached text embeddings.
        latent_channels: Video latent channels.
        action_dim: Packed action width.
        chunk_size: Largest chunk size drawn per step for the attention mask.
        window_size: Largest attention window drawn per step.
        checkpoint_layers: Recompute each trunk layer in backward.
        compiled_flex: Compile the FlexAttention kernel.
    """

    model_type: str = "arch_lingbot_va"
    model_id: str = ""
    hidden_size: int = 3072
    num_heads: int = 24
    ffn_width: int = 14336
    num_layers: int = 30
    eps: float = 1e-6
    cross_attn_norm: bool = True
    freq_dim: int = 256
    text_dim: int = 4096
    latent_channels: int = 48
    action_dim: int = 30
    chunk_size: int = 4
    window_size: int = 64
    checkpoint_layers: bool = False
    compiled_flex: bool = True

    def provider_kwargs(self) -> Dict[str, Any]:
        """Forward the provider's numbers; the engine settings stay in the shell."""
        names = ("hidden_size", "num_heads", "ffn_width", "num_layers", "eps", "cross_attn_norm",
                 "freq_dim", "text_dim", "latent_channels", "action_dim", "chunk_size", "window_size")
        values = (self.hidden_size, self.num_heads, self.ffn_width, self.num_layers, self.eps,
                  self.cross_attn_norm, self.freq_dim, self.text_dim, self.latent_channels,
                  self.action_dim, self.chunk_size, self.window_size)
        return dict(zip(names, values, strict=True))
