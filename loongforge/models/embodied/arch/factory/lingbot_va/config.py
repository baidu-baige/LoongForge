# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LingBot-VA on arch: the ``--model-name lingbot_va_arch`` entry.

``lingbot_va`` stays the key of the upstream implementation in ``model/lingbot_va``.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..families import VideoStreamFamilyConfig
from .spec import MODEL_TYPE

__all__ = ["LingBotVAConfig"]


@dataclass(frozen=True)
class LingBotVAConfig(VideoStreamFamilyConfig):
    """``--model-name lingbot_va_arch``: LingBot-VA's arch entry.

    Attributes:
        noisy_cond_prob: Probability that the video condition copy is noised.
        action_noisy_cond_prob: Probability that the action condition copy is noised.
        chunk_size: Largest latent-frame chunk drawn per step.
        window_size: Largest attention window, in frame labels, drawn per step.
        text_width: Width of the cached text embeddings.
        fused_kernels: Transformer Engine q/k norm and Triton RoPE, as upstream.
    """

    model_type: str = MODEL_TYPE
    noisy_cond_prob: float = 0.5
    action_noisy_cond_prob: float = 0.0
    chunk_size: int = 4
    window_size: int = 64
    text_width: int = 4096
    fused_kernels: bool = True

    def provider_kwargs(self) -> dict:
        """Forward the per-step sampling knobs, the text width and the kernel choice."""
        return {"noisy_cond_prob": self.noisy_cond_prob,
                "action_noisy_cond_prob": self.action_noisy_cond_prob,
                "chunk_size": self.chunk_size, "window_size": self.window_size,
                "text_width": self.text_width, "fused_kernels": self.fused_kernels}
