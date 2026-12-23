# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""InternW0-Delta's typed model configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Optional

import torch

from ...geometry.spec import GeometrySpec
from ...streams.blocks import QwenVLEncoderConfig
from ..base import resolve_dtype
from ..families import VideoStreamFamilyConfig

__all__ = ["InternW0DeltaConfig"]


@dataclass(frozen=True)
class InternW0DeltaConfig(VideoStreamFamilyConfig):
    """``--model-name internw0_delta``.

    Attributes:
        inference_steps: Denoising steps for the action stream at eval time.
        proprio_dim: Width of the raw proprioception vector.
        action_vlm_context_width: Frozen VLM hidden width for cached action
            conditioning. None uses the shared T5 context.
        cached_video_only: Input contract derived from data.require_vae_cache
            by the training schema. The shell can omit the frozen VAE.
    """

    model_type: str = "internw0_delta"
    inference_steps: Optional[int] = None
    proprio_dim: Optional[int] = None
    action_vlm_context_width: Optional[int] = None
    action_vlm_encoder: Optional[QwenVLEncoderConfig] = None
    vae_weight_path: Optional[str] = None
    require_vae_weights: bool = False
    cached_video_only: bool = field(default=False, metadata={"omegaconf_ignore": True})
    # The reference BF16 recipe uses explicitly cast model tensors.
    disable_train_autocast: bool = True
    mot_checkpoint_mixed_attn: bool = False

    def __post_init__(self) -> None:
        width = self.action_vlm_context_width
        if width is not None and (type(width) is not int or width <= 0):
            raise ValueError("action_vlm_context_width must be a positive integer")
        if self.has_online_vlm and width is None:
            raise ValueError("InternW0 online VLM requires action_vlm_context_width")

    @cached_property
    def input_geometry(self) -> GeometrySpec:
        """Share only the immutable geometry across readers and spawn workers."""
        return self.build_spec().geometry

    @property
    def has_online_vlm(self) -> bool:
        encoder = self.action_vlm_encoder
        return encoder is not None and bool(encoder.model_path)

    def provider_kwargs(self) -> dict[str, int | bool | torch.dtype]:
        """Forward only the fields that the topology provider consumes."""
        dtype = resolve_dtype(self.dtype)
        kwargs = {
            # Reduced precision quantizes the RoPE bases. FP32 keeps FP64 bases.
            "rope_base_dtype": torch.float64 if dtype is torch.float32 else dtype,
            "inference_steps": self.inference_steps,
            "proprio_dim": self.proprio_dim,
            "action_vlm_context_width": self.action_vlm_context_width,
            "cached_video_only": self.cached_video_only,
            "online_vlm": self.has_online_vlm,
            "vae_scale_dtype": dtype,
        }
        return {name: value for name, value in kwargs.items() if value is not None}
