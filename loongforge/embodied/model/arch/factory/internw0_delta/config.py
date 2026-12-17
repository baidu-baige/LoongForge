# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""InternW0-Delta's typed model configuration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Optional

from ...geometry import GeometrySpec
from ...streams.blocks import QwenVLEncoderConfig
from ..families import DualStreamWanConfig

__all__ = ["InternW0DeltaConfig"]


@dataclass(frozen=True)
class InternW0DeltaConfig(DualStreamWanConfig):
    """``--model-name internw0_delta``.

    Attributes:
        condition_frames: The three clean frames (anchor, recent, current).
            None uses the provider default.
        inference_steps: Denoising steps for the action stream at eval time.
        proprio_dim: Width of the raw proprioception vector.
        action_vlm_context_width: Frozen VLM hidden width for cached action
            conditioning. None uses the shared T5 context.
        cached_video_only: Input contract derived from data.require_vae_cache
            by the training schema. The shell can omit the frozen VAE.
    """

    model_type: str = "internw0_delta"
    condition_frames: Optional[int] = None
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
        if not isinstance(self.mot_checkpoint_mixed_attn, bool):
            raise TypeError("mot_checkpoint_mixed_attn must be a bool")
        if self.has_online_vlm and self.action_vlm_context_width is None:
            raise ValueError("InternW0 online VLM requires action_vlm_context_width")

    @cached_property
    def input_geometry(self) -> GeometrySpec:
        """Share only the immutable geometry across readers and spawn workers."""
        return self.build_spec().geometry

    @cached_property
    def resolved_action_vlm_encoder(self) -> Optional[QwenVLEncoderConfig]:
        """Normalize direct mapping inputs without changing the structured YAML schema."""
        encoder = self.action_vlm_encoder
        if isinstance(encoder, Mapping):
            return QwenVLEncoderConfig(**encoder)
        if encoder is not None and not isinstance(encoder, QwenVLEncoderConfig):
            raise TypeError("action_vlm_encoder must be a QwenVLEncoderConfig or mapping")
        return encoder

    @property
    def has_online_vlm(self) -> bool:
        encoder = self.resolved_action_vlm_encoder
        return encoder is not None and bool(encoder.model_path)

    def provider_kwargs(self) -> dict[str, int | bool]:
        """Forward only the fields that the topology provider consumes."""
        kwargs = {
            "condition_frames": self.condition_frames,
            "inference_steps": self.inference_steps,
            "proprio_dim": self.proprio_dim,
            "action_vlm_context_width": self.action_vlm_context_width,
            "cached_video_only": self.cached_video_only,
            "online_vlm": self.has_online_vlm,
        }
        return {name: value for name, value in kwargs.items() if value is not None}
