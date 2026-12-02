# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""InternW0-Delta's typed model configuration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional

from ..families import DualStreamWanConfig

__all__ = ["InternW0DeltaConfig", "InternW0VlmEncoderConfig"]


@dataclass
class InternW0VlmEncoderConfig:
    """Serializable options for the trainer-owned frozen online encoder."""

    model_path: Optional[str] = None
    source_root: Optional[str] = None
    trust_remote_code: bool = True
    prompt: Optional[str] = None
    vlm_batch_size: int = 0
    max_pixels: int = 65536
    prompt_cache_size: int = 256
    precompute_metadata: bool = False

    def __post_init__(self) -> None:
        if self.vlm_batch_size < 0 or self.prompt_cache_size < 0 or self.max_pixels <= 0:
            raise ValueError("InternW0 VLM batch/cache sizes must be non-negative and max_pixels positive")


@dataclass(frozen=True)
class _InternW0DeltaShellConfig(DualStreamWanConfig):
    """Shell-only runtime options excluded from the structural provider."""

    action_vlm_encoder: Optional[InternW0VlmEncoderConfig] = None
    vae_weight_path: Optional[str] = None
    require_vae_weights: bool = False
    # The reference DeepSpeed BF16 recipe uses explicitly cast model tensors
    # and leaves Accelerator's native autocast disabled.
    disable_train_autocast: bool = True
    mot_checkpoint_mixed_attn: bool = False
    grad_clip_in_fp32: bool = True


@dataclass(frozen=True)
class InternW0DeltaConfig(_InternW0DeltaShellConfig):
    """``--model-name internw0_delta``.

    Attributes:
        condition_frames: The three clean frames (anchor, recent, current).
            None uses the provider default.
        inference_steps: Denoising steps for the action stream at eval time.
        proprio_dim: Width of the raw proprioception vector.
        action_vlm_context_width: Frozen VLM hidden width for cached action
            conditioning. None uses the shared T5 context.
    """

    model_type: str = "internw0_delta"
    condition_frames: Optional[int] = None
    inference_steps: Optional[int] = None
    proprio_dim: Optional[int] = None
    action_vlm_context_width: Optional[int] = None

    def __post_init__(self) -> None:
        if isinstance(self.action_vlm_encoder, Mapping):
            object.__setattr__(self, "action_vlm_encoder", InternW0VlmEncoderConfig(**self.action_vlm_encoder))
        if self.has_online_vlm and self.action_vlm_context_width is None:
            raise ValueError("InternW0 online VLM requires action_vlm_context_width")

    @property
    def has_online_vlm(self) -> bool:
        return self.action_vlm_encoder is not None and bool(self.action_vlm_encoder.model_path)
