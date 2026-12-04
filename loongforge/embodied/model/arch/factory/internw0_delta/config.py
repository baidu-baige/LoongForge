# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""InternW0-Delta's typed model configuration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Optional, TYPE_CHECKING

from ..families import DualStreamWanConfig

if TYPE_CHECKING:
    from loongforge.embodied.data.datasets.internw0_delta.transforms.data_configuration_internw0_delta import (
        InternW0DataConfig,
    )

__all__ = ["InternW0DeltaConfig", "InternW0VlmEncoderConfig"]


@dataclass
class InternW0VlmEncoderConfig:
    """Serializable options for the rank-local frozen online tower."""

    model_path: Optional[str] = None
    trust_remote_code: bool = False
    prompt: Optional[str] = None
    vlm_batch_size: int = 0
    max_pixels: int = 65536
    prompt_cache_size: int = 256
    precompute_metadata: bool = False

    def __post_init__(self) -> None:
        self.model_path = (self.model_path or "").strip() or None
        if self.vlm_batch_size < 0 or self.prompt_cache_size < 0 or self.max_pixels <= 0:
            raise ValueError("InternW0 VLM batch/cache sizes must be non-negative and max_pixels positive")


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
    """

    default_dataset_strategy: ClassVar[str] = "internw0_delta"
    model_type: str = "internw0_delta"
    condition_frames: Optional[int] = None
    inference_steps: Optional[int] = None
    proprio_dim: Optional[int] = None
    action_vlm_context_width: Optional[int] = None
    action_vlm_encoder: Optional[InternW0VlmEncoderConfig] = field(default=None, metadata={"provider": False})
    vae_weight_path: Optional[str] = field(default=None, metadata={"provider": False})
    require_vae_weights: bool = field(default=False, metadata={"provider": False})
    # The reference BF16 recipe uses explicitly cast model tensors.
    disable_train_autocast: bool = field(default=True, metadata={"provider": False})
    mot_checkpoint_mixed_attn: bool = field(default=False, metadata={"provider": False})

    def __post_init__(self) -> None:
        if isinstance(self.action_vlm_encoder, Mapping):
            object.__setattr__(self, "action_vlm_encoder", InternW0VlmEncoderConfig(**self.action_vlm_encoder))
        if self.has_online_vlm and self.action_vlm_context_width is None:
            raise ValueError("InternW0 online VLM requires action_vlm_context_width")

    @property
    def has_online_vlm(self) -> bool:
        return self.action_vlm_encoder is not None and bool(self.action_vlm_encoder.model_path)


def validate_internw0_training_data(model_cfg: InternW0DeltaConfig, data_cfg: InternW0DataConfig) -> None:
    """Validate feature sources against the selected InternW0 training recipe."""
    has_visual_cache = data_cfg.require_vae_cache or data_cfg.vae_cache_dir or data_cfg.vlm_cache_dir
    if data_cfg.libero_augmentation and has_visual_cache:
        raise ValueError("InternW0 LIBERO augmentation requires online visual features for the augmented pixels")
    if data_cfg.uses_bimanual_augmentation and has_visual_cache:
        raise ValueError("InternW0 native posttrain augmentation requires online visual features")
    if model_cfg.action_vlm_context_width is None:
        return

    encoder = model_cfg.action_vlm_encoder
    model_path = encoder.model_path if encoder is not None else None
    if data_cfg.native_pretrain and (data_cfg.require_vlm_cache or not model_path):
        raise ValueError("InternW0 native pretraining requires online VLM with model.action_vlm_encoder.model_path")
    if data_cfg.uses_bimanual_augmentation and (data_cfg.require_vlm_cache or not model_path):
        raise ValueError("InternW0 native posttrain augmentation requires online VLM")
    if data_cfg.libero_augmentation:
        if data_cfg.require_vlm_cache:
            raise ValueError("InternW0 LIBERO augmentation requires data.require_vlm_cache=false for online VLM")
        if not model_path:
            raise ValueError("InternW0 LIBERO augmentation requires model.action_vlm_encoder.model_path")
    if data_cfg.native_posttrain_recipe == "libero" and not data_cfg.require_vlm_cache:
        if not (model_path or data_cfg.vlm_cache_dir):
            raise ValueError("InternW0 LIBERO requires model.action_vlm_encoder.model_path or data.vlm_cache_dir")
    if model_path and not data_cfg.require_vlm_cache:
        local_path = Path(model_path).expanduser()
        if (local_path.is_absolute() or model_path.startswith(("./", "../"))) and not local_path.is_dir():
            raise FileNotFoundError(f"InternW0 VLM weights directory does not exist: {local_path}")
