# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Data source settings and cross-checks for the paired VAP recipe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap import WallWm20VapConfig
    from loongforge.training.torch_args import TrainingArgs

__all__ = ["WallWm20VapDataConfig", "resolve_vap_model_config"]


@dataclass(frozen=True)
class WallWm20VapDataConfig:
    """Describe the source before any chunk rebasing or normalization."""

    backend: str = "x2robot_v2"
    future_length: int = 32
    norm_stats_path: str | None = None
    augment: bool = True
    synthetic_size: int = 1024

    def __post_init__(self) -> None:
        if self.backend not in ("x2robot_v2", "synthetic_wall_wm_2_0_vap"):
            raise ValueError(f"Unsupported VAP data backend {self.backend!r}")
        if type(self.future_length) is not int or self.future_length <= 0:
            raise ValueError("future_length must be a positive number of RGB frames")
        if type(self.augment) is not bool or type(self.synthetic_size) is not int or self.synthetic_size <= 0:
            raise ValueError("Expected boolean augment and positive integer synthetic_size")


def resolve_vap_model_config(
    training_args: TrainingArgs | None,
    model_cfg: WallWm20VapConfig,
    data_cfg: WallWm20VapDataConfig,
) -> WallWm20VapConfig:
    """Catalog resolver. The reader supplies future frames without the current I."""
    if model_cfg.model_type != "wall_wm_2_0_vap":
        raise ValueError("VAP requires model_type='wall_wm_2_0_vap'")
    geometry = model_cfg.input_geometry
    if data_cfg.future_length != geometry.num_frames - 1:
        raise ValueError(f"future_length must match the {geometry.num_frames - 1} future RGB frames")
    if training_args is not None and data_cfg.backend == "x2robot_v2":
        if not (training_args.resume or training_args.pretrained_checkpoint or model_cfg.model_id):
            raise ValueError("VAP training needs a frozen VAE from --pretrained-checkpoint, --resume or model.model_id")
        if model_cfg.text_encoder_backend == "qwen35_cache" and not model_cfg.text_feature_cache_path:
            raise ValueError("Real VAP datasets require model.text_feature_cache_path or an online text encoder")
    return model_cfg
