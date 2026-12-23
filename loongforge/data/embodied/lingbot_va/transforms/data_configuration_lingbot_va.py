# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LingBot-VA DataConfig for embodied typed configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from loongforge.models.embodied.composable.factory.lingbot_va.config import LingBotVAConfig
    from loongforge.training.torch_args import TrainingArgs


@dataclass(frozen=True)
class LingBotVADataConfig:
    """LingBot-VA data-processing config, mapped from YAML ``data:``."""

    dataset_path: Optional[str] = None
    empty_emb_path: Optional[str] = None
    obs_cam_keys: List[str] = field(default_factory=list)
    inverse_used_action_channel_ids: List[int] = field(default_factory=list)
    norm_q01: List[float] = field(default_factory=list)
    norm_q99: List[float] = field(default_factory=list)
    cfg_prob: float = 0.1
    env_type: str = "none"
    revision: str = "v2.1"
    video_backend: str = "pyav"
    action_dim: int = 30
    latent_dir_name: str = "latents"
    metadata_filename: str = "info.json"
    allow_missing_lerobot: bool = False
    pad_to_multiple: int = 1


def resolve_lingbot_va_composable_model_config(
    training_args: Optional[TrainingArgs],
    model_cfg: LingBotVAConfig,
    data_cfg: LingBotVADataConfig,
) -> LingBotVAConfig:
    """Reject a model whose packed action width differs from the dataset's.

    The width is read from the built spec, so a YAML that omits
    ``model.geometry.action_dim`` is checked against the provider default.

    Raises:
        ValueError: If ``model.geometry.action_dim != data.action_dim``.
    """
    model_width = model_cfg.build_spec().geometry.action_dim
    if model_width != data_cfg.action_dim:
        raise ValueError(
            f"{model_cfg.model_type}: model.geometry.action_dim={model_width} differs from "
            f"data.action_dim={data_cfg.action_dim}; both name the packed action width"
        )
    return model_cfg
