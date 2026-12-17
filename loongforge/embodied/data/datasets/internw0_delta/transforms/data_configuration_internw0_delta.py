# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Typed data configuration for the native InternW0-Delta recipe."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from loongforge.embodied.data.datasets.transforms.utils.wan_text_cache import (
    DEFAULT_ROBOT_PROMPT,
    validate_prompt_template,
)

if TYPE_CHECKING:
    from loongforge.embodied.model.arch.factory.internw0_delta.config import InternW0DeltaConfig
    from loongforge.embodied.train.training_args import TrainingArgs

DEFAULT_ACTION_LOSS_POOL = "__weighted_default__"


@dataclass(frozen=True)
class InternW0DataConfig:
    """Fields owned by the native InternW0 data adapter."""

    # Episode-aware anchor is episode frame zero; anchor_offset is only used
    # by the legacy relative-offset sampler.
    num_video_frames: int = 9
    memory_anchor_offset: int = -8
    memory_recent_offset: int | None = None
    episode_aware_sampling: bool = True

    # Pixel preprocessing. Target height and width come from model.geometry.
    image_normalize_mode: str = "siglip"
    image_resize_strategy: str = "center_crop"
    image_resize_antialias: bool = True
    use_image_transform: bool = True
    libero_augmentation: bool | None = None
    camera_keys: tuple[str, ...] = ()
    video_concat: str = "auto"
    camera_resize_size: tuple[int, int] | None = None

    # Canonical action and proprioception contract.
    canonical_action_dim: int = 80
    canonical_proprio_dim: int = 80
    normalization_mode: str | None = None
    action_padding_strategy: str = "zero"
    norm_stats_path: str | None = None
    require_libero_state_fields: bool | None = None
    # Positional action-loss pool vectors follow the community's sorted family order.
    action_loss_pool_families: tuple[str, ...] = ()

    # Native pretraining uses an explicit source manifest.
    native_pretrain: bool = False
    native_posttrain_recipe: str | None = None
    native_posttrain_augmentation: bool = True
    # Apply the RoboTwin clean-prefix episode selection.
    robotwin_clean_episodes: bool = True

    # Frozen text and VLM cache contract.
    text_embedding_cache_dir: str | None = None
    text_embedding_cache_tag: str = "internw0"
    require_text_embedding_cache: bool = True
    text_cache_attend_zero_padding: bool = False
    vlm_cache_dir: str | None = None
    require_vlm_cache: bool | None = None
    vlm_cache_build_id: str | None = None
    # Workers emit compact CPU inputs for the model shell's online tower.
    defer_vlm_online_encoding: bool | None = None

    # Optional VAE cache. When absent, the model encodes the three pixel inputs.
    vae_cache_dir: str | None = None
    require_vae_cache: bool = False
    vae_cache_build_id: str | None = None
    # Optional dataset identity from the producer's community cache contract.
    cache_dataset_fingerprint: str | None = None
    cache_key_prefix: str = "sample"
    cache_validation_require_checksums: bool = True
    cache_max_cached_shards: int = 8

    # Posttraining T5 only. Pretraining uses the template in each source manifest.
    prompt_template: str = DEFAULT_ROBOT_PROMPT

    # Reference only. The parser does not serialize this field.
    model_cfg: Any = field(default=None, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        validate_prompt_template(self.prompt_template, field="data.prompt_template")
        if self.native_pretrain and self.prompt_template != DEFAULT_ROBOT_PROMPT:
            raise ValueError("Set prompt_template on each pretraining source in the manifest")
        if self.native_posttrain_recipe not in {None, "libero", "robotwin", "robodojo", "ebench", "ebench_joint_ee"}:
            raise ValueError(f"Unsupported InternW0 native posttrain recipe: {self.native_posttrain_recipe!r}")
        if self.native_pretrain and self.native_posttrain_recipe:
            raise ValueError("Select one InternW0 pretraining or posttraining recipe")
        libero = self.native_posttrain_recipe == "libero"
        defaults = {
            "memory_recent_offset": -32 if self.native_posttrain_recipe else -4,
            "libero_augmentation": libero and self.native_posttrain_augmentation,
            "normalization_mode": "min/max" if libero else "q99",
            "require_libero_state_fields": libero,
            "require_vlm_cache": not libero,
            "defer_vlm_online_encoding": libero,
        }
        for name, value in defaults.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)
        if self.native_pretrain and (self.libero_augmentation or self.require_libero_state_fields):
            raise ValueError("InternW0 native pretraining uses canonical fields and no LIBERO augmentation")
        if self.native_pretrain and (self.require_vae_cache or self.vae_cache_dir or self.vlm_cache_dir):
            raise ValueError("InternW0 native pretraining requires online visual features")
        if self.uses_bimanual_fields:
            if not self.norm_stats_path:
                raise ValueError("InternW0 native posttrain recipes require data.norm_stats_path")
            if self.libero_augmentation or self.require_libero_state_fields:
                raise ValueError("InternW0 native posttrain recipes do not use LIBERO fields or augmentation")
            if not self.camera_keys:
                keys = (
                    ("video.overlook_camera_view", "video.left_camera_view", "video.right_camera_view")
                    if (self.native_posttrain_recipe.startswith("ebench"))
                    else ("cam_high", "cam_left_wrist", "cam_right_wrist")
                )
                object.__setattr__(self, "camera_keys", tuple(f"observation.images.{key}" for key in keys))
            if self.camera_resize_size is None:
                object.__setattr__(self, "camera_resize_size", (240, 320))
            if self.video_concat == "auto":
                object.__setattr__(self, "video_concat", "robotwin")
            if self.video_concat != "robotwin" or len(self.camera_keys) != 3:
                raise ValueError("InternW0 native posttrain recipes require a three-view robotwin canvas")
        if self.camera_resize_size is not None and (
            len(self.camera_resize_size) != 2 or min(self.camera_resize_size) < 1
        ):
            raise ValueError("InternW0 camera_resize_size must contain two positive dimensions")
        if self.video_concat not in {
            "auto",
            "vertical",
            "robotwin",
            "single_masked",
            "single_repeat",
            "grid2x2",
            "head_right_wrist_masked",
            "head_left_wrist_masked",
        }:
            raise ValueError(f"Unsupported InternW0 video_concat: {self.video_concat!r}")
        if len(set(self.camera_keys)) != len(self.camera_keys):
            raise ValueError("InternW0 camera_keys must be unique")
        if self.num_video_frames < 2:
            raise ValueError("num_video_frames must be at least 2")
        if not self.episode_aware_sampling and self.memory_anchor_offset >= self.memory_recent_offset:
            raise ValueError("memory_anchor_offset must be earlier than memory_recent_offset")
        if self.memory_recent_offset >= 0:
            raise ValueError("memory_recent_offset must be negative")
        if self.canonical_action_dim <= 0 or self.canonical_proprio_dim <= 0:
            raise ValueError("canonical action and proprio widths must be positive")
        if self.action_padding_strategy not in {"zero", "repeat_last", "none"}:
            raise ValueError("action_padding_strategy must be one of zero, repeat_last, none")
        if self.cache_max_cached_shards <= 0:
            raise ValueError("cache_max_cached_shards must be positive")
        families = self.action_loss_pool_families
        invalid_name = any(not isinstance(name, str) or not name.strip() for name in families)
        if invalid_name or len(set(families)) != len(families):
            raise ValueError("InternW0 action_loss_pool_families must contain unique non-empty names")
        object.__setattr__(self, "action_loss_pool_families", tuple(sorted(families)))

    @property
    def uses_bimanual_fields(self) -> bool:
        """Whether the recipe uses the bimanual state/action field query hook."""
        return self.native_posttrain_recipe in {"robotwin", "robodojo", "ebench", "ebench_joint_ee"}

    @property
    def uses_bimanual_augmentation(self) -> bool:
        """Whether the bimanual recipe augments the training views."""
        return (
            self.native_posttrain_augmentation
            and self.uses_bimanual_fields
            and self.native_posttrain_recipe != "ebench"
        )

    @property
    def action_loss_pool_order(self) -> tuple[str, ...]:
        """Fixed columns for weighted-cell reduction, including the historical single pool."""
        return self.action_loss_pool_families or (DEFAULT_ACTION_LOSS_POOL,)


def validate_internw0_runtime_config(
    training_args: Optional[TrainingArgs],
    model_cfg: InternW0DeltaConfig,
    data_cfg: InternW0DataConfig,
) -> None:
    """Pure config check shared by ``parser.py`` and ``build_internw0_delta_dataset`` (no disk I/O).

    Preserves pretrain manifest per-source version resolution by skipping
    ``training_args.lerobotdataset_version`` checks when ``data_cfg.native_pretrain`` is enabled.
    """
    if training_args is not None and training_args.streaming:
        if data_cfg.native_pretrain:
            raise ValueError("InternW0 native pretraining requires episode-aware map-style readers")
        raise ValueError(
            "internw0_delta requires map-style sampling because anchor/recent "
            "frames and their padding masks are part of one sample"
        )

    geometry = model_cfg.input_geometry
    ratio = geometry.action_video_freq_ratio
    last_offset = (data_cfg.num_video_frames - 1) * ratio
    if data_cfg.require_libero_state_fields:
        if not data_cfg.episode_aware_sampling or -data_cfg.memory_recent_offset != geometry.action_horizon:
            raise ValueError("InternW0 LIBERO recent offset must match action_horizon with episode-aware sampling")
        if last_offset != geometry.action_horizon:
            raise ValueError(
                "InternW0 LIBERO video window must cover model.geometry.action_horizon. "
                f"Got last video offset {last_offset} and action_horizon {geometry.action_horizon}."
            )

    # The aggregate geometry includes two separately encoded one-latent memories.
    window_frames = geometry.num_frames - 2 * geometry.vae_temporal_stride
    if (data_cfg.native_pretrain or data_cfg.native_posttrain_recipe) and data_cfg.num_video_frames != window_frames:
        raise ValueError(
            f"InternW0 requires data.num_video_frames={window_frames} for this geometry, "
            f"got {data_cfg.num_video_frames}"
        )
    if data_cfg.native_pretrain:
        if geometry.action_horizon // ratio + 1 != data_cfg.num_video_frames:
            raise ValueError("InternW0 pretraining window disagrees with action_horizon and action_video_freq_ratio")
        return

    version = training_args.lerobotdataset_version if training_args is not None else None
    if version is not None:
        if data_cfg.uses_bimanual_fields and version not in ("v2.0", "v2.1"):
            raise ValueError("InternW0 native posttrain field layouts currently require a v2 reader")
        # Native v2 posttraining readers cannot supply inline VLM features.
        if (version in ("v2.0", "v2.1") and data_cfg.native_posttrain_recipe
                and model_cfg.action_vlm_context_width is not None
                and data_cfg.require_vlm_cache and not data_cfg.vlm_cache_dir):
            raise ValueError("InternW0 native v2 posttraining with require_vlm_cache needs data.vlm_cache_dir")
        if version not in ("v2.0", "v2.1", "v3.0"):
            raise ValueError(f"Unsupported lerobotdataset_version: {version!r}")


def validate_internw0_local_paths(model_cfg: InternW0DeltaConfig, data_cfg: InternW0DataConfig) -> None:
    """Verify host filesystem existence of explicitly configured local VLM weights."""
    if model_cfg.action_vlm_context_width is None:
        return
    encoder = model_cfg.resolved_action_vlm_encoder
    model_path = encoder.model_path if encoder is not None else None
    if model_path and not data_cfg.require_vlm_cache:
        local_path = Path(model_path).expanduser()
        if (local_path.is_absolute() or model_path.startswith(("./", "../"))) and not local_path.is_dir():
            raise FileNotFoundError(f"InternW0 VLM weights directory does not exist: {local_path}")


def resolve_internw0_model_config(
    training_args: Optional[TrainingArgs],
    model_cfg: InternW0DeltaConfig,
    data_cfg: InternW0DataConfig,
    *,
    check_local_paths: bool = True,
) -> InternW0DeltaConfig:
    """Resolve which frozen encoders the training input contract needs."""
    if model_cfg.model_type != "internw0_delta":
        raise ValueError(
            "InternW0 schema requires model.model_type='internw0_delta', "
            f"got {model_cfg.model_type!r}"
        )

    has_visual_cache = data_cfg.require_vae_cache or data_cfg.vae_cache_dir or data_cfg.vlm_cache_dir
    if data_cfg.libero_augmentation and has_visual_cache:
        raise ValueError("InternW0 LIBERO augmentation requires online visual features for the augmented pixels")
    if data_cfg.uses_bimanual_augmentation and has_visual_cache:
        raise ValueError("InternW0 native posttrain augmentation requires online visual features")
    if model_cfg.action_vlm_context_width is not None:
        encoder = model_cfg.resolved_action_vlm_encoder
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
        recipe = data_cfg.native_posttrain_recipe
        if recipe and not data_cfg.require_vlm_cache and not (model_path or data_cfg.vlm_cache_dir):
            raise ValueError(
                f"InternW0 {recipe.upper()} requires model.action_vlm_encoder.model_path or data.vlm_cache_dir"
            )

    resolved = replace(
        model_cfg,
        cached_video_only=data_cfg.require_vae_cache,
        action_vlm_encoder=None if data_cfg.require_vlm_cache else model_cfg.resolved_action_vlm_encoder,
    )
    validate_internw0_runtime_config(training_args, resolved, data_cfg)
    if check_local_paths:
        validate_internw0_local_paths(resolved, data_cfg)
    return resolved
