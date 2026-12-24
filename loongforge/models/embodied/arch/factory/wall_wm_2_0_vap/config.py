# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Typed configuration for paired I-A-V-A-V training."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, fields
from functools import cached_property, wraps
from typing import Any, ClassVar

import torch

from ...geometry import GeometrySpec
from ...spec.overrides import resolve_geometry
from ..families import VideoStreamFamilyConfig

__all__ = ["PtfConfig", "WallWm20VapConfig"]


VAP_VIEWS = 3
CAMERA_ID_VOCAB_SIZE = 64
MEMORY_GRID = (8, 10)
MEMORY_TOKENS_PER_SLOT = math.prod(MEMORY_GRID)


def _geometry_overrides(geometry: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize YAML patch sizes without accepting bools or fractional dimensions."""
    overrides = dict(geometry or {})
    for key, value in overrides.items():
        if key == "patch_size":
            if not isinstance(value, (tuple, list)) or any(type(x) is not int for x in value):
                raise ValueError("patch_size must be a sequence of integers")
            overrides[key] = tuple(value)
        elif type(value) is not int:
            raise ValueError(f"geometry.{key} must be an integer")
    return overrides


def resolve_vap_geometry(geometry: Mapping[str, Any] | None, *, video_frames_per_chunk: int,
                         action_steps_per_chunk: int) -> GeometrySpec:
    """Resolve a single-camera window from raw frame and action lengths."""
    if type(video_frames_per_chunk) is not int or video_frames_per_chunk <= 0:
        raise ValueError("video_frames_per_chunk must be a positive integer")
    if type(action_steps_per_chunk) is not int or action_steps_per_chunk <= 0:
        raise ValueError("action_steps_per_chunk must be a positive integer")
    if action_steps_per_chunk % video_frames_per_chunk:
        raise ValueError("action_steps_per_chunk must be divisible by video_frames_per_chunk")
    defaults = dict(frame_height=256, frame_width=320, num_frames=1 + 2 * video_frames_per_chunk,
                    latent_channels=48, action_horizon=2 * action_steps_per_chunk,
                    action_video_freq_ratio=action_steps_per_chunk, action_dim=20)
    grid = resolve_geometry("wall_wm_2_0_vap", defaults, _geometry_overrides(geometry))
    if grid.num_frames != defaults["num_frames"]:
        raise ValueError("num_frames must cover I and two video chunks")
    if grid.action_horizon != defaults["action_horizon"]:
        raise ValueError("action_horizon must cover two action chunks")
    return grid


def validate_vap_geometry(grid: GeometrySpec, memory_slots: int) -> None:
    """Check the VAE, paired action and memory pooling requirements."""
    if grid.num_views != 1 or grid.prefix_latent_frames or grid.align_to != 1:
        raise ValueError("VAP geometry requires one unpadded camera window without a latent prefix")
    if grid.patch_size != (1, 2, 2) or (grid.window_latent_frames - 1) % 2 or grid.window_latent_frames <= 1:
        raise ValueError("Expected two equal nonempty future latent chunks with patch_size (1, 2, 2)")
    if (grid.vae_temporal_stride, grid.vae_spatial_stride, grid.latent_channels) != (4, 16, 48):
        raise ValueError("VAP requires Wan VAE38 geometry with strides (4, 16) and 48 channels")
    if grid.action_dim != 20 or grid.num_chunks != 2 or grid.action_horizon % (grid.num_frames - 1):
        raise ValueError("VAP requires two 20D action chunks with a whole number of actions per frame")
    if type(memory_slots) is not int or memory_slots < 0:
        raise ValueError("memory_slots must be a non-negative integer")
    if memory_slots and any(pool > src for pool, src in zip(MEMORY_GRID, grid.patch_grid[1:])):
        raise ValueError("The memory grid cannot exceed the main video patch grid")


@dataclass(frozen=True)
class PtfConfig:
    """Training-only perturbations. A zero probability consumes no RNG."""

    ar_loss_scale: float = 2.0
    memory_history_dropout_probability: float = 0.0
    action_prefix_noise_probability: float = 0.0
    action_prefix_noise_std: float = 0.03
    action_prefix_noise_std_choices: tuple[float, ...] = ()
    action_prefix_noise_exclude_dims: tuple[int, ...] = (9, 19)
    action_prefix_noise_warmup_steps: int = 0
    action_prefix_embedding_dropout_sample_probability: float = 0.0
    action_prefix_embedding_dropout_rate: float = 0.0
    action_prefix_embedding_dropout_warmup_steps: int = 0

    def __post_init__(self) -> None:
        for name, value in (("ar_loss_scale", self.ar_loss_scale),
                            ("action_prefix_noise_std", self.action_prefix_noise_std)):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"ptf.{name} must be finite and non-negative")
        for name, value in (("memory_history_dropout_probability", self.memory_history_dropout_probability),
                            ("action_prefix_embedding_dropout_rate", self.action_prefix_embedding_dropout_rate)):
            if type(value) not in (int, float) or not 0 <= value < 1:
                raise ValueError(f"ptf.{name} must be in [0, 1)")
        for name, value in (
            ("action_prefix_noise_probability", self.action_prefix_noise_probability),
            ("action_prefix_embedding_dropout_sample_probability",
             self.action_prefix_embedding_dropout_sample_probability),
        ):
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"ptf.{name} must be in [0, 1]")
        if bool(self.action_prefix_embedding_dropout_sample_probability) != bool(
                self.action_prefix_embedding_dropout_rate):
            raise ValueError("Embedding dropout needs both a positive rate and sample probability")
        steps = (self.action_prefix_noise_warmup_steps, self.action_prefix_embedding_dropout_warmup_steps)
        if any(type(n) is not int or n < 0 for n in steps):
            raise ValueError("Prefix warmups must be non-negative integer steps")
        dims = self.action_prefix_noise_exclude_dims
        if any(type(i) is not int or not 0 <= i < 20 for i in dims) or len(set(dims)) != len(dims):
            raise ValueError("Expected unique excluded action dimensions in [0, 20)")
        if self.action_prefix_noise_probability and not self.action_prefix_noise_std:
            raise ValueError("Enabled prefix noise needs a positive std")
        choices = self.action_prefix_noise_std_choices
        if any(type(s) not in (int, float) or not math.isfinite(s) or s <= 0 for s in choices):
            raise ValueError("ptf.action_prefix_noise_std_choices must be finite and positive")
        if len(set(choices)) != len(choices):
            raise ValueError("Prefix std choices must be unique")


@dataclass(frozen=True)
class _VapConfigFields(VideoStreamFamilyConfig):
    """Typed recipe fields used by OmegaConf and the frozen configuration constructor."""

    camera_count: ClassVar[int] = VAP_VIEWS
    model_type: str = "wall_wm_2_0_vap"
    # Published checkpoints carry their own VAE. Only use model_id for a standalone Wan VAE.
    model_id: str = ""
    dtype: str = "float32"
    text_encoder_backend: str = "qwen35_cache"
    qwen35_model_path: str | None = None
    qwen35_model_id: str = "2384e8ef3084e64f12056620249e011609a2cfa813227ad3c8b9050bc68d1474"
    qwen35_encode_micro_batch: int = 16
    text_feature_cache_path: str | None = None
    text_feature_cache_id: str | None = None
    action_loss_dimension_weights: tuple[float, ...] = ()
    disable_train_autocast: bool = True
    mot_checkpoint_mixed_attn: bool = False
    compile_blocks: bool = False
    tokenizer_max_len: int = 512
    text_capacity: int = 64
    video_frames_per_chunk: int = 16
    action_steps_per_chunk: int = 32
    robust_a0: bool = False
    first_frame_memory_enabled: bool = False
    history_offsets: tuple[int, ...] = ()

    ptf: dict[str, Any] = field(default_factory=dict)
    text_feature_hidden_dim: int = 4096
    rope_axes_dim: tuple[int, ...] = (8, 36, 42, 42)


@dataclass(frozen=True, init=False)
class WallWm20VapConfig(_VapConfigFields):
    """The cache length and the attention prefix capacity can differ.

    Geometry describes one camera. History offsets are in control steps,
    relative to the current observation, and exclude the episode anchor.
    """

    @wraps(_VapConfigFields.__init__)
    def __init__(self, *args, **kwargs):
        # The frozen dataclass still shares nested mappings with its caller unless
        # we snapshot them before caching geometry and resolving the training recipe.
        def snapshot(name: str, value: Any) -> Any:
            if name in ("history_offsets", "action_loss_dimension_weights", "rope_axes_dim"):
                if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
                    raise ValueError(f"{name} must be a sequence of numbers")
                return tuple(value)
            return deepcopy(value) if isinstance(value, Mapping) else value

        if args:
            args = list(args)
            for i, item in enumerate(fields(_VapConfigFields)[:len(args)]):
                args[i] = snapshot(item.name, args[i])
        super().__init__(*args, **{key: snapshot(key, value) for key, value in kwargs.items()})
        self._validate()

    def _validate(self) -> None:
        if self.dtype not in ("float32", "fp32"):
            raise ValueError("VAP requires float32 model weights before distributed wrapping")
        if type(self.mot_checkpoint_mixed_attn) is not bool or type(self.compile_blocks) is not bool:
            raise ValueError("VAP checkpoint and compile switches must be booleans")
        if self.text_encoder_backend not in ("qwen35_cache", "qwen35_online"):
            raise ValueError("Unsupported VAP text_encoder_backend")
        if self.text_encoder_backend == "qwen35_online":
            if not self.qwen35_model_path or not self.qwen35_model_id or self.text_feature_cache_path:
                raise ValueError("Online Qwen requires a model path and identity without a text cache path")
        elif self.qwen35_model_path:
            raise ValueError("qwen35_model_path requires qwen35_online")
        for name, value in (("qwen35_encode_micro_batch", self.qwen35_encode_micro_batch),
                            ("tokenizer_max_len", self.tokenizer_max_len)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.text_feature_cache_path and not self.text_feature_cache_id:
            raise ValueError("text_feature_cache_path requires text_feature_cache_id")
        weights = self.action_loss_dimension_weights
        if weights:
            if len(weights) != 20 or any(type(w) not in (int, float) for w in weights):
                raise ValueError("Expected 20 finite positive action loss dimension weights")
            values = torch.tensor(weights, dtype=torch.float32, device="cpu")
            if not (torch.isfinite(values) & (values > 0)).all():
                raise ValueError("Expected 20 finite positive action loss dimension weights in float32")
        if type(self.text_capacity) is not int or not 0 < self.text_capacity <= self.tokenizer_max_len:
            raise ValueError("text_capacity must be in [1, tokenizer_max_len]")
        if type(self.first_frame_memory_enabled) is not bool or type(self.robust_a0) is not bool:
            raise ValueError("first_frame_memory_enabled and robust_a0 must be booleans")
        offsets = self.history_offsets
        if offsets and not self.first_frame_memory_enabled:
            raise ValueError("history_offsets require first_frame_memory_enabled")
        if any(type(d) is not int or d <= 0 for d in offsets) or offsets != tuple(sorted(set(offsets))):
            raise ValueError("history_offsets must be strictly increasing positive control steps")
        if self.ptf_config.memory_history_dropout_probability and not offsets:
            raise ValueError("History dropout requires history_offsets")
        # Stream sections are flattened before provider kwargs are applied.
        unknown = set(self.streams) - {"video_text", "action"}
        if unknown:
            raise ValueError(f"Unknown VAP streams: {sorted(unknown)}")
        if "steps_per_chunk" in self.streams.get("action", {}):
            raise ValueError("Use action_steps_per_chunk outside streams.action")
        # Snapshot the input geometry before a reader opens any files.
        validate_vap_geometry(self.input_geometry, self.memory_slots)

    @cached_property
    def ptf_config(self) -> PtfConfig:
        """Resolve YAML overrides to an immutable policy before they enter the spec."""
        try:
            values = dict(self.ptf)
            for key in ("action_prefix_noise_std_choices", "action_prefix_noise_exclude_dims"):
                if key in values:
                    values[key] = tuple(values[key])
            return PtfConfig(**values)
        except TypeError as exc:
            raise ValueError(f"Invalid ptf configuration: {exc}") from exc

    @property
    def flex_kernel_options(self) -> dict[str, int] | None:
        """Use tiles that divide the published 64-token attention blocks."""
        if self.attention_backend != "flex" or self.attention_block_size != 64:
            return None
        return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_M1=32, BLOCK_N1=64, BLOCK_M2=64, BLOCK_N2=32, num_stages=1)

    @property
    def require_vae_weights(self) -> bool:
        """Only a standalone VAE path requires weights before loading the joint checkpoint."""
        return bool(self.model_id)

    def provider_kwargs(self) -> dict[str, Any]:
        """Only send topology arguments. The shell owns the actual observation ages."""
        return dict(
            geometry=self.input_geometry, text_capacity=self.text_capacity,
            memory_slots=self.memory_slots, robust_a0=self.robust_a0,
            text_feature_hidden_dim=self.text_feature_hidden_dim,
            action_loss_dimension_weights=self.action_loss_dimension_weights,
            online_text=self.text_encoder_backend == "qwen35_online",
            rope_axes_dim=self.rope_axes_dim,
            ptf=self.ptf_config,
        )

    @cached_property
    def input_geometry(self) -> GeometrySpec:
        """Share one immutable camera grid with data readers and the model provider."""
        return resolve_vap_geometry(self.geometry, video_frames_per_chunk=self.video_frames_per_chunk,
                                    action_steps_per_chunk=self.action_steps_per_chunk)

    @cached_property
    def memory_slots(self) -> int:
        """One episode anchor followed by the selected history offsets."""
        return 1 + len(self.history_offsets) if self.first_frame_memory_enabled else 0
