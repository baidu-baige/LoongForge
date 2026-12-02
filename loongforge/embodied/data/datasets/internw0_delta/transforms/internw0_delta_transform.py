# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Native InternW0-Delta per-sample transform."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from loongforge.embodied.data.datasets.transforms.base import BaseTransform
from loongforge.embodied.data.datasets.transforms.registry import (
    TransformBuilderContext,
    register_transform_builder,
)
from loongforge.embodied.data.datasets.transforms.utils.normalizer import Normalizer
from loongforge.embodied.data.datasets.transforms.utils.wan_text_cache import model_id_to_enc_id

from ..precomputed_cache import InternW0FeatureCache, load_cache_payload
from .internw0_delta_collator import RAW_VIDEO_KEYS, VAE_LATENT_KEYS
from .libero_augmentation import LiberoAugmentation
from .normalization import InternW0FieldNormalizer
from .posttrain_augmentation import PosttrainAugmentation
from .posttrain_fields import BIMANUAL_JOINT_SLICES

DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def _as_tensor(value: Any, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(dtype=dtype)
    return torch.as_tensor(value, dtype=dtype)


def _payload_value(payload: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Return the first present field from a cache payload."""
    for key in keys:
        if payload.get(key) is not None:
            return payload[key]
    return None


def _cache_stats_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return value


def _normalizer_from_stats(
    raw_stats: dict[str, Any] | None,
    mode: str,
) -> Normalizer | None:
    if not raw_stats or mode == "identity":
        return None
    stats = {key: _cache_stats_value(value) for key, value in raw_stats.items()}
    for key in ("q01", "q99", "min", "max", "mean", "std"):
        stats.setdefault(key, stats.get(f"global_{key}"))
    stats = {key: value for key, value in stats.items() if value is not None}
    mode = {"min/max": "min_max", "q01/q99": "q99", "z-score": "mean_std"}.get(mode, mode)
    return Normalizer(mode=mode, statistics=stats)


def _resize_center_crop(frame: torch.Tensor, height: int, width: int, *, antialias: bool = True) -> torch.Tensor:
    if frame.ndim != 3:
        raise ValueError(f"expected [C,H,W] frame, got {tuple(frame.shape)}")
    current_height, current_width = frame.shape[-2:]
    target_ratio = width / height
    current_ratio = current_width / current_height
    if current_ratio > target_ratio:
        crop_height = current_height
        crop_width = max(1, round(current_height * target_ratio))
    else:
        crop_width = current_width
        crop_height = max(1, round(current_width / target_ratio))
    start_height = (current_height - crop_height) // 2
    start_width = (current_width - crop_width) // 2
    cropped = frame[
        :,
        start_height : start_height + crop_height,
        start_width : start_width + crop_width,
    ]
    return F.interpolate(
        cropped.unsqueeze(0),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
        antialias=antialias,
    ).squeeze(0)


def _rgb_as_float(pixels: torch.Tensor, *, byte_range: bool) -> torch.Tensor:
    """Keep uint8 range information even when all pixels are zero or one."""
    is_byte = pixels.dtype == torch.uint8
    pixels = pixels.to(dtype=torch.float32)
    is_unit = not is_byte and pixels.numel() > 0 and float(pixels.max()) <= 1.0
    if byte_range:
        return pixels * 255.0 if is_unit else pixels
    return pixels if is_unit else pixels / 255.0


def _vlm_current_frames(
    data: Mapping[str, Any],
    augmentation: LiberoAugmentation | None = None,
) -> torch.Tensor:
    """Return raw current RGB views as ``[1, 1, V, C, H, W]``."""
    images = data.get("vlm_current_images")
    if images is None:
        image_keys = sorted(
            key for key in data if key.startswith("observation.images.") and not key.endswith("_is_pad")
        )
        if not image_keys:
            raise ValueError("InternW0 online VLM encoding requires observation images")
        images = torch.stack(
            [_rgb_as_float(_current_image_frame(data[key], name=key), byte_range=True) for key in image_keys],
            dim=0,
        )
    else:
        images = torch.as_tensor(images)
        if images.ndim == 3:
            images = images.unsqueeze(0)
        if images.ndim != 4:
            raise ValueError(f"InternW0 vlm_current_images must have shape [V,C,H,W], got {tuple(images.shape)}")
        images = _rgb_as_float(images, byte_range=True)
    if augmentation is not None:
        names = _vlm_current_view_names(data, len(images)).split("|")
        images = augmentation.vlm_frames(images, names)
    return images.unsqueeze(0).unsqueeze(0)


def _vlm_current_view_names(data: Mapping[str, Any], views: int) -> str:
    """Preserve the community camera names used in understanding prompts."""
    value = data.get("vlm_current_view_names", data.get("video_canvas_view_names"))
    if value is None:
        names = sorted(
            key.removeprefix("observation.images.")
            for key in data
            if key.startswith("observation.images.") and not key.endswith("_is_pad")
        )
        value = "|".join(names) if len(names) == views else ""
    elif isinstance(value, (list, tuple)):
        value = "|".join(str(name) for name in value)
    if not isinstance(value, str):
        raise TypeError("InternW0 VLM camera names must be a string or sequence")
    if value and len([name for name in value.split("|") if name]) != views:
        raise ValueError("InternW0 VLM camera names must match the current view count")
    return value


def _vlm_current_valid_mask(data: Mapping[str, Any], views: int) -> torch.Tensor:
    """Build the current-frame view validity mask for an online encoder."""
    valid = torch.ones((1, 1, views), dtype=torch.bool)
    padding = data.get("vlm_current_view_is_pad")
    if padding is None:
        padding = data.get("image_is_pad")
        if padding is not None:
            padding = _as_tensor(padding, dtype=torch.bool).reshape(-1)
            if padding.numel() > 2:
                padding = padding[2].expand(views)
    if padding is None:
        image_keys = sorted(
            key for key in data if key.startswith("observation.images.") and not key.endswith("_is_pad")
        )
        if len(image_keys) == views and any(data.get(f"{key}_is_pad") is not None for key in image_keys):
            padding = []
            for key in image_keys:
                value = data.get(f"{key}_is_pad")
                if value is None:
                    padding.append(False)
                else:
                    value = _as_tensor(value, dtype=torch.bool).reshape(-1)
                    padding.append(bool(value[2 if value.numel() > 2 else 0]))
        else:
            return valid
    padding = _as_tensor(padding, dtype=torch.bool).reshape(-1)
    if padding.numel() == 1:
        padding = padding.expand(views)
    if padding.numel() != views:
        raise ValueError(
            "InternW0 VLM current-view padding must have one value or one "
            f"value per view, got {padding.numel()} for {views} views"
        )
    valid[0, 0] = ~padding
    return valid


def _split_vlm_encoder_output(value: Any) -> tuple[Any, Any]:
    if isinstance(value, Mapping):
        context = next(
            (
                value.get(key)
                for key in (
                    "vlm_context",
                    "vlm_context_cache",
                    "context",
                )
                if value.get(key) is not None
            ),
            None,
        )
        mask = next(
            (
                value.get(key)
                for key in (
                    "vlm_mask",
                    "vlm_mask_cache",
                    "mask",
                )
                if value.get(key) is not None
            ),
            None,
        )
        return context, mask
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return value[0], value[1]
    raise TypeError("InternW0 online VLM encoder must return a mapping with context/mask or a (context, mask) pair")


def _normalise_image(frame: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "identity":
        return frame
    if mode == "siglip":
        return frame * 2.0 - 1.0
    if mode == "imagenet":
        mean = frame.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = frame.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return (frame - mean) / std
    raise ValueError(f"Unsupported InternW0 image_normalize_mode: {mode!r}")


_ACTION_EE_START = 47
_ACTION_EE_END = 53
_GRIPPER_START = 56
_GRIPPER_END = 57
_STATE_JOINT_START = 40
_STATE_JOINT_END = 47
_STATE_EE_START = 47
_STATE_EE_POSITION_END = 50
_STATE_EE_ROTATION_END = 56


def _axis_angle_to_rotation_6d(axis_angle: torch.Tensor) -> torch.Tensor:
    """Use the community quaternion operation order, then take two columns."""
    if axis_angle.shape[-1] != 3:
        raise ValueError("InternW0 axis-angle values must have width 3")
    angles = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
    half = angles * 0.5
    small = angles.abs() < 1e-6
    ratio = torch.empty_like(angles)
    ratio[~small] = torch.sin(half[~small]) / angles[~small]
    ratio[small] = 0.5 - (angles[small] * angles[small]) / 48
    quaternion = torch.cat((torch.cos(half), axis_angle * ratio), dim=-1)
    r, i, j, k = quaternion.unbind(-1)
    scale = 2.0 / (quaternion * quaternion).sum(-1)
    # Column-first [R00,R10,R20,R01,R11,R21], with the source's arithmetic.
    return torch.stack(
        (
            1 - scale * (j * j + k * k),
            scale * (i * j + k * r),
            scale * (i * k - j * r),
            scale * (i * j - k * r),
            1 - scale * (i * i + k * k),
            scale * (j * k + i * r),
        ),
        dim=-1,
    )


def _scatter_canonical(
    value: torch.Tensor,
    width: int,
    assignments: tuple[tuple[int, int, int, int], ...],
    *,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter semantic source slices into the canonical robot canvas."""
    if width < 0:
        raise ValueError(f"{name} canonical width must be non-negative")
    output = value.new_zeros((*value.shape[:-1], width))
    dim_is_pad = torch.ones(width, dtype=torch.bool, device=value.device)
    used = torch.zeros(width, dtype=torch.bool, device=value.device)
    for source_start, source_end, target_start, target_end in assignments:
        if source_start < 0 or source_end <= source_start:
            raise ValueError(f"{name} has an invalid source slice")
        if target_start < 0 or target_end <= target_start:
            raise ValueError(f"{name} has an invalid target slice")
        if source_end > value.shape[-1]:
            raise ValueError(
                f"{name} source slice [{source_start}, {source_end}) exceeds input width {value.shape[-1]}"
            )
        if target_end > width:
            raise ValueError(f"{name} target slice [{target_start}, {target_end}) exceeds canonical width {width}")
        if source_end - source_start != target_end - target_start:
            raise ValueError(f"{name} source and target slices have different widths")
        if bool(used[target_start:target_end].any().item()):
            raise ValueError(f"{name} target slices overlap")
        output[..., target_start:target_end] = value[..., source_start:source_end]
        dim_is_pad[target_start:target_end] = False
        used[target_start:target_end] = True
    return output, dim_is_pad


def _canonical_action(
    value: torch.Tensor,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if value.shape[-1] == width:
        return value.clone(), torch.zeros(
            width,
            dtype=torch.bool,
            device=value.device,
        )
    if value.shape[-1] == 14:
        return _scatter_canonical(value, width, BIMANUAL_JOINT_SLICES, name="InternW0 bimanual action")
    if value.shape[-1] != 7:
        raise ValueError(
            "InternW0 action must be canonical 80D, bimanual 14D or LIBERO 7D "
            f"(position[3] + axis_angle[3] + gripper[1]), got width {value.shape[-1]}"
        )
    return _scatter_canonical(
        value,
        width,
        (
            (0, 6, _ACTION_EE_START, _ACTION_EE_END),
            (6, 7, _GRIPPER_START, _GRIPPER_END),
        ),
        name="InternW0 action",
    )


def _canonical_proprio(
    value: torch.Tensor,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if value.shape[-1] == width:
        return value.clone(), torch.zeros(
            width,
            dtype=torch.bool,
            device=value.device,
        )
    if value.shape[-1] == 14:
        return _scatter_canonical(value, width, BIMANUAL_JOINT_SLICES, name="InternW0 bimanual proprio")
    if value.shape[-1] == 7:
        return _scatter_canonical(
            value,
            width,
            ((0, 7, _STATE_JOINT_START, _STATE_JOINT_END),),
            name="InternW0 joint proprio",
        )
    if value.shape[-1] != 8:
        raise ValueError(
            "InternW0 proprio must be canonical 80D, LIBERO joint 7D, or "
            f"LIBERO EE/gripper 8D, got width {value.shape[-1]}"
        )
    converted = torch.cat(
        (
            value[..., :3],
            _axis_angle_to_rotation_6d(value[..., 3:6]),
            0.5 * (value[..., 6:7] - value[..., 7:8]),
        ),
        dim=-1,
    )
    return _scatter_canonical(
        converted,
        width,
        (
            (0, 3, _STATE_EE_START, _STATE_EE_POSITION_END),
            (3, 9, _STATE_EE_POSITION_END, _STATE_EE_ROTATION_END),
            (9, 10, _GRIPPER_START, _GRIPPER_END),
        ),
        name="InternW0 LIBERO proprio",
    )


def _normalizer_width(normalizer: Normalizer | None) -> int | None:
    if normalizer is None:
        return None
    for key in ("q01", "q99", "min", "max", "mean", "std"):
        value = normalizer.statistics.get(key)
        if isinstance(value, torch.Tensor):
            return int(value.numel())
    return None


def _map_and_normalise(
    value: torch.Tensor,
    normalizer: Normalizer | None,
    width: int,
    mapper,
    *,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply legacy raw stats or the community canonical stats contract."""
    raw_width = int(value.shape[-1])
    stats_width = _normalizer_width(normalizer)
    if stats_width is not None and stats_width not in {raw_width, width}:
        raise ValueError(
            f"{name} normalization statistics width {stats_width} does not match "
            f"raw width {raw_width} or canonical width {width}"
        )
    if normalizer is not None and stats_width == raw_width and raw_width != width:
        # Older local stats were computed before semantic scattering existed.
        value = normalizer.forward(value)
    value, dim_is_pad = mapper(value, width)
    if normalizer is not None and stats_width == width:
        value = normalizer.forward(value)
    value.masked_fill_(dim_is_pad, 0.0)
    return value, dim_is_pad


def _current_image_frame(value: Any, *, name: str) -> torch.Tensor:
    images = torch.as_tensor(value)
    if images.ndim == 4:
        current_index = 2 if images.shape[0] > 2 else 0
        return images[current_index]
    if images.ndim == 3:
        return images
    raise ValueError(
        f"InternW0 online VLM image {name} must have shape [T,C,H,W] or [C,H,W], got {tuple(images.shape)}"
    )


class InternW0KeyMappingTransform(BaseTransform):
    """Map one reader sample to the native InternW0 sample contract."""

    def __init__(
        self,
        model_cfg,
        data_cfg,
        dataset_stats=None,
        training: bool = True,
        vlm_online_encoder=None,
        defer_vlm_online_encoding: bool = False,
    ):
        super().__init__(apply_to=[], training=training)
        self.model_cfg = model_cfg
        self.data_cfg = data_cfg
        self.dataset_stats = dataset_stats or {}
        self._defer_vlm_online_encoding = bool(defer_vlm_online_encoding)
        # Explicit single-sample callers may still inject an encoder. Deferred
        # transforms must never retain it across a spawn-worker boundary.
        self._vlm_online_encoder = None if self._defer_vlm_online_encoding else vlm_online_encoder
        spec = model_cfg.build_spec()
        self.geometry = spec.geometry
        self.action_horizon = self.geometry.action_horizon
        self.action_dim = data_cfg.canonical_action_dim
        self.proprio_dim = data_cfg.canonical_proprio_dim
        self.text_width = spec.condition("text").width
        self.text_length = model_cfg.tokenizer_max_len
        self.vlm_width = (
            spec.condition("vlm").width
            if any(condition.name == "vlm" and condition.enabled for condition in spec.conditions)
            else None
        )
        self.norm_stats = {} if self.data_cfg.uses_bimanual_fields else dict(self.dataset_stats)
        if self.data_cfg.norm_stats_path and not self.data_cfg.uses_bimanual_fields:
            stats_path = Path(self.data_cfg.norm_stats_path).expanduser()
            if stats_path.parts[:2] == ("configs", "norm_stats"):
                # Repository recipes refer to their bundled stats under configs/.
                bundled_path = Path(__file__).resolve().parents[6] / stats_path
                if bundled_path.is_file():
                    stats_path = bundled_path
            with stats_path.open(encoding="utf-8") as handle:
                self.norm_stats.update(json.load(handle))
        self.field_normalizers = self._build_field_normalizers()
        self.action_normalizer = self._build_normalizer("action")
        self.proprio_normalizer = self._build_normalizer("observation.state")
        if self.data_cfg.require_libero_state_fields and self.data_cfg.normalization_mode != "identity":
            missing = sorted(
                {"action.default", "state.joint", "state.ee", "state.gripper"} - self.field_normalizers.keys()
            )
            if missing:
                raise ValueError(f"InternW0 LIBERO requires semantic field normalization stats; missing {missing}")
        self._feature_cache = InternW0FeatureCache(data_cfg)

    def _encode_online_vlm(
        self,
        data: Mapping[str, Any],
        prompt: str,
        augmentation: LiberoAugmentation | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        encoder = self._vlm_online_encoder
        if encoder is None:
            return None
        frames = _vlm_current_frames(data, augmentation)
        view_valid_mask = _vlm_current_valid_mask(data, int(frames.shape[2]))
        encode = getattr(encoder, "encode", None)
        if not callable(encode):
            encode = encoder
        if not callable(encode):
            raise TypeError("InternW0 vlm_online_encoder must be callable")
        kwargs = dict(frames=frames, prompts=[prompt], view_valid_mask=view_valid_mask)
        names = _vlm_current_view_names(data, int(frames.shape[2]))
        if names:
            signature = inspect.signature(encoder.forward if isinstance(encoder, torch.nn.Module) else encode)
            if "view_names" in signature.parameters or any(
                param.kind is inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()
            ):
                kwargs["view_names"] = [names]
        try:
            encoded = encode(**kwargs)
        except TypeError as exc:
            try:
                encoded = encode(frames, [prompt], view_valid_mask=view_valid_mask)
            except TypeError:
                raise exc
        context, mask = _split_vlm_encoder_output(encoded)
        if context is None or mask is None:
            raise ValueError("InternW0 online VLM encoder must return both context and mask")
        context = _as_tensor(context)
        mask = _as_tensor(mask, dtype=torch.bool)
        if context.ndim == 3 and context.shape[0] == 1:
            context = context.squeeze(0)
        if mask.ndim == 2 and mask.shape[0] == 1:
            mask = mask.squeeze(0)
        if context.ndim != 2 or context.shape[-1] != self.vlm_width:
            raise ValueError(
                f"InternW0 online VLM context must have shape [L,D] with D={self.vlm_width}, got {tuple(context.shape)}"
            )
        if mask.ndim != 1 or mask.shape[0] != context.shape[0]:
            raise ValueError(
                "InternW0 online VLM mask must have shape [L] matching context, "
                f"got {tuple(mask.shape)} for {tuple(context.shape)}"
            )
        return context, mask

    def _build_field_normalizers(self) -> dict[str, InternW0FieldNormalizer]:
        if self.data_cfg.normalization_mode == "identity":
            return {}
        result = {}
        for kind, names in (("action", ("default",)), ("state", ("default", "joint", "ee", "gripper"))):
            section = self.norm_stats.get(kind, {})
            if not isinstance(section, Mapping):
                continue
            for name in names:
                stats = section.get(name)
                if isinstance(stats, Mapping):
                    normalizer = InternW0FieldNormalizer(
                        stats,
                        self.data_cfg.normalization_mode,
                        passthrough=tuple(range(3, 9)) if name == "ee" else (),
                    )
                    if name == "default" and normalizer.scale.numel() == self.action_dim:
                        continue  # Full canonical stats retain the existing path.
                    result[f"{kind}.{name}"] = normalizer
        return result

    def _build_normalizer(self, key: str) -> Normalizer | None:
        section = self.norm_stats.get(key, self.norm_stats.get("state" if key == "observation.state" else key))
        if isinstance(section, Mapping):
            section = section.get("default", section)
            # Nested semantic stats are owned by the field normalizers.
            if any(isinstance(value, Mapping) for value in section.values()):
                return None
        return _normalizer_from_stats(section, self.data_cfg.normalization_mode)

    def _prompt(self, data: dict[str, Any]) -> str:
        task = str(data.get("prompt", data.get("task", "")))
        return task if task.startswith("A video recorded") else DEFAULT_PROMPT.format(task=task)

    def _images(
        self,
        data: dict[str, Any],
        augmentation: LiberoAugmentation | None = None,
        posttrain_augmentation: PosttrainAugmentation | None = None,
    ) -> tuple[dict[str, Any], torch.Tensor | None]:
        image_keys = sorted(
            key for key in data if key.startswith("observation.images.") and not key.endswith("_is_pad")
        )
        image_keys = list(data.get("internw0_camera_keys", image_keys))
        if augmentation is not None and image_keys != [
            "observation.images.image",
            "observation.images.wrist_image",
        ]:
            raise ValueError("LIBERO augmentation requires separate image and wrist_image cameras")
        if not image_keys:
            return {}, None
        max_views = 4 if self.data_cfg.native_pretrain else 3
        if len(image_keys) > max_views:
            raise ValueError(f"InternW0 supports at most {max_views} camera views, got {image_keys}")
        layout = self.data_cfg.video_concat
        if layout == "auto":
            layout = "robotwin" if len(image_keys) == 3 else "vertical" if len(image_keys) == 2 else "single"
        if layout == "robotwin" and len(image_keys) not in ((2, 3) if self.data_cfg.native_pretrain else (3,)):
            raise ValueError("InternW0 robotwin canvas requires three views, or two for native pretraining")
        if layout == "vertical" and len(image_keys) != 2:
            raise ValueError("InternW0 vertical canvas requires two camera views")
        if layout in {"single_masked", "single_repeat"} and len(image_keys) != 1:
            raise ValueError(f"InternW0 {layout} canvas requires one camera view")
        if layout == "grid2x2" and len(image_keys) not in {3, 4}:
            raise ValueError("InternW0 grid2x2 canvas requires three or four camera views")
        if layout in {"head_left_wrist_masked", "head_right_wrist_masked"} and len(image_keys) != 2:
            raise ValueError("InternW0 masked wrist canvas requires two camera views")

        expected_frames = 2 + self.data_cfg.num_video_frames
        raw_views = []
        for key in image_keys:
            frames = torch.as_tensor(data[key])
            if frames.ndim == 3:
                frames = frames.unsqueeze(0)
            if frames.ndim != 4:
                raise ValueError(
                    f"InternW0 observation images must have shape [T,C,H,W], got {tuple(frames.shape)} for {key}"
                )
            if frames.shape[0] != expected_frames:
                raise ValueError(
                    "InternW0 observation frame count does not match the configured "
                    f"anchor/recent/window offsets: got {frames.shape[0]}, "
                    f"expected {expected_frames} for {key}"
                )
            frames = _rgb_as_float(frames, byte_range=False)
            if self.data_cfg.camera_resize_size:
                frames = F.interpolate(
                    frames,
                    size=self.data_cfg.camera_resize_size,
                    mode="bilinear",
                    align_corners=False,
                    antialias=self.data_cfg.image_resize_antialias,
                )
            raw_views.append(frames)

        target_height = self.geometry.frame_height
        target_width = self.geometry.frame_width
        resize_strategy = self.data_cfg.image_resize_strategy
        if resize_strategy not in {"center_crop", "resize_only", "none"}:
            raise ValueError(
                f"InternW0 supports image_resize_strategy center_crop, resize_only or none, got {resize_strategy!r}"
            )

        spatial_mask = torch.ones(target_height, target_width, dtype=torch.bool)
        if layout == "robotwin":
            top_height = target_height * 2 // 3
            bottom_height = target_height - top_height
            left_width = target_width // 2
            sizes = (
                ((top_height, target_width), (bottom_height, target_width))
                if len(raw_views) == 2
                else (
                    (top_height, target_width),
                    (bottom_height, left_width),
                    (bottom_height, target_width - left_width),
                )
            )

            def pack_camera_views(views):
                resized = [
                    F.interpolate(
                        frames,
                        size=size,
                        mode="bilinear",
                        align_corners=False,
                        antialias=self.data_cfg.image_resize_antialias,
                    )
                    for frames, size in zip(views, sizes)
                ]
                return torch.cat((resized[0], torch.cat(resized[1:], dim=-1)), dim=-2)

            if posttrain_augmentation is None:
                processed_tensor = pack_camera_views(raw_views)
            else:
                windows = torch.stack(raw_views).split([1, 1, expected_frames - 2], dim=1)
                canvases = []
                for window in windows:
                    canvas = pack_camera_views(posttrain_augmentation.views(window))
                    # The reference Resize/CenterCrop sequence retains channels-last
                    # layout for the video sequence and contiguous CHW for one-frame
                    # memory clips. Preserve its reduction order during color jitter.
                    memory_format = torch.contiguous_format if len(canvas) == 1 else torch.channels_last
                    canvases.append(posttrain_augmentation.color(canvas.contiguous(memory_format=memory_format)))
                processed_tensor = torch.cat(canvases, dim=0)
        elif layout == "grid2x2":
            top, left = target_height // 2, target_width // 2
            sizes = (
                (top, left),
                (top, target_width - left),
                (target_height - top, left),
                (target_height - top, target_width - left),
            )
            cells = [
                F.interpolate(
                    frames,
                    size=size,
                    mode="bilinear",
                    align_corners=False,
                    antialias=self.data_cfg.image_resize_antialias,
                )
                for frames, size in zip(raw_views, sizes)
            ]
            if len(cells) == 3:
                cells.append(cells[0].new_zeros((*cells[0].shape[:-2], *sizes[3])))
            processed_tensor = torch.cat((torch.cat(cells[:2], dim=-1), torch.cat(cells[2:], dim=-1)), dim=-2)
        elif layout in {"head_left_wrist_masked", "head_right_wrist_masked"}:
            top_height = target_height * 2 // 3
            bottom_height, left_width = target_height - top_height, target_width // 2
            right_wrist = layout == "head_right_wrist_masked"
            wrist_width = target_width - left_width if right_wrist else left_width
            head = F.interpolate(
                raw_views[0],
                size=(top_height, target_width),
                mode="bilinear",
                align_corners=False,
                antialias=self.data_cfg.image_resize_antialias,
            )
            wrist = F.interpolate(
                raw_views[1],
                size=(bottom_height, wrist_width),
                mode="bilinear",
                align_corners=False,
                antialias=self.data_cfg.image_resize_antialias,
            )
            missing = wrist.new_full((*wrist.shape[:-2], bottom_height, target_width - wrist_width), 0.5)
            bottom = torch.cat((missing, wrist) if right_wrist else (wrist, missing), dim=-1)
            processed_tensor = torch.cat((head, bottom), dim=-2)
            if right_wrist:
                spatial_mask[top_height:, :left_width] = False
            else:
                spatial_mask[top_height:, left_width:] = False
        elif layout in {"single_masked", "single_repeat"}:
            # The upstream single-view pretraining canvas uses its upper half.
            top_height = target_height // 2
            top = F.interpolate(
                raw_views[0],
                size=(top_height, target_width),
                mode="bilinear",
                align_corners=False,
                antialias=self.data_cfg.image_resize_antialias,
            )
            if layout == "single_repeat":
                bottom = (
                    top
                    if target_height - top_height == top_height
                    else F.interpolate(
                        raw_views[0],
                        size=(target_height - top_height, target_width),
                        mode="bilinear",
                        align_corners=False,
                        antialias=self.data_cfg.image_resize_antialias,
                    )
                )
            else:
                bottom = top.new_full((*top.shape[:-2], target_height - top_height, target_width), 0.5)
                spatial_mask[top_height:] = False
            processed_tensor = torch.cat((top, bottom), dim=-2)
        elif layout == "vertical":
            if target_height % 2:
                raise ValueError(f"InternW0 two-camera canvas requires an even frame height, got {target_height}")
            view_height = target_height // 2
            resized_views = [
                F.interpolate(
                    frames,
                    size=(view_height, target_width),
                    mode="bilinear",
                    align_corners=False,
                    antialias=self.data_cfg.image_resize_antialias,
                )
                for frames in raw_views
            ]
            if augmentation is not None:
                names = [key.removeprefix("observation.images.") for key in image_keys]
                resized = torch.stack(resized_views)
                resized_views = torch.cat(
                    [augmentation.video(window, names) for window in resized.split([1, 1, expected_frames - 2], dim=1)],
                    dim=1,
                ).unbind(0)
            processed_tensor = torch.cat(resized_views, dim=-2)
        else:
            processed = []
            for frame in raw_views[0]:
                if self.data_cfg.use_image_transform:
                    if resize_strategy == "center_crop":
                        frame = _resize_center_crop(
                            frame, target_height, target_width, antialias=self.data_cfg.image_resize_antialias
                        )
                    elif resize_strategy == "resize_only":
                        frame = F.interpolate(
                            frame.unsqueeze(0),
                            size=(target_height, target_width),
                            mode="bilinear",
                            align_corners=False,
                            antialias=self.data_cfg.image_resize_antialias,
                        ).squeeze(0)
                if tuple(frame.shape[-2:]) != (target_height, target_width):
                    raise ValueError(
                        "InternW0 raw pixels must match model geometry after preprocessing, "
                        f"got {tuple(frame.shape[-2:])}, expected {(target_height, target_width)}"
                    )
                processed.append(frame)
            processed_tensor = torch.stack(processed, dim=0)

        processed_tensor = torch.stack(
            [_normalise_image(frame, self.data_cfg.image_normalize_mode) for frame in processed_tensor],
            dim=0,
        )

        pads = data.get("image_is_pad")
        if pads is None:
            per_view_pads = []
            for key in image_keys:
                value = data.get(f"{key}_is_pad")
                if value is not None:
                    per_view_pads.append(_as_tensor(value, dtype=torch.bool).reshape(-1))
            if per_view_pads:
                pads = per_view_pads[0]
                for value in per_view_pads[1:]:
                    if value.shape != pads.shape:
                        raise ValueError("InternW0 camera padding masks must have matching shapes")
                    pads = pads | value
        if pads is None:
            pads = torch.zeros(processed_tensor.shape[0], dtype=torch.bool)
        else:
            pads = _as_tensor(pads, dtype=torch.bool).reshape(-1)
            if pads.numel() != processed_tensor.shape[0]:
                raise ValueError(f"image_is_pad has {pads.numel()} entries, expected {processed_tensor.shape[0]}")
        result = {
            "memory_video_anchor": processed_tensor[0],
            "memory_video_recent": processed_tensor[1],
            "video": processed_tensor[2:].permute(1, 0, 2, 3).contiguous(),
            "memory_video_anchor_is_pad": pads[0:1],
            "memory_video_recent_is_pad": pads[1:2],
            "image_is_pad": pads[2:],
        }
        # Mixed pretraining carries an explicit canvas mask for every source.
        # Posttraining with a completely valid canvas uses the unmasked
        # reference path, including its attention and loss reduction order.
        if self.data_cfg.native_posttrain_recipe is None or not spatial_mask.all():
            result["video_spatial_valid_mask"] = spatial_mask
        return result, pads

    def _action(self, data: dict[str, Any]) -> dict[str, torch.Tensor]:
        if data.get("action") is None:
            raise ValueError("InternW0 sample is missing action")
        action = _as_tensor(data["action"])
        if action.ndim == 1:
            action = action.unsqueeze(0)
        if action.ndim != 2:
            raise ValueError(f"InternW0 action must have shape [T,D], got {tuple(action.shape)}")
        source_pad = data.get("action_is_pad")
        if source_pad is None:
            source_pad = torch.zeros(action.shape[0], dtype=torch.bool)
        else:
            source_pad = _as_tensor(source_pad, dtype=torch.bool).reshape(-1)
            if source_pad.numel() != action.shape[0]:
                raise ValueError(
                    "InternW0 action_is_pad must have one value per action row, "
                    f"got {source_pad.numel()} for {action.shape[0]} rows"
                )
        libero = self.data_cfg.native_posttrain_recipe == "libero"
        if libero and source_pad.any():
            action = action.clone()
            if action.shape[-1] == 7:
                action[source_pad, :6] = 0.0
            elif action.shape[-1] == self.action_dim:
                action[source_pad, 47:53] = 0.0
        field_norm = self.field_normalizers.get("action.default")
        if field_norm is not None:
            if action.shape[-1] == self.action_dim:
                if field_norm.scale.numel() == 14:
                    action = torch.cat(
                        (action[..., :6], action[..., 16:17], action[..., 40:46], action[..., 56:57]),
                        dim=-1,
                    )
                else:
                    action = torch.cat((action[..., 47:53], action[..., 56:57]), dim=-1)
            action, dim_pad = _canonical_action(field_norm.forward(action), self.action_dim)
        else:
            action, dim_pad = _map_and_normalise(
                action,
                self.action_normalizer,
                self.action_dim,
                _canonical_action,
                name="InternW0 action",
            )
        explicit_dim_pad = data.get("action_dim_is_pad")
        if explicit_dim_pad is not None:
            explicit_dim_pad = _as_tensor(explicit_dim_pad, dtype=torch.bool)
            if explicit_dim_pad.shape != dim_pad.shape:
                raise ValueError("InternW0 action_dim_is_pad must match canonical action width")
            dim_pad = dim_pad | explicit_dim_pad
        source_cell_mask = data.get("action_mask")
        if source_cell_mask is not None:
            source_cell_mask = _as_tensor(source_cell_mask, dtype=torch.bool)
            if source_cell_mask.shape != action.shape:
                raise ValueError("InternW0 action_mask must match canonical action shape")
        if source_pad.numel() > self.action_horizon:
            action = action[: self.action_horizon]
            source_pad = source_pad[: self.action_horizon]
        elif source_pad.numel() < self.action_horizon:
            missing = self.action_horizon - source_pad.numel()
            if self.data_cfg.action_padding_strategy == "repeat_last" and action.shape[0] > 0:
                fill = action[-1:].expand(missing, -1)
            else:
                fill = action.new_zeros((missing, action.shape[1]))
            action = torch.cat((action, fill), dim=0)
            source_pad = torch.cat(
                (source_pad, torch.ones(missing, dtype=torch.bool)),
                dim=0,
            )
        action_mask = (~source_pad[:, None]) & (~dim_pad[None, :])
        if source_cell_mask is not None:
            source_cell_mask = source_cell_mask[: self.action_horizon]
            if source_cell_mask.shape[0] < self.action_horizon:
                source_cell_mask = F.pad(source_cell_mask, (0, 0, 0, self.action_horizon - source_cell_mask.shape[0]))
            action_mask &= source_cell_mask
        if libero:
            # Delta components are padded before normalization; absolute
            # gripper targets retain their last value. The loss uses time_pad.
            action = action.masked_fill(dim_pad, 0.0)
            if source_cell_mask is not None:
                action = action.masked_fill(~source_cell_mask, 0.0)
        else:
            action = action.masked_fill(~action_mask, 0.0)
        return {
            "action": action,
            "action_is_pad": source_pad,
            "action_dim_is_pad": dim_pad,
            "action_mask": action_mask,
        }

    def _proprio(self, data: dict[str, Any]) -> dict[str, torch.Tensor]:
        preserve_window = self.data_cfg.native_posttrain_recipe == "libero"

        def current(value, name):
            value = _as_tensor(value)
            if value.ndim == 2 and not preserve_window:
                value = value[0]
            if value.ndim not in ((1, 2) if preserve_window else (1,)):
                raise ValueError(f"InternW0 {name} must have shape [D] or [T,D] for LIBERO")
            return value

        raw = data.get("observation.state", data.get("proprio"))
        raw = current(raw, "proprio") if raw is not None else None
        parts = {}
        nested = data.get("state", {})
        for name, key in (("joint", "joint_state"), ("ee", "ee_state"), ("gripper", "gripper_state")):
            value = data.get(f"observation.states.{key}", data.get(f"state.{name}"))
            if value is None and isinstance(nested, Mapping):
                value = nested.get(name)
            if value is not None:
                parts[name] = current(value, name)
        if raw is not None and raw.shape[-1] == 14:
            if self.data_cfg.require_libero_state_fields:
                raise ValueError("InternW0 LIBERO requires its raw joint/EE/gripper fields")
            normalizer = self.field_normalizers.get("state.default")
            if normalizer is not None:
                value, pad = _canonical_proprio(normalizer.forward(raw), self.proprio_dim)
            else:
                value, pad = _map_and_normalise(
                    raw, self.proprio_normalizer, self.proprio_dim, _canonical_proprio, name="InternW0 bimanual proprio"
                )
            return {"proprio": value, "proprio_dim_is_pad": pad}
        state_field_stats = any(key.startswith("state.") and key != "state.default" for key in self.field_normalizers)
        if raw is not None:
            if raw.shape[-1] == self.proprio_dim:
                if not parts and not state_field_stats:
                    value, pad = _map_and_normalise(
                        raw,
                        self.proprio_normalizer,
                        self.proprio_dim,
                        _canonical_proprio,
                        name="InternW0 proprio",
                    )
                    return {"proprio": value, "proprio_dim_is_pad": pad}
                parts.setdefault("joint", raw[..., 40:47])
                parts.setdefault("ee", raw[..., 47:56])
                parts.setdefault("gripper", raw[..., 56:57])
            elif raw.shape[-1] == 7:
                parts.setdefault("joint", raw)
            elif raw.shape[-1] == 8:
                parts.setdefault("ee", raw[..., :6])
                parts.setdefault("gripper", raw[..., 6:8])
            else:
                raise ValueError("InternW0 proprio must be canonical 80D, joint 7D or EE/gripper 8D")
        if not parts:
            raise ValueError("InternW0 sample is missing observation.state/proprio or LIBERO state fields")
        if self.data_cfg.require_libero_state_fields:
            missing = sorted({"joint", "ee", "gripper"} - parts.keys())
            if missing:
                raise ValueError(f"InternW0 LIBERO requires joint/EE/gripper state fields; missing {missing}")
        first = next(iter(parts.values()))
        output = first.new_zeros((*first.shape[:-1], self.proprio_dim))
        pad = torch.ones(self.proprio_dim, dtype=torch.bool, device=output.device)
        for name, start, end in (("joint", 40, 47), ("ee", 47, 56), ("gripper", 56, 57)):
            value = parts.get(name)
            if value is None:
                continue
            if name == "ee" and value.shape[-1] == 6:
                value = torch.cat((value[..., :3], _axis_angle_to_rotation_6d(value[..., 3:6])), dim=-1)
            elif name == "gripper" and value.shape[-1] == 2:
                value = 0.5 * (value[..., :1] - value[..., 1:2])
            if value.shape[-1] != end - start or end > self.proprio_dim:
                raise ValueError(f"InternW0 {name} state has incompatible semantic/canonical width")
            norm = self.field_normalizers.get(f"state.{name}")
            if norm is not None:
                value = norm.forward(value)
            elif state_field_stats and self.data_cfg.normalization_mode != "identity":
                raise ValueError(f"InternW0 field stats are missing state.{name}")
            output[..., start:end] = value
            pad[start:end] = False
        if not state_field_stats and self.proprio_normalizer is not None:
            stats_width = _normalizer_width(self.proprio_normalizer)
            if stats_width == self.proprio_dim:
                rotation = output[..., 50:56].clone()
                output = self.proprio_normalizer.forward(output)
                if "ee" in parts:
                    output[..., 50:56] = rotation
            elif stats_width == 7 and set(parts) == {"joint"}:
                output[..., 40:47] = self.proprio_normalizer.forward(output[..., 40:47])
            else:
                raise ValueError(
                    "InternW0 transformed EE/gripper normalization requires semantic field stats, not raw 8D stats"
                )
        output.masked_fill_(pad, 0.0)
        return {"proprio": output, "proprio_dim_is_pad": pad}

    def _text_cache(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        root = self.data_cfg.text_embedding_cache_dir
        if not root:
            if self.data_cfg.require_text_embedding_cache:
                raise FileNotFoundError("InternW0 requires text_embedding_cache_dir or an inline context/mask pair")
            return None
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        enc_id = model_id_to_enc_id(self.model_cfg.model_id)
        candidates = [
            Path(root) / f"{digest}.t5_len{self.text_length}.{enc_id}.pt",
            Path(root) / f"{digest}.t5_len{self.text_length}.{self.data_cfg.text_embedding_cache_tag}.pt",
            Path(root) / f"{digest}.pt",
        ]
        for path in candidates:
            if path.is_file():
                payload = load_cache_payload(path)
                context = payload.get("context", payload.get("prompt_emb", payload.get("embedding")))
                mask = payload.get("context_mask", payload.get("mask", payload.get("attention_mask")))
                if context is None or mask is None:
                    raise KeyError(f"InternW0 text cache missing context/mask: {path}")
                context = _as_tensor(context)
                mask = _as_tensor(mask, dtype=torch.bool)
                expected = (self.text_length, self.text_width)
                if context.shape != expected or mask.shape != (self.text_length,):
                    raise ValueError(
                        f"InternW0 text cache must have context {expected} and mask [{self.text_length}]: {path}"
                    )
                if self.data_cfg.text_cache_attend_zero_padding:
                    # The community cache reader clears tokenizer padding, then lets DiT attend to every slot.
                    return context.masked_fill(~mask.unsqueeze(-1), 0), torch.ones_like(mask)
                return context, mask
        if self.data_cfg.require_text_embedding_cache:
            raise FileNotFoundError(f"Missing InternW0 text cache for prompt: {prompt!r}")
        return None

    def _vae_latents(self, data: Mapping[str, Any], raw_video: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        latents = {key: data[key] for key in VAE_LATENT_KEYS if data.get(key) is not None}
        root = self.data_cfg.vae_cache_dir
        if root and len(latents) < len(VAE_LATENT_KEYS):
            cached = self._feature_cache.load_vae(data.get("index"))
            for key in VAE_LATENT_KEYS:
                if key not in latents and cached.get(key) is not None:
                    latents[key] = cached[key]
        missing = [key for key in VAE_LATENT_KEYS if key not in latents]
        if not missing:
            return {key: _as_tensor(latents[key]) for key in VAE_LATENT_KEYS}
        if self.data_cfg.require_vae_cache:
            raise KeyError(f"InternW0 VAE cache missing fields: {missing}")
        if (latents or root) and not all(raw_video.get(key) is not None for key in RAW_VIDEO_KEYS):
            raise ValueError(f"Incomplete InternW0 VAE cache requires all RGB inputs for fallback; missing {missing}")
        return {}

    def _vlm_inputs(
        self,
        data: Mapping[str, Any],
        prompt: str,
        augmentation: LiberoAugmentation | None,
    ) -> dict[str, Any]:
        context, mask = data.get("vlm_context_cache"), data.get("vlm_mask_cache")
        if (context is None) != (mask is None):
            raise ValueError("InternW0 inline VLM inputs require both vlm_context_cache and vlm_mask_cache")
        root = self.data_cfg.vlm_cache_dir
        if context is None and root:
            cached = self._feature_cache.load_vlm(data.get("index"))
            context = _payload_value(cached, ("vlm_context_cache", "vlm_context", "context", "embedding"))
            mask = _payload_value(cached, ("vlm_mask_cache", "vlm_attention_mask", "mask", "attention_mask"))
        cache_hit = True
        if context is None or mask is None:
            if self.data_cfg.require_vlm_cache:
                raise FileNotFoundError("InternW0 requires a complete VLM cache context/mask pair for this sample")
            if self._defer_vlm_online_encoding:
                images = _vlm_current_frames(data, augmentation).squeeze(0).squeeze(0)
                views = images.shape[0]
                return {
                    "vlm_current_images": images,
                    "vlm_current_view_valid_mask": _vlm_current_valid_mask(data, views).squeeze(0).squeeze(0),
                    "vlm_prompt": prompt,
                    "vlm_current_view_names": _vlm_current_view_names(data, views),
                    "vlm_cache_hit_mask": torch.tensor(False, dtype=torch.bool),
                }
            online = self._encode_online_vlm(data, prompt, augmentation)
            if online is None:
                raise KeyError(
                    "InternW0 action VLM requires vlm_context_cache and "
                    "vlm_mask_cache from a cache hit or an injected online encoder"
                )
            context, mask = online
            cache_hit = False

        context = _as_tensor(context)
        if context.ndim == 3 and context.shape[0] == 1:
            context = context.squeeze(0)
        if context.ndim != 2 or context.shape[-1] != self.vlm_width:
            raise ValueError(
                f"InternW0 vlm_context_cache must have shape [L,D] with D={self.vlm_width}, got {tuple(context.shape)}"
            )
        mask = _as_tensor(mask, dtype=torch.bool).reshape(-1)
        if mask.numel() != context.shape[0]:
            raise ValueError("InternW0 vlm_mask_cache length must match vlm_context_cache")
        hit = data.get("vlm_cache_hit_mask")
        hit = _as_tensor(cache_hit if hit is None else hit, dtype=torch.bool).reshape(-1)
        if hit.numel() != 1:
            raise ValueError("InternW0 vlm_cache_hit_mask must contain one value per sample")
        return {
            "vlm_context_cache": context.masked_fill(~mask.unsqueeze(-1), 0.0),
            "vlm_mask_cache": mask,
            "vlm_cache_hit_mask": hit[0],
        }

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        if self.data_cfg.camera_keys:
            data = dict(data)
            missing = [key for key in self.data_cfg.camera_keys if key not in data]
            if missing:
                raise ValueError(f"InternW0 sample is missing configured cameras: {missing}")
            data["internw0_camera_keys"] = self.data_cfg.camera_keys
            if self.vlm_width is not None and data.get("vlm_current_images") is None:
                data["vlm_current_images"] = torch.stack(
                    [
                        _rgb_as_float(_current_image_frame(data[key], name=key), byte_range=True)
                        for key in self.data_cfg.camera_keys
                    ]
                )
                if self.data_cfg.uses_bimanual_fields:
                    data["vlm_current_view_names"] = ("cam_high", "cam_left_wrist", "cam_right_wrist")
                else:
                    data["vlm_current_view_names"] = tuple(
                        key.removeprefix("observation.images.") for key in self.data_cfg.camera_keys
                    )
                if any(data.get(f"{key}_is_pad") is not None for key in self.data_cfg.camera_keys):
                    data["vlm_current_view_is_pad"] = torch.tensor(
                        [
                            bool(_as_tensor(data[f"{key}_is_pad"], dtype=torch.bool).reshape(-1)[2])
                            if data.get(f"{key}_is_pad") is not None
                            else False
                            for key in self.data_cfg.camera_keys
                        ]
                    )
        augmentation = None
        if self.training and self.data_cfg.libero_augmentation:
            if (
                self.data_cfg.vae_cache_dir
                or self.data_cfg.vlm_cache_dir
                or any(data.get(key) is not None for key in (*VAE_LATENT_KEYS, "vlm_context_cache"))
            ):
                raise ValueError("LIBERO augmentation requires online VAE and VLM features for the augmented pixels")
            augmentation = LiberoAugmentation.sample()
        posttrain_augmentation = None
        if self.training and self.data_cfg.uses_bimanual_fields and self.data_cfg.native_posttrain_augmentation:
            posttrain_augmentation = PosttrainAugmentation.sample(self.data_cfg.native_posttrain_recipe)
            if posttrain_augmentation is not None:
                if self.data_cfg.vae_cache_dir or self.data_cfg.vlm_cache_dir:
                    raise ValueError("InternW0 native posttrain augmentation requires online visual features")
                if data.get("vlm_current_images") is not None:
                    data = dict(data)
                    data["vlm_current_images"] = posttrain_augmentation.vlm_frames(data["vlm_current_images"])
        prompt = self._prompt(data)
        output: dict[str, Any] = {"prompt": prompt}
        image_output, _ = self._images(data, augmentation, posttrain_augmentation)
        output.update(image_output)
        if self.data_cfg.uses_bimanual_fields:
            for key in ("action", "proprio", "action_is_pad", "action_dim_is_pad", "proprio_dim_is_pad"):
                output[key] = data[key]
        else:
            output.update(self._action(data))
            output.update(self._proprio(data))
        if data.get("proprio_dim_is_pad") is not None:
            pad = _as_tensor(data["proprio_dim_is_pad"], dtype=torch.bool)
            if pad.shape != output["proprio_dim_is_pad"].shape:
                raise ValueError("InternW0 proprio_dim_is_pad must match canonical proprio width")
            output["proprio_dim_is_pad"] |= pad
            output["proprio"] = output["proprio"].masked_fill(output["proprio_dim_is_pad"], 0.0)
        if augmentation is not None:
            output["proprio"] = augmentation.proprio(
                output["proprio"],
                output["proprio_dim_is_pad"],
                self.action_horizon,
                time_is_pad=data.get("proprio_is_pad", data.get("observation.state_is_pad")),
            )

        output.update(self._vae_latents(data, image_output))

        context = data.get("context")
        context_mask = data.get("context_mask")
        if context is None or context_mask is None:
            text = self._text_cache(prompt)
            if text is None:
                context = torch.zeros(self.text_length, self.text_width, dtype=torch.float32)
                context_mask = torch.zeros(self.text_length, dtype=torch.bool)
            else:
                context, context_mask = text
        output["context"] = _as_tensor(context)
        output["context_mask"] = _as_tensor(context_mask, dtype=torch.bool)
        output["context"] = output["context"].masked_fill(
            ~output["context_mask"].unsqueeze(-1),
            0.0,
        )

        if self.vlm_width is not None:
            output.update(self._vlm_inputs(data, prompt, augmentation))

        for key in (
            "action_dim_loss_weight",
            "action_loss_weight",
            "action_loss_weighted_valid_cells",
            "action_loss_weighted_valid_cells_pool",
            "sampling_family",
        ):
            if data.get(key) is not None:
                output[key] = data[key]
        return output


@register_transform_builder("internw0_delta")
def build_internw0_transforms(ctx: TransformBuilderContext):
    """Build the native InternW0 per-sample transform."""
    if getattr(ctx.dataset, "is_prepared_internw0_dataset", False):
        return []
    defer = (
        ctx.data_cfg.defer_vlm_online_encoding
        or ctx.model_cfg.has_online_vlm
        or getattr(ctx.training_args, "internw0_vlm_encoder", None) is not None
    )
    return [
        InternW0KeyMappingTransform(
            model_cfg=ctx.model_cfg,
            data_cfg=ctx.data_cfg,
            dataset_stats=ctx.dataset_stats,
            defer_vlm_online_encoding=defer,
        )
    ]
