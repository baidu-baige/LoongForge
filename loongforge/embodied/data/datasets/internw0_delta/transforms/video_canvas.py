# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Video canvas packing and current-frame VLM view extraction for InternW0-Delta."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from .augmentations import LiberoAugmentation, PosttrainAugmentation
from .fields import as_tensor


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


def rgb_as_float(pixels: torch.Tensor, *, byte_range: bool) -> torch.Tensor:
    """Keep uint8 range information even when all pixels are zero or one."""
    is_byte = pixels.dtype == torch.uint8
    pixels = pixels.to(dtype=torch.float32)
    is_unit = not is_byte and pixels.numel() > 0 and float(pixels.max()) <= 1.0
    if byte_range:
        return pixels * 255.0 if is_unit else pixels
    return pixels if is_unit else pixels / 255.0


def current_image_frame(value: Any, *, name: str) -> torch.Tensor:
    images = torch.as_tensor(value)
    if images.ndim == 4:
        current_index = 2 if images.shape[0] > 2 else 0
        return images[current_index]
    if images.ndim == 3:
        return images
    raise ValueError(
        f"InternW0 online VLM image {name} must have shape [T,C,H,W] or [C,H,W], got {tuple(images.shape)}"
    )


def vlm_current_frames(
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
            [rgb_as_float(current_image_frame(data[key], name=key), byte_range=True) for key in image_keys],
            dim=0,
        )
    else:
        images = torch.as_tensor(images)
        if images.ndim == 3:
            images = images.unsqueeze(0)
        if images.ndim != 4:
            raise ValueError(f"InternW0 vlm_current_images must have shape [V,C,H,W], got {tuple(images.shape)}")
        images = rgb_as_float(images, byte_range=True)
    if augmentation is not None:
        names = vlm_current_view_names(data, len(images)).split("|")
        images = augmentation.vlm_frames(images, names)
    return images.unsqueeze(0).unsqueeze(0)


def vlm_current_view_names(data: Mapping[str, Any], views: int) -> str:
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


def vlm_current_valid_mask(data: Mapping[str, Any], views: int) -> torch.Tensor:
    """Build the current-frame view validity mask for an online encoder."""
    valid = torch.ones((1, 1, views), dtype=torch.bool)
    padding = data.get("vlm_current_view_is_pad")
    if padding is None:
        padding = data.get("image_is_pad")
        if padding is not None:
            padding = as_tensor(padding, dtype=torch.bool).reshape(-1)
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
                    value = as_tensor(value, dtype=torch.bool).reshape(-1)
                    padding.append(bool(value[2 if value.numel() > 2 else 0]))
        else:
            return valid
    padding = as_tensor(padding, dtype=torch.bool).reshape(-1)
    if padding.numel() == 1:
        padding = padding.expand(views)
    if padding.numel() != views:
        raise ValueError(
            "InternW0 VLM current-view padding must have one value or one "
            f"value per view, got {padding.numel()} for {views} views"
        )
    valid[0, 0] = ~padding
    return valid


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


def prepare_camera_views(
    data: dict[str, Any], camera_keys: tuple[str, ...], *, include_vlm: bool, bimanual_names: bool,
) -> dict[str, Any]:
    """Set the video view order and derive current images for VLM conditioning."""
    if not camera_keys:
        return data
    data = dict(data)
    missing = [key for key in camera_keys if key not in data]
    if missing:
        raise ValueError(f"InternW0 sample is missing configured cameras: {missing}")
    data["internw0_camera_keys"] = camera_keys
    if include_vlm and data.get("vlm_current_images") is None:
        data["vlm_current_images"] = torch.stack(
            [
                rgb_as_float(current_image_frame(data[key], name=key), byte_range=True)
                for key in camera_keys
            ]
        )
        if bimanual_names:
            data["vlm_current_view_names"] = ("cam_high", "cam_left_wrist", "cam_right_wrist")
        else:
            data["vlm_current_view_names"] = tuple(
                key.removeprefix("observation.images.") for key in camera_keys
            )
        if any(data.get(f"{key}_is_pad") is not None for key in camera_keys):
            data["vlm_current_view_is_pad"] = torch.tensor(
                [
                    bool(as_tensor(data[f"{key}_is_pad"], dtype=torch.bool).reshape(-1)[2])
                    if data.get(f"{key}_is_pad") is not None
                    else False
                    for key in camera_keys
                ]
            )
    return data


def encode_video_canvas(
    data: Mapping[str, Any],
    *,
    data_cfg: Any,
    geometry: Any,
    augmentation: LiberoAugmentation | None = None,
    posttrain_augmentation: PosttrainAugmentation | None = None,
) -> dict[str, Any]:
    """Compose anchor/recent/window RGB canvases and spatial/temporal masks."""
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
        return {}
    max_views = 4 if data_cfg.native_pretrain else 3
    if len(image_keys) > max_views:
        raise ValueError(f"InternW0 supports at most {max_views} camera views, got {image_keys}")
    layout = data_cfg.video_concat
    if layout == "auto":
        layout = "robotwin" if len(image_keys) == 3 else "vertical" if len(image_keys) == 2 else "single"
    if layout == "robotwin" and len(image_keys) not in ((2, 3) if data_cfg.native_pretrain else (3,)):
        raise ValueError("InternW0 robotwin canvas requires three views, or two for native pretraining")
    if layout == "vertical" and len(image_keys) != 2:
        raise ValueError("InternW0 vertical canvas requires two camera views")
    if layout in {"single_masked", "single_repeat"} and len(image_keys) != 1:
        raise ValueError(f"InternW0 {layout} canvas requires one camera view")
    if layout == "grid2x2" and len(image_keys) not in {3, 4}:
        raise ValueError("InternW0 grid2x2 canvas requires three or four camera views")
    if layout in {"head_left_wrist_masked", "head_right_wrist_masked"} and len(image_keys) != 2:
        raise ValueError("InternW0 masked wrist canvas requires two camera views")

    expected_frames = 2 + data_cfg.num_video_frames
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
        frames = rgb_as_float(frames, byte_range=False)
        if data_cfg.camera_resize_size:
            frames = F.interpolate(
                frames,
                size=data_cfg.camera_resize_size,
                mode="bilinear",
                align_corners=False,
                antialias=data_cfg.image_resize_antialias,
            )
        raw_views.append(frames)

    target_height = geometry.frame_height
    target_width = geometry.frame_width
    resize_strategy = data_cfg.image_resize_strategy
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
                    antialias=data_cfg.image_resize_antialias,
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
                antialias=data_cfg.image_resize_antialias,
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
            antialias=data_cfg.image_resize_antialias,
        )
        wrist = F.interpolate(
            raw_views[1],
            size=(bottom_height, wrist_width),
            mode="bilinear",
            align_corners=False,
            antialias=data_cfg.image_resize_antialias,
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
            antialias=data_cfg.image_resize_antialias,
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
                    antialias=data_cfg.image_resize_antialias,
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
                antialias=data_cfg.image_resize_antialias,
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
            if data_cfg.use_image_transform:
                if resize_strategy == "center_crop":
                    frame = _resize_center_crop(
                        frame, target_height, target_width, antialias=data_cfg.image_resize_antialias
                    )
                elif resize_strategy == "resize_only":
                    frame = F.interpolate(
                        frame.unsqueeze(0),
                        size=(target_height, target_width),
                        mode="bilinear",
                        align_corners=False,
                        antialias=data_cfg.image_resize_antialias,
                    ).squeeze(0)
            if tuple(frame.shape[-2:]) != (target_height, target_width):
                raise ValueError(
                    "InternW0 raw pixels must match model geometry after preprocessing, "
                    f"got {tuple(frame.shape[-2:])}, expected {(target_height, target_width)}"
                )
            processed.append(frame)
        processed_tensor = torch.stack(processed, dim=0)

    processed_tensor = torch.stack(
        [_normalise_image(frame, data_cfg.image_normalize_mode) for frame in processed_tensor],
        dim=0,
    )

    pads = data.get("image_is_pad")
    if pads is None:
        per_view_pads = []
        for key in image_keys:
            value = data.get(f"{key}_is_pad")
            if value is not None:
                per_view_pads.append(as_tensor(value, dtype=torch.bool).reshape(-1))
        if per_view_pads:
            pads = per_view_pads[0]
            for value in per_view_pads[1:]:
                if value.shape != pads.shape:
                    raise ValueError("InternW0 camera padding masks must have matching shapes")
                pads = pads | value
    if pads is None:
        pads = torch.zeros(processed_tensor.shape[0], dtype=torch.bool)
    else:
        pads = as_tensor(pads, dtype=torch.bool).reshape(-1)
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
    if data_cfg.native_posttrain_recipe is None or not spatial_mask.all():
        result["video_spatial_valid_mask"] = spatial_mask
    return result
