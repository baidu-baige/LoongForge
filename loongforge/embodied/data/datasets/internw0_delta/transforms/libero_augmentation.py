# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared per-sample camera augmentation for the native LIBERO recipe."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TV

from .image_augmentation import apply_color_jitter, _uniform


@dataclass(frozen=True)
class LiberoAugmentation:
    """The training draws used by the community LIBERO recipe."""

    brightness: float
    contrast: float
    saturation: float
    scale: float
    shift_x: float
    shift_y: float
    angle: float
    downsample_scale: float

    @classmethod
    def sample(cls) -> LiberoAugmentation:
        brightness = _uniform(0.8, 1.2)
        contrast = _uniform(0.8, 1.2)
        saturation = _uniform(0.75, 1.25)
        # The camera transform has probability one but consumes a draw.
        torch.rand(())
        scale = _uniform(0.94, 1.0)
        shift_x = _uniform(-0.03, 0.03)
        shift_y = _uniform(-0.03, 0.03)
        angle = _uniform(-5.0, 5.0)
        # Gaussian noise and blur are disabled. Upstream still draws both
        # probabilities before testing for sensor downsampling.
        torch.rand(())
        torch.rand(())
        downsample_scale = _uniform(0.75, 1.0) if float(torch.rand(())) < 0.08 else 1.0
        return cls(brightness, contrast, saturation, scale, shift_x, shift_y, angle, downsample_scale)

    def _color(self, pixels: Tensor) -> Tensor:
        return apply_color_jitter(pixels, self.brightness, self.contrast, self.saturation)

    def _camera(self, frames: Tensor, *, value_scale: float) -> Tensor:
        height, width = frames.shape[-2:]
        crop_h = max(1, round(height * self.scale))
        crop_w = max(1, round(width * self.scale))
        max_top, max_left = height - crop_h, width - crop_w
        top = max(0, min(max_top, max_top // 2 + round(self.shift_y * height)))
        left = max(0, min(max_left, max_left // 2 + round(self.shift_x * width)))
        if crop_h != height or crop_w != width or self.angle:
            frames = TV.resized_crop(
                frames, top, left, crop_h, crop_w, [height, width], InterpolationMode.BILINEAR, antialias=True
            )
        if self.angle:
            frames = TV.rotate(frames, self.angle, interpolation=InterpolationMode.BILINEAR)
            radians = math.radians(abs(self.angle))
            safe_scale = 1.0 / (abs(math.cos(radians)) + abs(math.sin(radians)) * max(width / height, height / width))
            # Crop the interpolation rim while preserving the view aspect ratio.
            inner_h = max(1, math.floor(height * safe_scale) - 2)
            inner_w = max(1, math.floor(width * safe_scale) - 2)
            frames = TV.resized_crop(
                frames,
                (height - inner_h) // 2,
                (width - inner_w) // 2,
                inner_h,
                inner_w,
                [height, width],
                InterpolationMode.BILINEAR,
                antialias=True,
            )
        if self.downsample_scale < 1.0:
            reduced = (max(1, round(height * self.downsample_scale)), max(1, round(width * self.downsample_scale)))
            frames = F.interpolate(frames / value_scale, size=reduced, mode="bilinear", align_corners=False)
            frames = F.interpolate(frames, size=(height, width), mode="bilinear", align_corners=False)
            frames = frames.clamp_(0.0, 1.0) * value_scale
        return frames

    def video(self, views: Tensor, camera_names: list[str]) -> Tensor:
        """Apply the same color factors to both views and camera jitter to image."""
        views = self._color(views)
        for index, name in enumerate(camera_names):
            if name == "image":
                views[index] = self._camera(views[index], value_scale=1.0)
        return views

    def vlm_frames(self, views: Tensor, camera_names: list[str]) -> Tensor:
        """Apply the shared draws at the original resolution, in byte range."""
        views = self._color(views / 255.0) * 255.0
        for index, name in enumerate(camera_names):
            if name == "image":
                views[index] = self._camera(views[index : index + 1], value_scale=255.0)[0]
        return views.clamp_(0.0, 255.0)

    @staticmethod
    def proprio(value: Tensor, dim_is_pad: Tensor, horizon: int, time_is_pad: Tensor | None = None) -> Tensor:
        """Apply the current-window noise in recent, current, anchor draw order."""
        current = value.unsqueeze(0) if value.ndim == 1 else value
        torch.randn_like(current[:1])
        current_noise = torch.randn_like(current.new_empty((horizon, current.shape[-1]))) * 0.01
        torch.randn_like(current[:1])
        if value.ndim == 1:
            current_noise = current_noise[0]
        elif time_is_pad is not None:
            current_noise = current_noise * (~time_is_pad.bool()).to(value.dtype).unsqueeze(-1)
        return value + current_noise * (~dim_is_pad).to(value.dtype)
