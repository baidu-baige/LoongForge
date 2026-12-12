# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Image, camera and proprioception augmentations for InternW0-Delta recipes."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TV

__all__ = ["LiberoAugmentation", "PosttrainAugmentation", "apply_color_jitter"]


def _uniform(low: float, high: float) -> float:
    return float(torch.empty(()).uniform_(low, high))


def apply_color_jitter(
    pixels: Tensor, brightness: float, contrast: float, saturation: float, gamma: float = 1.0
) -> Tensor:
    """Apply frame-wise brightness, contrast, saturation and gamma jitter."""
    shape = pixels.shape
    frames = pixels.reshape(-1, *shape[-3:]).clone()
    if brightness != 1.0:
        frames.mul_(brightness)
    if contrast != 1.0:
        mean = frames.mean(dim=(-3, -2, -1), keepdim=True)
        frames.sub_(mean).mul_(contrast).add_(mean)
    if saturation != 1.0:
        weights = frames.new_tensor([0.2989, 0.5870, 0.1140]).view(1, 3, 1, 1)
        gray = (frames * weights).sum(dim=1, keepdim=True)
        frames.sub_(gray).mul_(saturation).add_(gray)
    if gamma != 1.0:
        frames.clamp_(0.0, 1.0).pow_(gamma)
    return frames.clamp_(0.0, 1.0).reshape(shape)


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


@dataclass(frozen=True)
class PosttrainAugmentation:
    """Shared draws for RoboTwin, RoboDojo and EBench RGB views and VLM frames."""

    color_factors: tuple[float, float, float, float]
    camera_crop: tuple[float, float, float] | None
    rgb_gains: tuple[float, ...] | None
    shadows: tuple[tuple[float, float, float, float], ...] | None
    apply_to_vlm: bool

    @classmethod
    def sample(cls, recipe: str) -> PosttrainAugmentation | None:
        if recipe == "ebench":
            return None
        rgb_gains = None
        shadows = None
        crop = None
        if recipe == "robotwin":
            # The domain wrapper samples illumination before the ordinary
            # color and camera jitter factors.
            if float(torch.rand(())) < 0.7:
                gains = tuple(_uniform(0.8, 1.2) for _ in range(3))
                mean = sum(gains) / 3
                rgb_gains = tuple(gain / mean for gain in gains)
            if float(torch.rand(())) < 0.7:
                shadows = tuple(
                    (_uniform(0.0, 1.0), _uniform(0.0, 1.0), _uniform(0.25, 0.6), _uniform(0.15, 0.35))
                    for _ in range(3)
                )
        amounts = (
            (0.3, 0.3, 0.3, 0.15) if recipe == "robodojo" else (0.2, 0.2, 0.25, 0.1 if recipe == "robotwin" else 0.0)
        )
        color = tuple(_uniform(1.0 - amount, 1.0 + amount) if amount else 1.0 for amount in amounts)
        if recipe == "robotwin" and float(torch.rand(())) < 0.5:
            crop = (_uniform(0.95, 1.0), float(torch.rand(())), float(torch.rand(())))
        return cls(color, crop, rgb_gains, shadows, recipe != "ebench_joint_ee")

    def color(self, pixels: Tensor) -> Tensor:
        return apply_color_jitter(pixels, *self.color_factors)

    def _camera(self, views: Tensor) -> Tensor:
        if self.camera_crop is None:
            return views
        scale, x, y = self.camera_crop
        height, width = views.shape[-2:]
        crop_h, crop_w = max(1, round(height * scale)), max(1, round(width * scale))
        top, left = round(y * (height - crop_h)), round(x * (width - crop_w))
        top_view = TV.resized_crop(
            views[0], top, left, crop_h, crop_w, [height, width], InterpolationMode.BILINEAR, antialias=True
        )
        return torch.cat((top_view.unsqueeze(0), views[1:]), dim=0)

    def _domain(self, views: Tensor) -> Tensor:
        if self.rgb_gains is None and self.shadows is None:
            return views
        if self.rgb_gains is not None:
            views = views * views.new_tensor(self.rgb_gains).view(1, 1, 3, 1, 1)
        if self.shadows is not None:
            height, width = views.shape[-2:]
            ys = torch.linspace(0, 1, height, device=views.device, dtype=views.dtype).view(height, 1)
            xs = torch.linspace(0, 1, width, device=views.device, dtype=views.dtype).view(1, width)
            fields = [
                1 - depth * torch.exp(-((xs - x).square() + (ys - y).square()) / (2 * sigma**2))
                for x, y, sigma, depth in self.shadows
            ]
            views = views * torch.stack(fields).view(views.shape[0], 1, 1, height, width)
        return views.clamp(0.0, 1.0)

    def views(self, views: Tensor) -> Tensor:
        """Crop and apply per-view illumination to the resized camera clips."""
        return self._domain(self._camera(views))

    def vlm_frames(self, images: Tensor) -> Tensor:
        """Retain the upstream uint8 rounding between crop and color transforms."""
        if not self.apply_to_vlm:
            return images
        cropped = self._camera(images.float().unsqueeze(1)).round().clamp(0, 255).to(torch.uint8)
        pixels = self._domain(cropped.float().div(255.0)).squeeze(1)
        return self.color(pixels).mul(255.0).round().clamp(0, 255).to(torch.uint8)
