# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Native RoboTwin, RoboDojo and EBench image augmentation recipes."""

from dataclasses import dataclass

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TV

from .image_augmentation import apply_color_jitter, _uniform


@dataclass(frozen=True)
class PosttrainAugmentation:
    """Shared draws for the three RGB views and the action VLM's raw images."""

    color_factors: tuple[float, float, float, float]
    camera_crop: tuple[float, float, float] | None
    rgb_gains: tuple[float, ...] | None
    shadows: tuple[tuple[float, float, float, float], ...] | None
    apply_to_vlm: bool

    @classmethod
    def sample(cls, recipe):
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

    def color(self, pixels):
        return apply_color_jitter(pixels, *self.color_factors)

    def _camera(self, views):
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

    def _domain(self, views):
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

    def views(self, views):
        """Crop and apply per-view illumination to the resized camera clips."""
        return self._domain(self._camera(views))

    def vlm_frames(self, images):
        """Retain the upstream uint8 rounding between crop and color transforms."""
        if not self.apply_to_vlm:
            return images
        cropped = self._camera(images.float().unsqueeze(1)).round().clamp(0, 255).to(torch.uint8)
        pixels = self._domain(cropped.float().div(255.0)).squeeze(1)
        return self.color(pixels).mul(255.0).round().clamp(0, 255).to(torch.uint8)
