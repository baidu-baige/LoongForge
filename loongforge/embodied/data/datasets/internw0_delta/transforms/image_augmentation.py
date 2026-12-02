# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Common frame-wise color augmentation for InternW0 data recipes."""

import torch
from torch import Tensor


def _uniform(low: float, high: float) -> float:
    return float(torch.empty(()).uniform_(low, high))


def apply_color_jitter(
    pixels: Tensor, brightness: float, contrast: float, saturation: float, gamma: float = 1.0
) -> Tensor:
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
