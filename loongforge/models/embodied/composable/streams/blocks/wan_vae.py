# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Frozen Wan VAE execution, including tiled encoding and device-local normalization."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from ..encoders import FrozenEncoder

__all__ = ["FP32ChannelRMSNorm", "WanVaeEncoder"]


def _build_1d_blend_mask(
    length: int,
    left_bound: bool,
    right_bound: bool,
    border_width: int,
    device: torch.device,
) -> Tensor:
    """Build a 1-D linear blending ramp along unbounded tile edges."""
    ramp = torch.ones((length,), device=device)
    if border_width <= 0:
        return ramp
    border = torch.arange(border_width, device=device) + 1
    if not left_bound:
        ramp[:border_width] = border / border_width
    if not right_bound:
        ramp[-border_width:] = torch.flip(border / border_width, dims=(0,))
    return ramp


def _build_2d_blend_mask(
    height: int,
    width: int,
    is_bound: tuple[bool, bool, bool, bool],
    border_width: tuple[int, int],
    device: torch.device,
) -> Tensor:
    """Build a ``[1, 1, 1, H, W]`` tile-blending mask matching ``WanVideoVAE.build_mask``."""
    h_mask = _build_1d_blend_mask(height, is_bound[0], is_bound[1], border_width[0], device)
    w_mask = _build_1d_blend_mask(width, is_bound[2], is_bound[3], border_width[1], device)
    return torch.minimum(h_mask[:, None], w_mask[None, :]).view(1, 1, 1, height, width)


def _tiled_encode_clip(
    trunk: nn.Module,
    video: Tensor,
    scale: list[Tensor],
    *,
    upsampling_factor: int,
    z_dim: int,
    tile_size: tuple[int, int] = (34, 34),
    tile_stride: tuple[int, int] = (18, 16),
) -> Tensor:
    """Encode one ``[1, 3, T, H, W]`` clip tile-by-tile without wrapper metaprogramming."""
    _, _, num_frames, height, width = video.shape
    if (len(tile_size) != 2 or len(tile_stride) != 2
            or any(type(size) is not int or type(step) is not int or not 0 < step <= size
                   for size, step in zip(tile_size, tile_stride))):
        raise ValueError(
            f"tiled VAE requires 0 < tile_stride <= tile_size on both axes, got {tile_stride} and {tile_size}")
    size_h = tile_size[0] * upsampling_factor
    size_w = tile_size[1] * upsampling_factor
    stride_h = tile_stride[0] * upsampling_factor
    stride_w = tile_stride[1] * upsampling_factor

    tasks: list[tuple[int, int, int, int]] = []
    for h in range(0, height, stride_h):
        if h - stride_h >= 0 and h - stride_h + size_h >= height:
            continue
        for w in range(0, width, stride_w):
            if w - stride_w >= 0 and w - stride_w + size_w >= width:
                continue
            tasks.append((h, h + size_h, w, w + size_w))

    out_frames = (num_frames + 3) // 4
    out_h = height // upsampling_factor
    out_w = width // upsampling_factor
    weight = torch.zeros((1, 1, out_frames, out_h, out_w), dtype=video.dtype, device=video.device)
    values = torch.zeros((1, z_dim, out_frames, out_h, out_w), dtype=video.dtype, device=video.device)

    border_h = (size_h - stride_h) // upsampling_factor
    border_w = (size_w - stride_w) // upsampling_factor
    for h, h_end, w, w_end in tasks:
        tile_latent = trunk.encode(video[:, :, :, h:h_end, w:w_end], scale)
        mask = _build_2d_blend_mask(
            tile_latent.shape[3],
            tile_latent.shape[4],
            is_bound=(h == 0, h_end >= height, w == 0, w_end >= width),
            border_width=(border_h, border_w),
            device=tile_latent.device,
        ).to(dtype=video.dtype)
        target_h = h // upsampling_factor
        target_w = w // upsampling_factor
        values[:, :, :, target_h:target_h + tile_latent.shape[3], target_w:target_w + tile_latent.shape[4]] += (
            tile_latent * mask
        )
        weight[:, :, :, target_h:target_h + tile_latent.shape[3], target_w:target_w + tile_latent.shape[4]] += mask
    return values / weight


class FP32ChannelRMSNorm(nn.Module):
    """Normalize channel-first Wan activations in FP32 and round after scaling by gamma."""

    def __init__(self, gamma: nn.Parameter) -> None:
        super().__init__()
        self.gamma = gamma

    def forward(self, x: Tensor) -> Tensor:
        values = x.movedim(1, -1).contiguous().float()
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-5)
        return (normalized * self.gamma.flatten()).to(x.dtype).movedim(-1, 1)


class WanVaeEncoder(FrozenEncoder):
    """Frozen Wan video VAE matching the spec's latent geometry."""

    def __init__(self, model: nn.Module, *, mean: Tensor, std: Tensor, stride: int,
                 channels: int, scale_dtype: torch.dtype | None = None, batch_encode: bool = False) -> None:
        super().__init__()
        # Register the trunk directly to preserve the vae.model.* checkpoint keys.
        self.model = model
        self.upsampling_factor = stride
        self.z_dim = channels
        self.batch_encode = batch_encode
        self._scale_dtype = scale_dtype
        # Keep the source statistics outside FSDP casts and to_empty().
        self._base_mean = mean.detach().to(device="cpu", dtype=torch.float32).clone()
        self._base_std = std.detach().to(device="cpu", dtype=torch.float32).clone()
        self.mean: Optional[Tensor] = None
        self.std: Optional[Tensor] = None
        self.scale: list[Tensor] = []
        self._materialize_scale(device=torch.device("cpu"))
        self._freeze()

    def _materialize_scale(self, *, device: torch.device) -> None:
        """Compute ``mean``/``std``/``scale`` from immutable CPU stats on ``device``."""
        if device.type == "meta":
            self.mean = None
            self.std = None
            self.scale = []
            return
        dtype = torch.float32 if self._scale_dtype is None else self._scale_dtype
        mean = self._base_mean.to(device=device, dtype=dtype)
        std = self._base_std.to(device=device, dtype=dtype)
        self.mean = mean
        self.std = std
        self.scale = [mean, 1.0 / std]

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if not recurse:
            return self
        first = next(self.model.parameters(), None)
        if first is not None:
            if first.is_meta:
                self._materialize_scale(device=first.device)
            elif self.mean is None or self.mean.device != first.device:
                self._materialize_scale(device=first.device)
        return self

    def _sync_scale_device(self, device: torch.device) -> None:
        if self._base_mean is not None and (self.mean is None or self.mean.device != device):
            self._materialize_scale(device=device)

    @torch.no_grad()
    def forward(
        self,
        video: Tensor,
        *,
        tiled: bool = False,
        tile_size: tuple[int, int] = (34, 34),
        tile_stride: tuple[int, int] = (18, 16),
    ) -> Tensor:
        """Encode pixel video ``[B, 3, T, H, W]`` into video latents."""
        # A replicated VAE can keep FP32 weights under BF16 core computation.
        # Nested FSDP units still expose storage DTensors until their own forward.
        weight = next(self.model.parameters(), None)
        if weight is not None and not isinstance(weight, DTensor):
            video = video.to(dtype=weight.dtype)
        self._sync_scale_device(video.device)
        if tiled:
            return torch.stack([
                _tiled_encode_clip(
                    self.model,
                    clip.unsqueeze(0),
                    self.scale,
                    upsampling_factor=self.upsampling_factor,
                    z_dim=self.z_dim,
                    tile_size=tile_size,
                    tile_stride=tile_stride,
                ).squeeze(0)
                for clip in video
            ])
        if self.batch_encode:
            return self.model.encode(video, self.scale).clone()
        return torch.stack([
            self.model.encode(clip.unsqueeze(0), self.scale).clone().squeeze(0)
            for clip in video
        ])

    def encode(
        self,
        video: Tensor,
        *,
        tiled: bool = False,
        tile_size: tuple[int, int] = (34, 34),
        tile_stride: tuple[int, int] = (18, 16),
    ) -> Tensor:
        """Alias delegating through ``__call__`` so PyTorch/FSDP hooks always run."""
        return self(video, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
