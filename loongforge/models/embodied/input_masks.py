# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Input validity shared by collation, noising, attention and supervision.

The inputs are independent of any model or attention backend. A forward pass
can share projections while each consumer controls its own window and reduction.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any
from weakref import ReferenceType, ref

import torch
from torch import Tensor
from torch.nn import functional as F

__all__ = ["MaskInputs", "fold_causal_frame_padding", "mask_columns", "mask_scope", "require_all"]


def require_all(condition: Tensor, message: str) -> None:
    """Require every validity bit. CUDA failures surface asynchronously at a later sync."""
    valid = condition.all() if condition.ndim else condition
    if valid.is_cuda:
        torch._assert_async(valid, message)
    elif not valid:
        raise ValueError(message)


def mask_columns(mask: object, ref: Tensor, *, key: str, stream: str) -> Tensor:
    """Validate a ``[B, N]`` mask against ``ref`` and move it to bool on ``ref.device``."""
    if not isinstance(mask, Tensor) or mask.ndim != 2 or mask.shape[0] != ref.shape[0]:
        shape = tuple(mask.shape) if isinstance(mask, Tensor) else type(mask).__name__
        raise ValueError(
            f"stream {stream!r}: batch[{key!r}] must be a [B={ref.shape[0]}, N] "
            f"mask, got {shape}"
        )
    return mask.to(device=ref.device, dtype=torch.bool)


def _cell_valid(
    raw: Tensor, *, stream: str, cell: Tensor | None, step_pad: Tensor | None, dim_pad: Tensor | None,
) -> Tensor | None:
    """Combine valid cells [B,T,D] with step [B,T] and feature [B,D] padding.

    True means valid in the result. Return None when all three inputs are absent.
    Validate before broadcasting and leave the caller's tensors untouched.
    """
    if raw.ndim != 3:
        raise ValueError(f"stream {stream!r}: cell validity requires [B,T,D], got {tuple(raw.shape)}")
    if cell is None and step_pad is None and dim_pad is None:
        return None
    batch, steps, dims = raw.shape
    for name, mask, expected in (
        ("cell", cell, (batch, steps, dims)),
        ("step_pad", step_pad, (batch, steps)),
        ("dim_pad", dim_pad, (batch, dims)),
    ):
        if mask is not None and (not isinstance(mask, Tensor) or mask.shape != expected):
            got = tuple(mask.shape) if isinstance(mask, Tensor) else type(mask).__name__
            raise ValueError(f"stream {stream!r}: {name} must have shape {expected}, got {got}")
    valid = (torch.ones_like(raw, dtype=torch.bool) if cell is None
             else cell.to(device=raw.device, dtype=torch.bool, copy=True))
    if step_pad is not None:
        valid &= ~step_pad.to(valid).unsqueeze(-1)
    if dim_pad is not None:
        valid &= ~dim_pad.to(valid).unsqueeze(1)
    return valid


def fold_causal_frame_padding(
    pad: object,
    ref: Tensor,
    *,
    key: str,
    stream: str,
    latent_frames: int,
    temporal_stride: int,
) -> Tensor | None:
    """Fold pixel-frame padding ``[B, 1 + stride * (F - 1)]`` onto ``[B, F]`` latent frames."""
    if pad is None:
        return None
    columns = mask_columns(pad, ref, key=key, stream=stream)
    if latent_frames < 1 or temporal_stride < 1 or columns.shape[1] != (
        1 + temporal_stride * (latent_frames - 1)
    ):
        raise ValueError(
            f"stream {stream!r}: batch[{key!r}] has {columns.shape[1]} pixel-frame "
            f"columns, which do not fold onto {latent_frames} latent frames with VAE "
            f"temporal stride {temporal_stride} "
            f"(that needs 1 + {temporal_stride} x ({latent_frames} - 1))"
        )
    tail = columns[:, 1:].reshape(ref.shape[0], latent_frames - 1, temporal_stride).all(dim=2)
    return torch.cat((columns[:, :1], tail), dim=1)


def _patch_canvas_valid(
    spatial_valid: Tensor,
    patch_size: tuple[int, int],
) -> Tensor:
    """Project a latent-grid canvas validity mask ``[B, H, W]`` onto flattened patch tokens."""
    if spatial_valid.ndim != 3:
        raise ValueError(f"spatial_valid must have shape [B,H,W], got {tuple(spatial_valid.shape)}")
    h, w = spatial_valid.shape[-2:]
    ph, pw = patch_size
    if ph <= 0 or pw <= 0 or h % ph or w % pw:
        raise ValueError(f"patch_size={patch_size} must tile the latent grid {(h, w)} exactly")
    return (
        F.avg_pool2d(
            spatial_valid.float().unsqueeze(1),
            kernel_size=patch_size,
            stride=patch_size,
        ).squeeze(1) >= 1.0 - 1e-6
    ).flatten(1)


_ACTIVE: ContextVar[ReferenceType[MaskInputs] | None] = ContextVar("input_masks", default=None)


@contextmanager
def mask_scope(batch: Mapping[str, Any]) -> Iterator[None]:
    """Share projections for one forward, including reentrant calls on the same batch."""
    # ContextVar mutation breaks full-graph capture. Tracing inlines the same tensor operations.
    if torch.compiler.is_compiling():
        yield
        return
    masks = MaskInputs(batch)
    token = _ACTIVE.set(ref(masks))
    try:
        yield
    finally:
        # A child task may still have a copy of the context after this step.
        masks._expired = True
        _ACTIVE.reset(token)


class MaskInputs:
    """Boolean projections of a read-only batch, indexed by fields, shapes and devices."""

    def __init__(self, batch: Mapping[str, Any]) -> None:
        self.source = batch
        self._expired = False
        self._canvas: dict[tuple[str, torch.device, int, int], Tensor] = {}
        self._patches: dict[tuple[str, torch.device, int, int, int, int], Tensor] = {}
        self._frames: dict[tuple[str, torch.device, int, int, int], Tensor | None] = {}
        self._cells: dict[tuple[tuple[str | None, ...], torch.device, torch.Size], Tensor | None] = {}

    @classmethod
    def for_batch(cls, batch: Mapping[str, Any]) -> MaskInputs:
        """Reuse only projections of this exact batch within the active forward."""
        if not torch.compiler.is_compiling():
            current = _ACTIVE.get()
            masks = current() if current is not None else None
            if masks is not None and not masks._expired and masks.source is batch:
                return masks
        return cls(batch)

    def canvas(
        self, key: str, ref: Tensor, *, spatial_size: tuple[int, int],
        patch_size: tuple[int, int] | None = None,
    ) -> Tensor | None:
        """Project [B, H_px, W_px] to [B, H, W] or flattened [B, P]. True requires full coverage."""
        pixel = self.source.get(key)
        if pixel is None:
            return None
        if not isinstance(pixel, Tensor) or pixel.ndim != 3 or pixel.shape[0] != ref.shape[0]:
            raise ValueError(f"{key} must have shape [B,H,W]")
        h, w = spatial_size
        if h <= 0 or w <= 0 or pixel.shape[1] == 0 or pixel.shape[2] == 0:
            raise ValueError(f"{key} requires positive canvas and projection dimensions")
        grid = (key, ref.device, h, w)
        if grid not in self._canvas:
            fraction = F.adaptive_avg_pool2d(
                pixel.to(device=ref.device, dtype=torch.bool).float().unsqueeze(1), (h, w),
            ).squeeze(1)
            self._canvas[grid] = fraction >= 1.0 - 1e-6
        if patch_size is None:
            return self._canvas[grid]
        tiles = (*grid, *patch_size)
        if tiles not in self._patches:
            self._patches[tiles] = _patch_canvas_valid(self._canvas[grid], patch_size)
        return self._patches[tiles]

    def frame_padding(
        self, key: str, ref: Tensor, *, stream: str, latent_frames: int, temporal_stride: int,
    ) -> Tensor | None:
        """Return [B, F] padding before a consumer selects its supervised frames."""
        pad = self.source.get(key)
        if pad is None:
            return None
        window = (key, ref.device, ref.shape[0], latent_frames, temporal_stride)
        if window not in self._frames:
            self._frames[window] = fold_causal_frame_padding(
                pad, ref, key=key, stream=stream, latent_frames=latent_frames, temporal_stride=temporal_stride,
            )
        return self._frames[window]

    def cells(
        self, raw: Tensor, *, stream: str, valid_key: str | None, pad_key: str, dim_pad_key: str | None,
        keep_key: str | None = None,
    ) -> Tensor | None:
        """Return [B, T, D] valid cells from the declared cell, step and dimension masks."""
        fields = ((valid_key, pad_key, dim_pad_key, keep_key), raw.device, raw.shape)
        if fields not in self._cells:
            step_pad = self.source.get(pad_key)
            if keep_key is not None:
                step_pad = self.step_padding(raw, stream=stream, pad_key=pad_key, keep_key=keep_key)
            self._cells[fields] = _cell_valid(
                raw, stream=stream, step_pad=step_pad,
                cell=self.source.get(valid_key) if valid_key is not None else None,
                dim_pad=self.source.get(dim_pad_key) if dim_pad_key is not None else None,
            )
        return self._cells[fields]

    def step_padding(self, raw: Tensor, *, stream: str, pad_key: str, keep_key: str | None) -> Tensor | None:
        """Return [B, T] step padding, excluding steps explicitly kept for supervision."""
        pad = self.source.get(pad_key)
        keep = self.source.get(keep_key) if keep_key is not None else None
        if pad is None:
            if keep is not None:
                raise ValueError(
                    f"stream {stream!r}: the batch has {keep_key!r} but not "
                    f"{pad_key!r}, so the padded units it keeps are undefined")
            return None
        if raw.ndim < 2:
            raise ValueError(f"stream {stream!r}: step padding requires a [B,T,...] tensor")
        pad = mask_columns(pad, raw, key=pad_key, stream=stream)
        if pad.shape[1] != raw.shape[1]:
            raise ValueError(
                f"stream {stream!r}: batch[{pad_key!r}] has {pad.shape[1]} "
                f"columns, the raw tensor {raw.shape[1]} units on axis 1")
        if keep is not None:
            keep = mask_columns(keep, raw, key=keep_key, stream=stream)
            if keep.shape != pad.shape:
                raise ValueError(
                    f"stream {stream!r}: batch[{keep_key!r}] has shape "
                    f"{tuple(keep.shape)}, batch[{pad_key!r}] {tuple(pad.shape)}")
            pad = pad & ~keep
        return pad
