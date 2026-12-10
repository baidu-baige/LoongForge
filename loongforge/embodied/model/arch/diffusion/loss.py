# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L3 supervision: loss specs, objectives, gates, masks and timestep weights (Lane C).

The protocols these implement live in ``arch/loss_proto.py``; this module holds
the declarations (``LossSpec``, ``LossMaskSpec``, ``WeightRamp``) and the
implementations. A new objective such as a distillation loss is added here
(or in any module) by implementing ``LossObjective``.

The **number** of loss terms differs per model (1 / 2 / 3 / 5 terms), so
``WorldModelSpec.losses`` is a tuple rather than a fixed set of parameters.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn import functional as F

from ..broadcast import DEFAULT_PER_SAMPLE, BroadcastSpec
from ..loss_proto import (
    LossGate,
    LossMask,
    LossObjective,
    Reducer,
    ReducerContext,
    TargetBuilder,
    TimestepWeight,
)
from ..visibility.mask import (
    fold_causal_frame_padding,
    latent_canvas_valid,
    mask_columns,
    patch_canvas_valid,
    video_canvas_valid,
)
from .timesteps import Constant, TimestepSampler, UniformShift

if TYPE_CHECKING:
    from ..geometry import GeometrySpec
    from ..heads.hidden_ref import HiddenStateRef
    from ..layout import TokenLayout
    from ..spec.world import WorldModelSpec

__all__ = [
    "BatchGate",
    "Bsmntw",
    "CosineDistance",
    "FrameDeltaTarget",
    "LossMaskSpec",
    "LossSpec",
    "MaskedMean",
    "MeanSquaredError",
    "PooledMaskedMean",
    "TimestepThresholdGate",
    "TokenMeanSquaredError",
    "UniformWeight",
    "VideoLossMask",
    "WeightRamp",
    "sum_detached_loss_statistics",
    "unfold_frame_delta",
    "validate_pool_order",
]


@dataclass(frozen=True)
class BatchGate:
    """Gate a loss term by a bool ``[B]`` mask stored in ``batch[key]``.

    Covers datasets where only a subset of samples carry supervision for a head
    (e.g. DreamZero's ``has_real_action``). When ``key`` is absent from the
    batch, all samples are active.

    Attributes:
        key: Non-empty batch key holding a bool ``[B]`` tensor.
    """

    key: str

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError(f"BatchGate.key must be a non-empty string, got {self.key!r}")

    @property
    def batch_keys(self) -> tuple[str, ...]:
        return (self.key,)

    def __call__(self, batch: Mapping[str, Any], *,
                 timesteps: Mapping[str, Tensor]) -> Tensor | None:
        del timesteps
        mask = batch.get(self.key)
        if mask is None:
            return None
        if not isinstance(mask, Tensor) or mask.ndim != 1:
            shape = tuple(mask.shape) if isinstance(mask, Tensor) else type(mask).__name__
            raise ValueError(f"BatchGate({self.key!r}): expected a 1-D [B] mask, got {shape}")
        return mask.to(dtype=torch.bool)


@dataclass(frozen=True)
class TimestepThresholdGate:
    """Select samples whose quantized stream timestep is at or below a ceiling.

    Attributes:
        stream: Stream name looked up in ``timesteps``.
        max_timestep: Upper bound on the quantized training timestep.
    """

    stream: str
    max_timestep: float
    batch_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.stream, str) or not self.stream:
            raise ValueError(
                f"TimestepThresholdGate.stream must be a non-empty string, got {self.stream!r}"
            )
        if not math.isfinite(self.max_timestep):
            raise ValueError(
                f"TimestepThresholdGate.max_timestep must be finite, got {self.max_timestep!r}"
            )

    def __call__(self, batch: Mapping[str, Any], *,
                 timesteps: Mapping[str, Tensor]) -> Tensor:
        del batch
        return timesteps[self.stream].float() <= self.max_timestep


def sum_detached_loss_statistics(
    values: Tensor, group: dist.ProcessGroup | None,
) -> tuple[Tensor, int]:
    """All-reduce detached loss numerator/denominator statistics across a DP group."""
    result = values.detach().clone()
    if not dist.is_available() or not dist.is_initialized():
        return result, 1
    dist.all_reduce(result, op=dist.ReduceOp.SUM, group=group)
    return result, dist.get_world_size(group)


def validate_pool_order(
    pool_order: tuple[str, ...], group: dist.ProcessGroup | None = None,
) -> int:
    """Verify loss pool column order agrees across DP ranks and return its count."""
    if dist.is_available() and dist.is_initialized():
        size = dist.get_world_size(group)
        if size > 1:
            rank_orders: list[Any] = [None] * size
            dist.all_gather_object(rank_orders, pool_order, group=group)
            if any(order != pool_order for order in rank_orders):
                raise ValueError(
                    f"Loss pool order differs across data-parallel ranks: {rank_orders}"
                )
    return len(pool_order)


def unfold_frame_delta(
    video: Tensor, *, patch_size: tuple[int, int], frame_start: int = 0,
) -> Tensor:
    """Compute patch-unfolded inter-frame differences on ``video[:, :, frame_start:]``.

    Args:
        video: Clean video latents shaped ``[B, C, F, H, W]``.
        patch_size: Spatial patch height and width ``(ph, pw)``.
        frame_start: Leading frame index where the delta window begins.

    Returns:
        Contiguous ``[B, (F - frame_start - 1) * (H // ph) * (W // pw), C * ph * pw]``
        patch-delta tensor.
    """
    if video.ndim != 5:
        raise ValueError(f"unfold_frame_delta expects [B,C,F,H,W], got {tuple(video.shape)}")
    if frame_start < 0 or video.shape[2] - frame_start < 2:
        raise ValueError(
            f"unfold_frame_delta requires at least 2 frames from frame_start={frame_start}, "
            f"got F={video.shape[2]}"
        )
    window = video[:, :, frame_start:]
    delta = window[:, :, 1:] - window[:, :, :-1]
    batch_size, channels, frames, height, width = delta.shape
    ph, pw = patch_size
    if ph <= 0 or pw <= 0 or height % ph != 0 or width % pw != 0:
        raise ValueError(
            f"unfold_frame_delta patch_size={patch_size} does not divide spatial shape {(height, width)}"
        )
    tokens_per_frame = (height // ph) * (width // pw)
    return F.unfold(
        delta.permute(0, 2, 1, 3, 4).reshape(batch_size * frames, channels, height, width),
        kernel_size=patch_size,
        stride=patch_size,
    ).transpose(1, 2).reshape(
        batch_size, frames * tokens_per_frame, channels * ph * pw
    ).contiguous()


@dataclass(frozen=True)
class FrameDeltaTarget:
    """Build patch-unfolded inter-frame deltas from a clean video stream.

    Implements ``TargetBuilder`` for ``LossSpec.target_fn``.

    Attributes:
        stream: Clean stream name looked up in ``clean_streams``.
        frame_start: Leading latent-frame index where the delta window begins.
    """

    stream: str = "video"
    frame_start: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.stream, str) or not self.stream:
            raise ValueError(
                f"FrameDeltaTarget.stream must be a non-empty string, got {self.stream!r}"
            )
        if isinstance(self.frame_start, bool) or not isinstance(self.frame_start, int) or self.frame_start < 0:
            raise ValueError(
                f"FrameDeltaTarget.frame_start must be a non-negative integer, got {self.frame_start!r}"
            )

    def __call__(
        self,
        batch: Mapping[str, Any],
        clean_streams: Mapping[str, Tensor],
        spec: WorldModelSpec,
    ) -> Tensor:
        del batch
        return unfold_frame_delta(
            clean_streams[self.stream],
            patch_size=spec.geometry.patch_size[1:],
            frame_start=self.frame_start,
        )


@dataclass(frozen=True)
class MaskedMean:
    """Average valid elements across the batch, optionally syncing across DP ranks.

    Low-precision errors (FP16 / BF16) are accumulated in FP32 to prevent
    overflow in valid-element sums.

    Attributes:
        distributed: When True, all-reduce detached numerator and valid-count
            statistics across the DP process group while keeping local gradients
            exact.
    """

    distributed: bool = False

    def __call__(
        self, error: Tensor, *, weight: Tensor | None = None, valid: Tensor | None = None,
        active: Tensor | None = None, layout: TokenLayout | None = None,
        context: ReducerContext | None = None,
    ) -> Tensor:
        del layout
        group = None if context is None else context.group
        if valid is None:
            valid = torch.ones_like(error, dtype=torch.bool)
        if error.shape != valid.shape:
            raise ValueError(f"loss mask shape {valid.shape} does not match {error.shape}")
        if active is not None:
            valid = valid.to(device=error.device) & self._expand(active, error)
        if error.dtype in (torch.float16, torch.bfloat16):
            error = error.float()
        if weight is not None:
            error = error * self._expand(weight, error)
        counted = valid.to(device=error.device, dtype=error.dtype)
        numerator = (error * counted).sum()
        if not self.distributed:
            return numerator / counted.sum().clamp(min=1.0)
        statistics, size = sum_detached_loss_statistics(torch.stack((numerator, counted.sum())), group)
        total, count = statistics.unbind()
        count = count.clamp(min=1.0)
        backward = size * numerator / count
        return backward + (total / count - backward.detach())

    @staticmethod
    def _expand(value: Tensor, error: Tensor) -> Tensor:
        return value.to(device=error.device).reshape(value.shape + (1,) * (error.ndim - value.ndim))


def _reject_valid(valid: Tensor | None, *, objective: str) -> None:
    if valid is not None:
        raise ValueError(
            f"{objective} has no masked reduction, but this loss has a "
            "loss_valid mask; use TokenMeanSquaredError or a Reducer")


def _check_same_shape(prediction: Tensor, target: Tensor, *,
                      objective: str) -> None:
    """Prediction and target must have the **same shape**; no broadcasting."""
    if prediction.shape != target.shape:
        raise ValueError(
            f"{objective}: prediction {tuple(prediction.shape)} and target "
            f"{tuple(target.shape)} have different shapes. A head's output "
            "shape must equal its target shape; a mismatch is not covered up "
            "by broadcasting"
        )
    if prediction.ndim < 2:
        raise ValueError(
            f"{objective}: expected at least 2 dims [B, ...], "
            f"got {tuple(prediction.shape)}"
        )


@dataclass(frozen=True)
class MeanSquaredError:
    """Elementwise squared error averaged over every non-batch axis -> ``[B]``.

    **12 of the 13 models use MSE**, so it is the default. It does not sum first
    and divide later: video tokens outnumber action tokens by two orders of
    magnitude, so summing would let tensor size rather than ``LossSpec.weight``
    decide the relative weight of two losses.
    """

    def unreduced(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Elementwise float32 squared error ``[B, ...]`` for a ``Reducer``."""
        _check_same_shape(prediction, target, objective="MeanSquaredError")
        return (prediction.float() - target.float()).square()

    def __call__(self, prediction: Tensor, target: Tensor, *,
                 valid: Tensor | None = None) -> Tensor:
        _reject_valid(valid, objective="MeanSquaredError")
        return self.unreduced(prediction, target).flatten(1).mean(dim=1)


@dataclass(frozen=True)
class TokenMeanSquaredError:
    """Per-token MSE, then the mean over each sample's valid tokens. ``[B]``.

    The tokens lie on ``axis``: float32 squared error, mean over every other
    non-batch axis, then the mean over ``axis`` counting only ``valid``
    positions (denominator clamped at 1, so a sample with no valid token
    contributes 0, not NaN). Without ``valid`` every token counts.

    The order of the two means is part of the number: averaging all ``T * D``
    elements at once (``MeanSquaredError``) rounds differently. This is the
    reduction of the Wan action losses (VPP2 ``_training_loss_action_only``,
    fastwam ``mot/fastwam.py:613-621``) and, with ``axis=2``, of fastwam's
    per-frame video loss (``:476``, ``.mean(dim=(1, 3, 4))``).

    Attributes:
        axis: The token axis: 1 for actions ``[B, T, D]``, 2 for the latent
            frames of a video ``[B, C, F, H, W]``.
    """

    axis: int = 1

    def __post_init__(self) -> None:
        if self.axis < 1:
            raise ValueError(
                f"TokenMeanSquaredError.axis must be at least 1 (axis 0 is the "
                f"batch), got {self.axis}")

    def unreduced(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Per-unit float32 MSE ``[B, T]`` collapsed over feature axes."""
        _check_same_shape(prediction, target, objective="TokenMeanSquaredError")
        if prediction.ndim < 3 or self.axis >= prediction.ndim or not all(prediction.shape):
            raise ValueError(
                f"TokenMeanSquaredError(axis={self.axis}): expected a nonempty "
                "[B, ...] prediction with the token axis and at least one "
                f"feature axis, got {tuple(prediction.shape)}")
        features = tuple(dim for dim in range(1, prediction.ndim) if dim != self.axis)
        return F.mse_loss(prediction.float(), target.float(), reduction="none").mean(
            dim=features)

    def __call__(self, prediction: Tensor, target: Tensor, *,
                 valid: Tensor | None = None) -> Tensor:
        token_loss = self.unreduced(prediction, target)
        if valid is None:
            return token_loss.mean(dim=1)
        if tuple(valid.shape) != tuple(token_loss.shape):
            raise ValueError(
                f"TokenMeanSquaredError: valid {tuple(valid.shape)} must be "
                f"[B, T] = {tuple(token_loss.shape)}")
        counted = valid.to(device=token_loss.device, dtype=torch.bool).to(dtype=token_loss.dtype)
        return (token_loss * counted).sum(dim=1) / counted.sum(dim=1).clamp(min=1.0)


_PADDING_UNITS = ("step", "video_frame")


@dataclass(frozen=True)
class LossMaskSpec:
    """Per-sample loss mask read from the batch to exclude padded units.

    Reads dataset padding flags (such as ``action_is_pad`` or ``image_is_pad``)
    and masks those padded steps/frames out of loss reduction without changing
    any static tensor shape (unlike L0/L1 alignment ``is_padding`` slots).
    Usable both per stream on ``WorldModelSpec.loss_masks`` and per loss term
    on ``LossSpec.loss_mask``. A batch without ``pad_key`` has no masked units,
    matching legacy ``sample.get("action_is_pad", None)``.

    Attributes:
        pad_key: Batch key of a bool ``[B, N]`` mask, True where the unit is
            padding.
        keep_key: Batch key of a bool ``[B, N]`` mask of padded units that
            still count (VPP2's terminal steps); ``unit="step"`` only.
        unit: ``"step"``: one column per unit on axis 1 of the tensor.
            ``"video_frame"``: one column per pixel frame, folded onto the
            latent frames on axis 2 by the VAE temporal stride.
        valid_key: Optional batch key of a bool ``[B, T, D]`` cell-validity
            mask (True counts); ``unit="step"`` only.
        dim_pad_key: Optional batch key of a bool ``[B, D]`` feature-dimension
            padding mask (True is padded); ``unit="step"`` only.
    """

    pad_key: str
    keep_key: str | None = None
    unit: str = "step"
    valid_key: str | None = None
    dim_pad_key: str | None = None

    def __post_init__(self) -> None:
        if (not self.pad_key or self.keep_key == ""
                or self.valid_key == "" or self.dim_pad_key == ""):
            raise ValueError(
                "LossMaskSpec: pad_key must be a nonempty batch key, and optional "
                "mask keys must be nonempty when given; "
                f"got pad_key={self.pad_key!r}, keep_key={self.keep_key!r}, "
                f"valid_key={self.valid_key!r}, dim_pad_key={self.dim_pad_key!r}")
        if self.keep_key == self.pad_key:
            raise ValueError(
                f"LossMaskSpec: keep_key and pad_key are both {self.pad_key!r}")
        keys = self.batch_keys
        if len(set(keys)) != len(keys):
            raise ValueError(f"LossMaskSpec: mask keys must be distinct, got {keys}")
        if self.unit not in _PADDING_UNITS:
            raise ValueError(
                f"LossMaskSpec.unit must be one of {_PADDING_UNITS}, got {self.unit!r}")
        if self.unit != "step" and any(
                key is not None for key in (self.keep_key, self.valid_key, self.dim_pad_key)):
            raise ValueError(
                f"LossMaskSpec: keep_key/valid_key/dim_pad_key apply to unit='step' only; "
                f"got unit={self.unit!r}")

    @property
    def axis(self) -> int:
        """Axis of the tensor holding the units: 1 for steps, 2 for frames."""
        return 2 if self.unit == "video_frame" else 1

    @property
    def batch_keys(self) -> tuple[str, ...]:
        """The batch keys this declaration reads, in reading order."""
        return tuple(
            key for key in (self.pad_key, self.keep_key, self.valid_key, self.dim_pad_key)
            if key is not None
        )

    def padded(self, batch: Mapping[str, Any], raw: Tensor, *, stream: str,
               temporal_stride: int) -> Tensor | None:
        """Which units of ``raw`` are padding and do not count.

        Only shapes are checked, never values, so this does not sync the host.
        """
        pad = batch.get(self.pad_key)
        keep = None if self.keep_key is None else batch.get(self.keep_key)
        if pad is None:
            if keep is not None:
                raise ValueError(
                    f"stream {stream!r}: the batch has {self.keep_key!r} but not "
                    f"{self.pad_key!r}, so the padded units it keeps are undefined")
            return None
        if raw.ndim <= self.axis or (self.unit == "video_frame" and raw.ndim != 5):
            raise ValueError(
                f"stream {stream!r}: LossMaskSpec(unit={self.unit!r}) counts units "
                f"on axis {self.axis} of a raw "
                f"{'video [B, C, F, H, W]' if self.unit == 'video_frame' else 'tensor'}, "
                f"but the raw tensor is {tuple(raw.shape)}")
        units = int(raw.shape[self.axis])
        if self.unit == "video_frame":
            return fold_causal_frame_padding(
                pad, raw, key=self.pad_key, stream=stream,
                latent_frames=units, temporal_stride=temporal_stride,
            )
        pad = mask_columns(pad, raw, key=self.pad_key, stream=stream)
        if pad.shape[1] != units:
            raise ValueError(
                f"stream {stream!r}: batch[{self.pad_key!r}] has {pad.shape[1]} "
                f"columns, the raw tensor {units} units on axis {self.axis}")
        if keep is not None:
            keep = mask_columns(keep, raw, key=self.keep_key, stream=stream)
            if keep.shape != pad.shape:
                raise ValueError(
                    f"stream {stream!r}: batch[{self.keep_key!r}] is "
                    f"{tuple(keep.shape)}, batch[{self.pad_key!r}] {tuple(pad.shape)}")
            pad = pad & ~keep
        return pad

    def valid(self, batch: Mapping[str, Any], raw: Tensor, *, stream: str,
              temporal_stride: int = 1) -> Tensor | None:
        """Compute the bool loss-validity mask for ``raw``, or ``None`` when unmasked.

        This resolves L3 loss masks (not input preprocessing or value validation):
        only tensor shapes are checked to prevent silent broadcasting, with no
        host synchronization. When ``valid_key`` or ``dim_pad_key`` is configured,
        combines cell validity ``[B, T, D]``, step padding ``[B, T]``, and
        dimension padding ``[B, D]`` into a ``[B, T, D]`` mask; otherwise returns
        ``~self.padded(...)``.
        """
        if self.valid_key is None and self.dim_pad_key is None:
            padded = self.padded(batch, raw, stream=stream, temporal_stride=temporal_stride)
            return None if padded is None else ~padded
        if raw.ndim != 3:
            raise ValueError(f"stream {stream!r}: cell/dim LossMaskSpec requires [B,T,D], got {tuple(raw.shape)}")
        cell = None if self.valid_key is None else batch.get(self.valid_key)
        if cell is not None:
            if not isinstance(cell, Tensor) or tuple(cell.shape) != tuple(raw.shape):
                raise ValueError(
                    f"stream {stream!r}: batch[{self.valid_key!r}] must have shape {tuple(raw.shape)}, "
                    f"got {getattr(cell, 'shape', type(cell).__name__)}"
                )
            cell = cell.to(device=raw.device, dtype=torch.bool)
        step_pad = self.padded(batch, raw, stream=stream, temporal_stride=temporal_stride)
        dim_pad = None if self.dim_pad_key is None else batch.get(self.dim_pad_key)
        if dim_pad is not None:
            expected_dim = (raw.shape[0], raw.shape[2])
            if not isinstance(dim_pad, Tensor) or tuple(dim_pad.shape) != expected_dim:
                raise ValueError(
                    f"stream {stream!r}: batch[{self.dim_pad_key!r}] must have shape {expected_dim}, "
                    f"got {getattr(dim_pad, 'shape', type(dim_pad).__name__)}"
                )
            dim_pad = dim_pad.to(device=raw.device, dtype=torch.bool)
        if cell is None and step_pad is None and dim_pad is None:
            return None
        mask = torch.ones_like(raw, dtype=torch.bool)
        if cell is not None:
            mask &= cell
        if step_pad is not None:
            mask &= ~step_pad.unsqueeze(-1)
        if dim_pad is not None:
            mask &= ~dim_pad.unsqueeze(1)
        return mask


@dataclass(frozen=True)
class VideoLossMask:
    """Per-term L3 video loss mask combining causal frame padding and optional canvas validity.

    Attributes:
        geometry: Model geometry fixing latent grid, spatial patch size and tokens per frame.
        frame_pad_key: Batch key for ``[B, 1 + stride * (window_frames - 1)]`` pixel-frame padding.
        window_frames: Latent frame count covered by ``frame_pad_key``; defaults to
            ``geometry.latent_grid[0]``.
        frame_range: Half-open slice ``(start, stop)`` selecting supervised frames from the window.
        canvas_key: Optional batch key for ``[B, H_px, W_px]`` spatial canvas validity.
        output: ``"latent"`` returns ``[B, C, F, H, W]``; ``"patch"`` returns frame-major ``[B, F * P]``.
    """

    geometry: GeometrySpec
    frame_pad_key: str = "image_is_pad"
    window_frames: int | None = None
    frame_range: tuple[int | None, int | None] = (None, None)
    canvas_key: str | None = "video_spatial_valid_mask"
    output: Literal["latent", "patch"] = "latent"

    def __post_init__(self) -> None:
        if not self.frame_pad_key or self.canvas_key == "":
            raise ValueError("VideoLossMask keys must be non-empty when given")
        if self.canvas_key == self.frame_pad_key:
            raise ValueError(f"VideoLossMask keys must be distinct, got {self.frame_pad_key!r}")
        resolved_frames = (
            self.geometry.latent_grid[0] if self.window_frames is None else self.window_frames
        )
        if isinstance(resolved_frames, bool) or not isinstance(resolved_frames, int) or resolved_frames < 1:
            raise ValueError(
                f"VideoLossMask.window_frames must be positive, got {resolved_frames!r}"
            )
        if not isinstance(self.frame_range, tuple) or len(self.frame_range) != 2:
            raise ValueError(
                f"VideoLossMask.frame_range must be a (start, stop) tuple, got {self.frame_range!r}"
            )
        start, stop, _ = slice(*self.frame_range).indices(resolved_frames)
        if start >= stop:
            raise ValueError("VideoLossMask.frame_range selects no frames")
        if self.output not in ("latent", "patch"):
            raise ValueError(f"Unknown VideoLossMask output: {self.output!r}")
        if self.output == "patch" and self.geometry.patch_size[0] != 1:
            raise ValueError("VideoLossMask patch output requires patch_size[0] == 1")
        object.__setattr__(self, "window_frames", resolved_frames)

    @property
    def batch_keys(self) -> tuple[str, ...]:
        return (
            (self.frame_pad_key,)
            if self.canvas_key is None
            else (self.frame_pad_key, self.canvas_key)
        )

    def valid(
        self,
        batch: Mapping[str, Any],
        raw: Tensor,
        *,
        stream: str,
        temporal_stride: int = 1,
    ) -> Tensor:
        """Compute bool validity mask for ``raw`` over the configured frame slice and canvas."""
        assert self.window_frames is not None
        padded = fold_causal_frame_padding(
            batch.get(self.frame_pad_key), raw, key=self.frame_pad_key, stream=stream,
            latent_frames=self.window_frames, temporal_stride=temporal_stride,
        )
        frame_valid = (
            raw.new_ones((raw.shape[0], self.window_frames), dtype=torch.bool)
            if padded is None else ~padded
        )[:, slice(*self.frame_range)]
        _, h, w = self.geometry.latent_grid
        frames = frame_valid.shape[1]
        if self.output == "latent":
            if raw.ndim != 5 or raw.shape[2:] != (frames, h, w):
                raise ValueError(
                    f"{stream}: latent loss mask expects [B,C,{frames},{h},{w}], "
                    f"got {tuple(raw.shape)}"
                )
            valid = frame_valid[:, None, :, None, None].expand_as(raw)
            spatial = (
                None if self.canvas_key is None
                else video_canvas_valid(batch, raw, spatial_size=(h, w), key=self.canvas_key)
            )
            return valid if spatial is None else valid & spatial

        tokens_per_frame = self.geometry.tokens_per_frame
        if raw.ndim < 2 or raw.shape[1] != frames * tokens_per_frame:
            raise ValueError(
                f"{stream}: patch loss mask expects [B,{frames * tokens_per_frame},...], "
                f"got {tuple(raw.shape)}"
            )
        valid = frame_valid[:, :, None].expand(-1, -1, tokens_per_frame)
        spatial = (
            None if self.canvas_key is None
            else latent_canvas_valid(batch, raw, spatial_size=(h, w), key=self.canvas_key)
        )
        if spatial is not None:
            valid = valid & patch_canvas_valid(spatial, self.geometry.patch_size[1:])[:, None, :]
        return valid.flatten(1)


@dataclass(frozen=True)
class PooledMaskedMean:
    """Mix per-sample means with source-weighted family cell means across DP ranks.

    Attributes:
        mask: Fallback ``LossMaskSpec`` evaluated when ``valid`` is omitted.
        dim_weight_key: Batch key for optional per-dimension weights ``[B, D]``.
        sample_weight_key: Batch key for optional per-sample weights ``[B]``.
        weighted_cells_key: Batch key for bool ``[B]`` pooled-policy flags.
        pool_key: Batch key for bool ``[B, K]`` family pool membership.
        pool_count_key: Batch metadata key for expected pool count ``K``.
    """

    mask: LossMaskSpec = LossMaskSpec(
        "action_is_pad", valid_key="action_mask", dim_pad_key="action_dim_is_pad",
    )
    dim_weight_key: str = "action_dim_loss_weight"
    sample_weight_key: str = "action_loss_weight"
    weighted_cells_key: str = "action_loss_weighted_valid_cells"
    pool_key: str = "action_loss_weighted_valid_cells_pool"
    pool_count_key: str = "action_loss_pool_count"

    def __post_init__(self) -> None:
        for field_name in (
            "dim_weight_key", "sample_weight_key", "weighted_cells_key",
            "pool_key", "pool_count_key",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise ValueError(
                    f"PooledMaskedMean.{field_name} must be a non-empty string, got {value!r}"
                )

    def __call__(
        self, raw: Tensor, *, weight: Tensor | None = None, valid: Tensor | None = None,
        active: Tensor | None = None, layout: TokenLayout | None = None,
        context: ReducerContext | None = None,
    ) -> Tensor:
        del layout
        if raw.ndim != 3:
            raise ValueError("PooledMaskedMean error must have shape [B,T,D]")
        if active is not None:
            raise ValueError("PooledMaskedMean expects pool membership to describe every sample")
        batch = {} if context is None or context.batch is None else context.batch
        group = None if context is None else context.group
        expected_pool_count: int | None = None
        raw_pool_count = batch.get(self.pool_count_key)
        if raw_pool_count is not None:
            if isinstance(raw_pool_count, bool) or not isinstance(raw_pool_count, int) or raw_pool_count < 0:
                raise ValueError(
                    f"{self.pool_count_key} must be a non-negative integer, got {raw_pool_count!r}"
                )
            expected_pool_count = raw_pool_count
        if valid is None:
            resolved = self.mask.valid(batch, raw, stream=self.mask.pad_key)
            valid = torch.ones_like(raw, dtype=torch.bool) if resolved is None else resolved
        if valid.shape != raw.shape:
            raise ValueError(f"mask shape {valid.shape} does not match {raw.shape}")
        valid = valid.to(device=raw.device, dtype=raw.dtype)
        if weight is None:
            weight = raw.new_ones(raw.shape[0])
        dimension_weight = batch.get(self.dim_weight_key)
        if dimension_weight is not None:
            if tuple(dimension_weight.shape) != (raw.shape[0], raw.shape[2]):
                raise ValueError(f"{self.dim_weight_key} must have shape [B,D]")
            dimension_weight = dimension_weight.to(device=raw.device, dtype=raw.dtype)
        element = raw if dimension_weight is None else raw * dimension_weight.unsqueeze(1)
        per_sample = (element * valid).sum(dim=(1, 2)) / valid.sum(dim=(1, 2)).clamp(min=1.0)
        weight = weight.to(device=raw.device, dtype=raw.dtype).reshape(-1)
        if weight.numel() != raw.shape[0]:
            raise ValueError("timestep weight must have shape [B]")
        policy = batch.get(self.weighted_cells_key)
        supplied_policy = policy is not None
        policy = (torch.zeros_like(per_sample, dtype=torch.bool) if policy is None
                  else policy.to(device=raw.device, dtype=torch.bool).reshape(-1))
        if policy.numel() != raw.shape[0]:
            raise ValueError(f"{self.weighted_cells_key} batch mismatch")
        pools = batch.get(self.pool_key)
        if pools is None:
            if expected_pool_count is not None and expected_pool_count > 1:
                if bool(policy.any()):
                    raise ValueError(
                        "Weighted samples require explicit membership when multiple pools are configured"
                    )
                pools = policy.new_zeros((raw.shape[0], expected_pool_count))
            else:
                pools = policy[:, None]
        else:
            pools = pools.to(device=raw.device, dtype=torch.bool)
            if pools.ndim == 1:
                pools = pools.unsqueeze(-1)
            if pools.ndim != 2 or pools.shape[0] != raw.shape[0] or pools.shape[1] <= 0:
                raise ValueError(f"{self.pool_key} must have shape [B,K], K>0")
            if expected_pool_count is not None and pools.shape[1] != expected_pool_count:
                raise ValueError(
                    f"Pool membership requires {expected_pool_count} configured columns"
                )
            memberships = pools.sum(dim=1)
            if bool((memberships > 1).any()):
                raise ValueError("each sample may belong to at most one family pool")
            pool_policy = memberships == 1
            if supplied_policy and not torch.equal(pool_policy, policy):
                raise ValueError("weighted-cell policy disagrees with family pool membership")
            policy = pool_policy
        legacy = ~policy
        cell_weight = valid if dimension_weight is None else valid * dimension_weight.unsqueeze(1)
        sample_weight = batch.get(self.sample_weight_key)
        sample_weight = (torch.ones_like(per_sample) if sample_weight is None
                         else sample_weight.to(device=raw.device, dtype=raw.dtype).reshape(-1))
        if sample_weight.numel() != raw.shape[0]:
            raise ValueError(f"{self.sample_weight_key} batch mismatch")
        if not bool(torch.isfinite(sample_weight).all()) or bool((sample_weight <= 0).any()):
            raise ValueError(f"{self.sample_weight_key} must be finite and positive")
        # Non-unit legacy source weights replace canonical dimension weights.
        nonunit_legacy = legacy & ((sample_weight - 1.0).abs() > 1e-7)
        uniform = (raw * valid).sum(dim=(1, 2)) / valid.sum(dim=(1, 2)).clamp(min=1.0)
        per_sample = torch.where(nonunit_legacy, uniform * sample_weight, per_sample)
        legacy_sum = (per_sample[legacy] * weight[legacy]).sum()
        legacy_count = legacy.sum().to(per_sample.dtype)
        numerators, denominators, counts = [], [], []
        for index in range(pools.shape[1]):
            members = pools[:, index]
            absolute = cell_weight[members]
            relative = absolute / sample_weight[members, None, None]
            denominators.append(relative.sum())
            counts.append((relative.sum(dim=(1, 2)) > 0).sum().to(per_sample.dtype))
            numerators.append((raw[members] * absolute * weight[members, None, None]).sum())
        statistics, size = sum_detached_loss_statistics(torch.stack((
            legacy_sum, legacy_count, *numerators, *denominators, *counts)), group)
        pool_count = pools.shape[1]
        global_numerator = statistics[2:2 + pool_count]
        global_denominator = statistics[2 + pool_count:2 + 2 * pool_count].clamp(min=1e-12)
        global_count = statistics[2 + 2 * pool_count:2 + 3 * pool_count]
        total_count = (statistics[1] + global_count.sum()).clamp(min=1.0)
        local_pools = legacy_sum.new_zeros(())
        global_pools = statistics[0].new_zeros(())
        for index in range(pool_count):
            scale = global_count[index] / global_denominator[index]
            local_pools = local_pools + numerators[index] * scale
            global_pools = global_pools + global_numerator[index] * scale
        backward = size * (legacy_sum + local_pools) / total_count
        global_loss = (statistics[0] + global_pools) / total_count
        return backward + (global_loss - backward.detach())


@dataclass(frozen=True)
class CosineDistance:
    """``1 - cos``, taken along the **last dimension**. Used by the
    self-distillation alignment family (InternW0-Delta ``semantic_future``).

    Attributes:
        eps: Numerical floor passed to ``cosine_similarity``; must be positive.
    """

    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.eps <= 0:
            raise ValueError(
                f"CosineDistance.eps must be positive, got {self.eps}")

    def unreduced(self, prediction: Tensor, target: Tensor) -> Tensor:
        """``1 - cos`` collapsed along the feature axis ``-1``."""
        _check_same_shape(prediction, target, objective="CosineDistance")
        cos = torch.nn.functional.cosine_similarity(
            prediction.float(), target.float(), dim=-1, eps=self.eps)
        return 1.0 - cos

    def __call__(self, prediction: Tensor, target: Tensor, *,
                 valid: Tensor | None = None) -> Tensor:
        _reject_valid(valid, objective="CosineDistance")
        distance = self.unreduced(prediction, target)
        if distance.ndim == 1:
            return distance
        return distance.flatten(1).mean(dim=1)


@lru_cache(maxsize=None)
def _bsmntw_stats(shift: float, steps: int) -> tuple[float, float]:
    """Minimum and mean-normalizer of the bell curve on the training grid.

    Same grid as master ``WanContinuousFlowMatchScheduler``: descending fp64 u
    excluding the endpoint 0, pushed through the shift and scaled to steps.
    """
    u = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)[:-1]
    t = shift * u / (1.0 + (shift - 1.0) * u) * float(steps)
    y = torch.exp(-2.0 * ((t - (steps / 2.0)) / steps) ** 2)
    y_min = float(y.min().item())
    return y_min, float((y - y_min).mean().item())


@dataclass(frozen=True)
class Bsmntw:
    """Bell-shaped, mean-normalized timestep weight (DiffSynth ``bsmntw``).

    ``exp(-2 * ((t - T/2) / T)^2)``, shifted so its minimum on the training
    grid is 0 and divided by its mean there. The grid depends on the source
    stream's ``UniformShift.shift``, which is read from the sampler rather
    than written here a second time. Used by the VPP2 action loss and both
    fastwam losses (master ``scheduler.py:training_weight``).

    Attributes:
        eps: Floor added to the normalizer; master uses 1e-10.
    """

    eps: float = 1e-10

    def check(self, sampler: TimestepSampler, *, loss: str) -> None:
        if isinstance(sampler.distribution, Constant):
            # The grid minimum sits at u=1, so a Constant(1.0) stream would get
            # weight 0 forever: a silently dead loss term (v2 T24).
            raise ValueError(
                f"LossSpec({loss!r}) weights a Constant timestep stream with Bsmntw, "
                "whose weight at sigma=1 is exactly 0; use UniformWeight")
        if not isinstance(sampler.distribution, UniformShift):
            raise ValueError(
                f"LossSpec({loss!r}): Bsmntw normalizes on the UniformShift training "
                f"grid, but the source stream draws from {type(sampler.distribution).__name__}")

    def __call__(self, t: Tensor, *, sampler: TimestepSampler,
                 num_train_timesteps: int) -> Tensor:
        y_min, norm = _bsmntw_stats(float(sampler.distribution.shift), int(num_train_timesteps))
        t = t.to(dtype=torch.float32)
        steps = float(num_train_timesteps)
        y = torch.exp(-2.0 * ((t - (steps / 2.0)) / steps) ** 2)
        weight = (y - y_min) / (norm + self.eps)
        return weight.reshape(()) if weight.numel() == 1 else weight


@dataclass(frozen=True)
class UniformWeight:
    """No timestep-dimension weighting. The default."""

    def check(self, sampler: TimestepSampler, *, loss: str) -> None:
        del sampler, loss

    def __call__(self, t: Tensor, *, sampler: TimestepSampler,
                 num_train_timesteps: int) -> None:
        del t, sampler, num_train_timesteps


@dataclass(frozen=True)
class WeightRamp:
    """Linear ramp-up / decay of a loss weight over training steps.

    Attributes:
        start_step: Step at which the ramp begins.
        end_step: Step at which the end value is reached; equal to
            ``start_step`` gives a step function.
        start_value: Weight at and before ``start_step``.
        end_value: Weight at and after ``end_step``.
    """

    start_step: int = 0
    end_step: int = 0
    start_value: float = 1.0
    end_value: float = 1.0

    def __post_init__(self) -> None:
        if self.start_step < 0 or self.end_step < 0:
            raise ValueError(
                f"WeightRamp steps must be non-negative, got "
                f"start_step={self.start_step}, end_step={self.end_step}"
            )
        if self.end_step < self.start_step:
            raise ValueError(
                f"WeightRamp.end_step({self.end_step}) must not be less than "
                f"start_step({self.start_step})"
            )

    @property
    def is_constant(self) -> bool:
        """Constant weight. Default construction lands here."""
        return self.start_value == self.end_value

    def scale(self, step: int) -> float:
        """Weight multiplier at global training ``step``."""
        if step < 0:
            raise ValueError(f"step must be non-negative, got {step}")
        if self.is_constant:
            return self.start_value
        if step <= self.start_step:
            return self.start_value
        if step >= self.end_step:
            return self.end_value
        span = self.end_step - self.start_step
        ratio = (step - self.start_step) / span
        return self.start_value + ratio * (self.end_value - self.start_value)


@dataclass(frozen=True)
class LossSpec:
    """One supervision loss term on ``WorldModelSpec.losses``, logged as ``loss_<name>``.

    Exactly **one** of ``stream`` and ``head`` may be set: a loss is computed
    either on the output of one stream or on one output head. Setting both is
    ambiguous; setting neither is a dead configuration.

    Attributes:
        name: Term name; the ``metrics`` key is ``loss_<name>``.
        stream: Stream this loss is computed on, or None.
        head: Head this loss is computed on, or None.
        objective: Pointwise / per-sample objective (MSE by default).
        weight: Constant scalar coefficient.
        ramp: Step-dependent weight; overrides ``weight`` when not None.
        broadcast: Which label axes the timestep weighting varies along.
        enabled: False forces the weight to 0 without removing the term.
        weight_of: Timestep-dimension weight (``UniformWeight`` means none).
        target_key: Optional batch key holding the supervision target directly
            (offline teacher features, autoregressive labels, auxiliary heads).
        target_ref: Optional ``HiddenStateRef`` resolving the target from a
            captured stream hidden state (e.g. online self-distillation).
        target_fn: Optional ``TargetBuilder`` deriving the supervision target
            from clean stream tensors during ``WorldModel.add_noise``.
        prediction_range: Optional ``(start, stop)`` token slice applied to
            the head prediction along axis 1 before computing the objective.
        loss_mask: Optional per-term ``LossMask`` (e.g. ``LossMaskSpec``) read
            from the batch to exclude padded steps/frames/canvas regions from
            loss reduction.
        gate: Optional ``LossGate`` for per-sample runtime gating; logs
            ``loss_<name>_active`` when set.
        reducer: Optional ``Reducer`` taking unreduced error, timestep weights,
            ``valid``, ``active`` and ``layout`` before collapsing to a scalar.
    """

    name: str
    stream: str | None = None
    head: str | None = None
    objective: LossObjective = MeanSquaredError()
    weight: float = 1.0
    ramp: WeightRamp | None = None
    broadcast: BroadcastSpec = DEFAULT_PER_SAMPLE
    enabled: bool = True
    weight_of: TimestepWeight = UniformWeight()
    target_key: str | None = None
    target_ref: HiddenStateRef | None = None
    target_fn: TargetBuilder | None = None
    prediction_range: tuple[int, int] | None = None
    loss_mask: LossMask | None = None
    gate: LossGate | None = None
    reducer: Reducer | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("LossSpec.name must be non-empty")
        if (self.stream is None) == (self.head is None):
            raise ValueError(
                f"LossSpec({self.name!r}): exactly one of stream and head must "
                f"be set, got stream={self.stream!r}, head={self.head!r}"
            )
        if self.weight < 0:
            raise ValueError(
                f"LossSpec({self.name!r}).weight must be non-negative, "
                f"got {self.weight}"
            )
        if self.target_key is not None and (not isinstance(self.target_key, str) or not self.target_key):
            raise ValueError(
                f"LossSpec({self.name!r}).target_key must be a non-empty batch key, "
                f"got {self.target_key!r}"
            )
        if self.target_fn is not None and not callable(self.target_fn):
            raise TypeError(
                f"LossSpec({self.name!r}).target_fn must be callable, "
                f"got {type(self.target_fn).__name__}"
            )
        target_sources = sum(
            source is not None for source in (self.target_key, self.target_ref, self.target_fn)
        )
        if target_sources > 1:
            raise ValueError(
                f"LossSpec({self.name!r}): target_key, target_ref and target_fn are mutually exclusive"
            )
        if self.prediction_range is not None and not 0 <= self.prediction_range[0] < self.prediction_range[1]:
            raise ValueError(
                f"LossSpec({self.name!r}).prediction_range must be a non-empty "
                f"non-negative range, got {self.prediction_range}"
            )
        if self.loss_mask is not None and not (
            callable(getattr(self.loss_mask, "valid", None))
            and hasattr(self.loss_mask, "batch_keys")
        ):
            raise TypeError(
                f"LossSpec({self.name!r}).loss_mask must implement LossMask, "
                f"got {type(self.loss_mask).__name__}"
            )

    @property
    def source(self) -> str:
        """Who this loss is computed on."""
        return self.stream if self.stream is not None else str(self.head)

    def weight_at(self, step: int) -> float:
        """Effective scalar coefficient at global ``step``."""
        if not self.enabled:
            return 0.0
        if self.ramp is None:
            return self.weight
        return self.ramp.scale(step)
