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
from functools import cached_property, lru_cache
import math
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn import functional as F

from loongforge.embodied.input_masks import MaskInputs

from ..batch_inputs import BatchInputs, DeclaresBatchInputs
from ..broadcast import DEFAULT_PER_SAMPLE, BroadcastSpec
from ..loss_proto import (
    GateInputs,
    LossGate,
    LossMaskBuilder,
    LossObjective,
    ReduceInputs,
    Reducer,
    TargetBuilder,
    TimestepWeight,
    TypedLossMask,
    WeightInputs,
    _check_loss_mask,
)
from .timesteps import Constant, TimestepSampler, UniformShift, shifted_grid

if TYPE_CHECKING:
    from ..geometry import GeometrySpec
    from ..heads.hidden_ref import HiddenStateRef
    from ..spec.world import WorldModelSpec

__all__ = [
    "BatchGate",
    "BatchKeyMask",
    "Bsmntw",
    "CosineDistance",
    "FrameDeltaTarget",
    "LossMaskSpec",
    "LossSpec",
    "MaskedMean",
    "MeanSquaredError",
    "PooledMaskedMean",
    "SampleMean",
    "UnitMaskedMean",
    "TimestepThresholdGate",
    "TokenMeanSquaredError",
    "VideoLossMask",
    "WeightRamp",
]


@dataclass(frozen=True)
class BatchGate(LossGate):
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

    def __call__(self, inputs: GateInputs) -> Tensor | None:
        mask = inputs.batch.get(self.key)
        if mask is None:
            return None
        if not isinstance(mask, Tensor) or mask.ndim != 1:
            shape = tuple(mask.shape) if isinstance(mask, Tensor) else type(mask).__name__
            raise ValueError(f"BatchGate({self.key!r}): expected a 1-D [B] mask, got {shape}")
        return mask.to(dtype=torch.bool)


@dataclass(frozen=True)
class TimestepThresholdGate(LossGate):
    """Select samples whose quantized stream timestep is at or below a ceiling.

    Attributes:
        stream: Stream name looked up in ``timesteps``.
        max_timestep: Upper bound on the quantized training timestep.
    """

    stream: str
    max_timestep: float

    def __post_init__(self) -> None:
        if not isinstance(self.stream, str) or not self.stream:
            raise ValueError(
                f"TimestepThresholdGate.stream must be a non-empty string, got {self.stream!r}"
            )
        if not math.isfinite(self.max_timestep):
            raise ValueError(
                f"TimestepThresholdGate.max_timestep must be finite, got {self.max_timestep!r}"
            )

    def check(self, spec: WorldModelSpec, *, loss: str) -> None:
        """Validate ``stream`` against the model's diffusion timestep table."""
        timesteps = spec.diffusion.timestep_streams if spec.diffusion is not None else ()
        if self.stream not in timesteps:
            raise ValueError(
                f"LossSpec({loss!r}).gate reads timestep for stream "
                f"{self.stream!r}, which draws no timestep; "
                f"diffusion streams are {sorted(timesteps)} (L3/V6)"
            )

    @property
    def batch_keys(self) -> tuple[str, ...]:
        return ()

    def __call__(self, inputs: GateInputs) -> Tensor:
        return inputs.timesteps[self.stream].float() <= self.max_timestep


def _unfold_frame_delta(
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

    def check(self, spec: WorldModelSpec, *, loss: str) -> None:
        """Validate ``stream`` and temporal patch size against ``spec``."""
        known_streams = set(spec.stream_names)
        if self.stream not in known_streams:
            raise ValueError(
                f"LossSpec({loss!r}).target_fn points at unknown stream "
                f"{self.stream!r}; streams are {sorted(known_streams)} (L3/V6)"
            )
        if spec.stream(self.stream).raw_ndim not in (None, 5):
            raise ValueError(
                f"LossSpec({loss!r}).target_fn FrameDeltaTarget requires a 5-D stream, got {self.stream!r} (L3/V6)"
            )
        if spec.geometry.patch_size[0] != 1:
            raise ValueError(
                f"LossSpec({loss!r}).target_fn FrameDeltaTarget requires temporal "
                f"patch_size[0] == 1, got patch_size={spec.geometry.patch_size} (L3/V6)"
            )
        if spec.geometry.latent_grid[0] - self.frame_start < 2:
            raise ValueError(
                f"LossSpec({loss!r}).target_fn FrameDeltaTarget requires at least 2 frames "
                f"from frame_start={self.frame_start}, got latent_grid[0]={spec.geometry.latent_grid[0]} (L3/V6)"
            )

    def __call__(
        self,
        batch: Mapping[str, Any],
        clean_streams: Mapping[str, Tensor],
        spec: WorldModelSpec,
    ) -> Tensor:
        if spec.geometry.patch_size[0] != 1:
            raise ValueError(
                f"FrameDeltaTarget requires temporal patch_size[0] == 1, "
                f"got patch_size={spec.geometry.patch_size}"
            )
        return _unfold_frame_delta(
            clean_streams[self.stream],
            patch_size=spec.geometry.patch_size[1:],
            frame_start=self.frame_start,
        )


def _sample_weight(weight: Tensor, ref: Tensor, *, name: str) -> Tensor:
    """Align one weight per sample, including scalar timestep weights for a batch of one."""
    batch = ref.shape[0]
    if weight.numel() != batch or (weight.ndim and weight.shape[0] != batch):
        raise ValueError(f"{name} must have shape [B] with B={batch}, got {tuple(weight.shape)}")
    return weight.to(device=ref.device, dtype=ref.dtype).reshape(batch)


def _sum_detached_loss_statistics(
    values: Tensor, group: dist.ProcessGroup | None,
) -> tuple[Tensor, int]:
    """All-reduce detached loss numerator/denominator statistics across a DP group."""
    result = values.detach().clone()
    if group is None or not dist.is_available() or not dist.is_initialized():
        return result, 1
    dist.all_reduce(result, op=dist.ReduceOp.SUM, group=group)
    return result, dist.get_world_size(group)


def _distributed_straight_through(
    local_numerator: Tensor, global_numerator: Tensor, denom: Tensor, world_size: int,
) -> Tensor:
    """Return the detached global mean with exact local DP straight-through gradients."""
    # Cancel the local value before scaling. This leaves the forward value
    # identical on every rank and keeps the factor that offsets DDP averaging.
    local_delta = local_numerator - local_numerator.detach()
    return global_numerator / denom + world_size * local_delta / denom


def _check_sample_weights(loss: LossSpec) -> None:
    if not loss.broadcast.is_per_sample:
        raise ValueError(
            f"LossSpec({loss.name!r}).broadcast={loss.broadcast.axes} requires a reducer "
            f"that supports per-frame or per-token weights, got {type(loss.reducer).__name__}")


@dataclass(frozen=True)
class SampleMean(Reducer):
    """Average per-sample objective values over active samples after timestep weighting."""

    def check(self, loss: LossSpec) -> None:
        _check_sample_weights(loss)

    def check_mask(self, loss: LossSpec, mask: LossMaskBuilder | None, *, stream: str) -> None:
        if mask is not None:
            loss.objective.check_mask(mask, loss=loss.name, stream=stream)

    def __call__(self, objective: LossObjective, inputs: ReduceInputs) -> Tensor:
        error = objective(inputs.prediction, inputs.target, valid_mask=inputs.valid_mask)
        if error.shape != inputs.prediction.shape[:1]:
            raise ValueError(f"SampleMean needs one error per sample, got {tuple(error.shape)}")
        if error.dtype in (torch.float16, torch.bfloat16):
            error = error.float()
        if inputs.weight is not None:
            error = error * _sample_weight(inputs.weight, error, name="SampleMean timestep weight")
        if inputs.active is None:
            return error.mean()
        if inputs.active.shape != error.shape:
            raise ValueError(f"active shape {inputs.active.shape} must match batch {error.shape}")
        active = inputs.active.to(device=error.device, dtype=torch.bool)
        return torch.where(active, error, 0.0).sum() / active.sum(dtype=error.dtype).clamp(min=1.0)


@dataclass(frozen=True)
class MaskedMean(Reducer):
    """Average valid elements across the batch, optionally syncing across DP ranks.

    Weights are per sample by default. The explicit frame axis addresses F in
    video errors [B,C,F,H,W] or the retained frame axis in [B,F] errors.

    Low-precision errors (FP16 / BF16) are accumulated in FP32 to prevent
    overflow in valid-element sums.

    Attributes:
        distributed: When True, all-reduce detached numerator and valid-count
            statistics across the DP process group while keeping local gradients
            exact.
    """

    distributed: bool = False

    def check(self, loss: LossSpec) -> None:
        axes = loss.broadcast.axes
        if loss.weight_of is not None and axes not in ((), ("frame",)):
            raise ValueError(f"LossSpec({loss.name!r}): MaskedMean cannot align weight axes {axes}")
        if axes == ("frame",) and loss.objective.unit_axis not in (None, 2):
            raise ValueError(f"LossSpec({loss.name!r}) requires axis=2 for frame weighting")

    def check_mask(self, loss: LossSpec, mask: LossMaskBuilder | None, *, stream: str) -> None:
        if loss.objective.unit_axis is not None and isinstance(mask, TypedLossMask) and mask.mask_kind != "unit":
            raise ValueError(f"LossSpec({loss.name!r}): MaskedMean needs a unit mask for [B, T] errors on {stream!r}")

    def check_raw_mask(self, loss: LossSpec, mask: LossMaskBuilder, *, raw_ndim: int) -> None:
        if (raw_ndim > 2 and loss.objective.elementwise
                and isinstance(mask, TypedLossMask) and mask.mask_kind == "unit"):
            raise ValueError(f"LossSpec({loss.name!r}): MaskedMean needs an element mask for {raw_ndim}-D errors")

    def __call__(self, objective: LossObjective, inputs: ReduceInputs) -> Tensor:
        error = objective.unreduced(inputs.prediction, inputs.target)
        valid_mask, active, weight = inputs.valid_mask, inputs.active, inputs.weight
        if valid_mask is None:
            valid_mask = torch.ones_like(error, dtype=torch.bool)
        else:
            valid_mask = valid_mask.to(device=error.device, dtype=torch.bool)
            if valid_mask.shape != error.shape:
                if valid_mask.ndim != error.ndim or valid_mask.shape[0] != error.shape[0] or any(
                    dim not in (1, expected) for dim, expected in zip(valid_mask.shape[1:], error.shape[1:])
                ):
                    raise ValueError(f"loss mask shape {valid_mask.shape} does not match {error.shape}")
                valid_mask = valid_mask.expand_as(error)
        if active is not None:
            if active.shape != error.shape[:1]:
                raise ValueError(f"active shape {active.shape} must match batch {error.shape[:1]}")
            active = self._expand(active.to(dtype=torch.bool), error)
            valid_mask = valid_mask & active
        if inputs.valid_mask is not None or active is not None:
            # Clear overflowed padding before weighting. Clone preserves the error's reduction order.
            error = error.clone().masked_fill_(~valid_mask, 0.0)
        if error.dtype in (torch.float16, torch.bfloat16):
            error = error.float()
        if weight is not None:
            error = error * self._align_weight(weight, error, inputs)
        counted = valid_mask.to(device=error.device, dtype=error.dtype)
        numerator = error.sum()
        if not self.distributed:
            return numerator / counted.sum().clamp(min=1.0)
        statistics, size = _sum_detached_loss_statistics(
            torch.stack((numerator, counted.sum())), inputs.context.group)
        total, count = statistics.unbind()
        return _distributed_straight_through(numerator, total, count.clamp(min=1.0), size)

    @staticmethod
    def _align_weight(weight: Tensor, error: Tensor, inputs: ReduceInputs) -> Tensor:
        if not inputs.weight_axes:
            per_sample = _sample_weight(weight, error, name="MaskedMean timestep weight")
            return MaskedMean._expand(per_sample, error)
        if inputs.weight_axes != ("frame",) or inputs.prediction.ndim != 5:
            raise ValueError(f"MaskedMean cannot align weight axes {inputs.weight_axes} to {tuple(error.shape)}")
        batch, _, frames, _, _ = inputs.prediction.shape
        if weight.shape != (batch, frames) or error.shape not in (weight.shape, inputs.prediction.shape):
            raise ValueError(
                f"frame weight must be [{batch},{frames}] for video errors, "
                f"got weight {tuple(weight.shape)} and error {tuple(error.shape)}")
        weight = weight.to(device=error.device, dtype=error.dtype)
        return weight if error.ndim == 2 else weight[:, None, :, None, None]

    @staticmethod
    def _expand(value: Tensor, error: Tensor) -> Tensor:
        return value.to(device=error.device).reshape(value.shape + (1,) * (error.ndim - value.ndim))


@dataclass(frozen=True)
class UnitMaskedMean(Reducer):
    """Masked mean inside each unit, then the plain mean over all units.

    A unit is one latent frame of one sample. Per unit the reduction is
    ``sum(error * weight * valid) / (sum(valid) + eps)``; the term is the mean
    of that over every ``(sample, unit)``, so a unit with no valid element
    contributes 0 and still counts in the denominator. This is LingBot-VA's
    reduction for both its video and its action loss.

    Units are read off the error's layout: axis 2 of a 5-D ``[B, C, F, H, W]``
    error, or ``F`` contiguous groups of the token axis of a 3-D ``[B, F * T,
    D]`` error, ``F`` taken from the frame weight. Without a frame weight a
    3-D error is one unit per sample.

    Attributes:
        eps: Added to every unit's valid count.
    """

    eps: float = 1e-6

    def check(self, loss: LossSpec) -> None:
        if loss.gate is not None:
            raise ValueError(f"LossSpec({loss.name!r}).gate is incompatible with UnitMaskedMean")
        if not loss.objective.elementwise:
            raise ValueError(f"LossSpec({loss.name!r}): UnitMaskedMean needs an elementwise objective")
        if loss.broadcast.axes not in ((), ("frame",)):
            raise ValueError(f"LossSpec({loss.name!r}): UnitMaskedMean weights per sample or per frame")

    def __call__(self, objective: LossObjective, inputs: ReduceInputs) -> Tensor:
        if inputs.active is not None:
            raise ValueError("UnitMaskedMean does not gate samples")
        error = objective.unreduced(inputs.prediction, inputs.target).float()
        valid = inputs.valid_mask
        if valid is not None:
            valid = valid.to(device=error.device, dtype=torch.bool).expand_as(error)
            error = error.masked_fill(~valid, 0.0)
        weight = inputs.weight
        batch = error.shape[0]
        if error.ndim == 5:
            units = error.shape[2]
        elif error.ndim == 3 and weight is not None and weight.ndim == 2:
            units = weight.shape[1]
        elif error.ndim == 3:
            units = 1
        else:
            raise ValueError(f"UnitMaskedMean takes 5-D video or 3-D token errors, got {tuple(error.shape)}")
        if weight is not None:
            weight = weight.to(device=error.device, dtype=error.dtype)
            if weight.ndim == 0:
                weight = weight.reshape(1, 1).expand(batch, 1)
            weight = weight.reshape(batch, -1)
            if weight.shape[1] not in (1, units):
                raise ValueError(f"UnitMaskedMean weight {tuple(weight.shape)} does not match {units} units")
        if error.ndim == 5:
            error = error.movedim(2, 1).reshape(batch, units, -1)
            valid = None if valid is None else valid.movedim(2, 1).reshape(batch, units, -1)
        else:
            if error.shape[1] % units:
                raise ValueError(f"UnitMaskedMean: {error.shape[1]} tokens do not split into {units} frames")
            error = error.reshape(batch, units, -1)
            valid = None if valid is None else valid.reshape(batch, units, -1)
        if weight is not None:
            error = error * weight[:, :, None]
        count = (error.new_full((batch, units), float(error.shape[2])) if valid is None
                 else valid.sum(dim=2, dtype=error.dtype))
        return (error.sum(dim=2) / (count + self.eps)).mean()


@dataclass(frozen=True)
class BatchKeyMask(DeclaresBatchInputs):
    """An element mask read verbatim from the batch, True where the element counts.

    Serves both as a ``StreamNoising.value_mask`` (``__call__``) and as a loss
    mask (``valid``). The batch tensor must already have the raw tensor's
    shape; nothing is folded or broadcast.

    Attributes:
        key: Batch key of the bool mask.
    """

    key: str

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError(f"BatchKeyMask.key must be a non-empty string, got {self.key!r}")

    @property
    def batch_inputs(self) -> BatchInputs:
        return ((self.key, torch.bool),)

    @property
    def batch_keys(self) -> tuple[str, ...]:
        return (self.key,)

    @property
    def mask_kind(self) -> Literal["unit", "element"]:
        return "element"

    def valid(self, batch: Mapping[str, Any], raw: Tensor, *, stream: str,
              temporal_stride: int = 1) -> Tensor | None:
        mask = batch.get(self.key)
        if mask is None:
            return None
        if not isinstance(mask, Tensor) or tuple(mask.shape) != tuple(raw.shape):
            shape = tuple(mask.shape) if isinstance(mask, Tensor) else type(mask).__name__
            raise ValueError(f"stream {stream!r}: batch[{self.key!r}] must have the raw shape {tuple(raw.shape)}, "
                             f"got {shape}")
        return mask.to(device=raw.device, dtype=torch.bool)

    def __call__(self, batch: Mapping[str, Any], raw: Tensor) -> Tensor | None:
        return self.valid(batch, raw, stream=self.key)


def _require_all(condition: Tensor, message: str) -> None:
    """Check custom tensor batches without blocking the host on device results."""
    if condition.is_cuda:
        torch._assert_async(condition.all(), message)
    elif not bool(condition.all()):
        raise ValueError(message)


@dataclass(frozen=True)
class PooledMaskedMean(Reducer, DeclaresBatchInputs):
    """Combine per-sample means and pooled means of valid cells for [B, T, D] errors.

    Each unpooled row contributes its mean over valid cells. Each pool contributes
    its weighted cell mean times its number of rows with positive cell weight.
    Pool denominators use dimension weights divided by the sample weight.
    One collective sums two unpooled statistics and three per pool across DP ranks.

    Attributes:
        dim_weight_key: Batch key for optional per-dimension weights ``[B, D]``.
        sample_weight_key: Batch key for optional per-sample weights ``[B]``.
        weighted_cells_key: Batch key for bool ``[B]`` pooled-policy flags.
        pool_key: Batch key for bool ``[B, K]`` pool membership.
        pool_count_key: Batch metadata key for expected pool count ``K``.
        nonunit_sample_overrides_dim: On unpooled rows, a non-unit sample weight
            replaces dimension weights. By default the weights multiply.
        distributed: When True, all-reduce detached statistics across the DP
            process group while preserving exact local straight-through grads.
    """

    dim_weight_key: str
    sample_weight_key: str
    weighted_cells_key: str
    pool_key: str
    pool_count_key: str
    nonunit_sample_overrides_dim: bool = False
    distributed: bool = False

    def __post_init__(self) -> None:
        for field_name, value in (
            ("dim_weight_key", self.dim_weight_key),
            ("sample_weight_key", self.sample_weight_key),
            ("weighted_cells_key", self.weighted_cells_key),
            ("pool_key", self.pool_key),
            ("pool_count_key", self.pool_count_key),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(
                    f"PooledMaskedMean.{field_name} must be a non-empty string, got {value!r}"
                )

    def check(self, loss: LossSpec) -> None:
        if loss.gate is not None:
            raise ValueError(f"LossSpec({loss.name!r}).gate is incompatible with PooledMaskedMean")
        if loss.objective.unit_axis is not None:
            raise ValueError(f"LossSpec({loss.name!r}): PooledMaskedMean requires [B, T, D] errors, got unit errors")
        _check_sample_weights(loss)

    def check_mask(self, loss: LossSpec, mask: LossMaskBuilder | None, *, stream: str) -> None:
        if isinstance(mask, TypedLossMask) and mask.mask_kind != "element":
            raise ValueError(f"LossSpec({loss.name!r}): PooledMaskedMean needs an element mask on {stream!r}")

    @property
    def batch_inputs(self) -> BatchInputs:
        return (
            (self.dim_weight_key, torch.float32),
            (self.sample_weight_key, torch.float32),
            (self.weighted_cells_key, torch.bool),
            (self.pool_key, torch.bool),
            (self.pool_count_key, None),
        )

    @staticmethod
    def _tensor(batch: Mapping[str, Any], key: str) -> Tensor | None:
        value = batch.get(key)
        if value is not None and not isinstance(value, Tensor):
            raise TypeError(f"{key} must be a tensor")
        return value

    def _pool_membership(self, batch: Mapping[str, Any], error: Tensor) -> tuple[Tensor, Tensor]:
        """Return [B] pooled flags and [B, K] membership with the same K on every rank."""
        count = batch.get(self.pool_count_key)
        if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 0):
            raise ValueError(f"{self.pool_count_key} must be a non-negative integer, got {count!r}")
        size = error.shape[0]
        policy = self._tensor(batch, self.weighted_cells_key)
        if policy is not None:
            if policy.shape != (size,):
                raise ValueError(f"{self.weighted_cells_key} must have shape [B]")
            policy = policy.to(device=error.device, dtype=torch.bool)
        pools = self._tensor(batch, self.pool_key)
        if pools is None:
            # A rank with no pooled rows must still contribute all configured columns.
            if policy is None:
                policy = error.new_zeros(size, dtype=torch.bool)
            elif count not in (None, 1):
                _require_all(~policy, "Weighted samples require membership in a configured pool")
            if count is None or count == 1:
                return policy, policy[:, None]
            return policy, policy.new_zeros((size, count))

        pools = pools.to(device=error.device, dtype=torch.bool)
        if pools.ndim == 1:
            pools = pools.unsqueeze(-1)
        if pools.ndim != 2 or pools.shape[0] != size:
            raise ValueError(f"{self.pool_key} must have shape [B,K]")
        if pools.shape[1] == 0 and count is None:
            raise ValueError(f"Empty {self.pool_key} requires {self.pool_count_key}=0")
        if count is not None and pools.shape[1] != count:
            raise ValueError(f"Pool membership requires {count} configured columns")
        memberships = pools.sum(dim=1)
        _require_all(memberships <= 1, "each sample may belong to at most one pool")
        pooled = memberships == 1
        if policy is not None:
            _require_all(pooled == policy, "weighted-cell policy disagrees with pool membership")
        return pooled, pools

    def __call__(self, objective: LossObjective, inputs: ReduceInputs) -> Tensor:
        if inputs.active is not None:
            raise ValueError("PooledMaskedMean expects pool membership to describe every sample")
        if inputs.weight_axes:
            raise ValueError("PooledMaskedMean only supports per-sample timestep weights")
        error = objective.unreduced(inputs.prediction, inputs.target)
        if error.ndim != 3:
            raise ValueError("PooledMaskedMean error must have shape [B,T,D]")
        # Accumulate in FP32 so the empty-pool denominator floor survives FP16.
        if error.dtype in (torch.float16, torch.bfloat16):
            error = error.float()
        batch = inputs.context.batch if inputs.context.batch is not None else {}
        pooled, pools = self._pool_membership(batch, error)
        valid_mask = inputs.valid_mask
        if valid_mask is None:
            valid_mask = torch.ones_like(error)
        else:
            if valid_mask.shape != error.shape:
                raise ValueError(f"mask shape {valid_mask.shape} does not match {error.shape}")
            valid_mask = valid_mask.to(device=error.device, dtype=torch.bool)
            # Preserve the error's strides and exclude invalid cells before either weighted sum.
            error = error.clone().masked_fill_(~valid_mask, 0.0)
            valid_mask = valid_mask.to(dtype=error.dtype)

        dim_weight = self._tensor(batch, self.dim_weight_key)
        if dim_weight is not None:
            if dim_weight.shape != (error.shape[0], error.shape[2]):
                raise ValueError(f"{self.dim_weight_key} must have shape [B,D]")
            dim_weight = dim_weight.to(device=error.device, dtype=error.dtype).unsqueeze(1)
        sample_weight = self._tensor(batch, self.sample_weight_key)
        if sample_weight is None:
            sample_weight = error.new_ones(error.shape[0])
        else:
            sample_weight = _sample_weight(sample_weight, error, name=self.sample_weight_key)
            _require_all(torch.isfinite(sample_weight) & (sample_weight > 0),
                         f"{self.sample_weight_key} must be finite and positive")
        timestep_weight = (
            error.new_ones(error.shape[0]) if inputs.weight is None
            else _sample_weight(inputs.weight, error, name="timestep weight")
        )

        # Unpooled rows count once each, including rows with no valid cells.
        valid_count = valid_mask.sum(dim=(1, 2)).clamp(min=1.0)
        element = error if dim_weight is None else error * dim_weight
        per_sample = element.sum(dim=(1, 2)) / valid_count
        if self.nonunit_sample_overrides_dim:
            uniform = per_sample if dim_weight is None else error.sum(dim=(1, 2)) / valid_count
            override = ~pooled & ((sample_weight - 1.0).abs() > 1e-7)
            per_sample = torch.where(override, uniform * sample_weight, per_sample)
        else:
            per_sample = per_sample * sample_weight
        unpooled_sum = (per_sample * timestep_weight).masked_fill(pooled, 0).sum()
        unpooled_count = (~pooled).sum().to(error.dtype)

        cell_weight = valid_mask if dim_weight is None else valid_mask * dim_weight
        relative = (cell_weight / sample_weight[:, None, None]).sum(dim=(1, 2))
        weighted = (error * cell_weight * timestep_weight[:, None, None]).sum(dim=(1, 2))
        numerators = torch.where(pools, weighted[:, None], 0.0).sum(dim=0)
        denominators = torch.where(pools, relative[:, None], 0.0).sum(dim=0)
        counts = (pools & (relative[:, None] > 0)).sum(dim=0).to(error.dtype)
        packed = torch.cat((torch.stack((unpooled_sum, unpooled_count)), numerators, denominators, counts))
        if self.distributed:
            statistics, size = _sum_detached_loss_statistics(packed, inputs.context.group)
        else:
            statistics, size = packed.detach(), 1
        global_num, global_denom, global_count = statistics[2:].reshape(3, pools.shape[1]).unbind()
        total_count = (statistics[1] + global_count.sum()).clamp(min=1.0)
        scale = global_count / global_denom.clamp(min=1e-12)
        return _distributed_straight_through(
            unpooled_sum + (numerators * scale).sum(),
            statistics[0] + (global_num * scale).sum(),
            total_count,
            size,
        )


def _reject_valid_mask(valid_mask: Tensor | None, *, objective: str) -> None:
    if valid_mask is not None:
        raise ValueError(
            f"{objective} has no masked reduction, but this loss has a "
            "loss_valid_mask; use TokenMeanSquaredError or a masked reducer")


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
class MeanSquaredError(LossObjective):
    """Elementwise squared error averaged over every non-batch axis -> ``[B]``.

    **12 of the 13 models use MSE**, so it is the default. It does not sum first
    and divide later: video tokens outnumber action tokens by two orders of
    magnitude, so summing would let tensor size rather than ``LossSpec.weight``
    decide the relative weight of two losses.
    """

    elementwise = True

    def unreduced(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Elementwise float32 squared error ``[B, ...]`` for a ``Reducer``."""
        _check_same_shape(prediction, target, objective="MeanSquaredError")
        return (prediction.float() - target.float()).square()

    def __call__(self, prediction: Tensor, target: Tensor, *,
                 valid_mask: Tensor | None = None) -> Tensor:
        _reject_valid_mask(valid_mask, objective="MeanSquaredError")
        return self.unreduced(prediction, target).flatten(1).mean(dim=1)


@dataclass(frozen=True)
class TokenMeanSquaredError(LossObjective):
    """Per-token MSE, then the mean over each sample's valid tokens. ``[B]``.

    The tokens lie on ``axis``: float32 squared error, mean over every other
    non-batch axis, then the mean over ``axis`` counting only ``valid_mask``
    positions (denominator clamped at 1, so a sample with no valid token
    contributes 0, not NaN). Without ``valid_mask`` every token counts.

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

    @property
    def unit_axis(self) -> int:
        return self.axis

    def check_mask(self, mask: LossMaskBuilder, *, loss: str, stream: str) -> None:
        """Reject non-unit masks when SampleMean delegates masking to the objective."""
        if isinstance(mask, TypedLossMask) and mask.mask_kind != "unit":
            raise ValueError(
                f"LossSpec({loss!r}): {type(mask).__name__} on stream {stream!r} "
                "produces a non-unit validity mask that TokenMeanSquaredError "
                "(unit-level [B, T]) cannot reduce with SampleMean (L3/V6)"
            )

    def unreduced(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Per-unit float32 MSE ``[B, T]`` collapsed over feature axes."""
        return self._token_mse(prediction, target, None)

    def _token_mse(self, prediction: Tensor, target: Tensor, valid: Tensor | None) -> Tensor:
        _check_same_shape(prediction, target, objective="TokenMeanSquaredError")
        if prediction.ndim < 3 or self.axis >= prediction.ndim or not all(prediction.shape):
            raise ValueError(
                f"TokenMeanSquaredError(axis={self.axis}): expected a nonempty "
                "[B, ...] prediction with the token axis and at least one "
                f"feature axis, got {tuple(prediction.shape)}")
        if valid is not None:
            expected = (prediction.shape[0], prediction.shape[self.axis])
            if valid.shape != expected:
                raise ValueError(
                    f"TokenMeanSquaredError: valid_mask {tuple(valid.shape)} must be [B, T] = {expected}")
            # Exclude padding before MSE: a masked infinite residual also poisons its backward pass.
            keep = valid.reshape(expected + (1,) * (prediction.ndim - 2)).movedim(1, self.axis)
            prediction = torch.where(keep, prediction, 0.0)
            target = torch.where(keep, target, 0.0)
        features = tuple(dim for dim in range(1, prediction.ndim) if dim != self.axis)
        return F.mse_loss(prediction.float(), target.float(), reduction="none").mean(dim=features)

    def __call__(self, prediction: Tensor, target: Tensor, *,
                 valid_mask: Tensor | None = None) -> Tensor:
        if valid_mask is None:
            return self.unreduced(prediction, target).mean(dim=1)
        counted = valid_mask.to(device=prediction.device, dtype=torch.bool)
        loss = self._token_mse(prediction, target, counted)
        return loss.sum(dim=1) / counted.sum(dim=1, dtype=loss.dtype).clamp(min=1)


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
        keys = self.batch_keys
        if self.pad_key is None or any(not isinstance(key, str) or not key for key in keys):
            raise ValueError(
                "LossMaskSpec: pad_key must be a nonempty batch key, and optional "
                "mask keys must be nonempty when given; "
                f"got pad_key={self.pad_key!r}, keep_key={self.keep_key!r}, "
                f"valid_key={self.valid_key!r}, dim_pad_key={self.dim_pad_key!r}")
        if self.keep_key == self.pad_key:
            raise ValueError(
                f"LossMaskSpec: keep_key and pad_key are both {self.pad_key!r}")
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
    def is_cell_mask(self) -> bool:
        """Whether this spec produces a 3-D ``[B, T, D]`` cell/dim mask."""
        return self.valid_key is not None or self.dim_pad_key is not None

    @property
    def mask_kind(self) -> Literal["unit", "element"]:
        """Granularity of the tensor returned by :meth:`valid`."""
        return "element" if self.is_cell_mask else "unit"

    @property
    def batch_keys(self) -> tuple[str, ...]:
        """The batch keys this declaration reads, in reading order."""
        return tuple(
            key for key in (self.pad_key, self.keep_key, self.valid_key, self.dim_pad_key)
            if key is not None
        )

    def covers_stream(self, batch: Mapping[str, Any], *, frames: int, temporal_stride: int) -> bool:
        """A full pixel window must be folded before removing any clean latent frames."""
        pad = batch.get(self.pad_key)
        return (self.unit == "video_frame" and isinstance(pad, Tensor)
                and pad.ndim == 2 and pad.shape[1] == 1 + temporal_stride * (frames - 1))

    def padded(self, batch: Mapping[str, Any], raw: Tensor, *, stream: str,
               temporal_stride: int) -> Tensor | None:
        """Which units of ``raw`` are padding and do not count.

        Only shapes are checked, never values, so this does not sync the host.
        """
        masks = MaskInputs.for_batch(batch)
        if self.unit == "step":
            return masks.step_padding(raw, stream=stream, pad_key=self.pad_key, keep_key=self.keep_key)
        if batch.get(self.pad_key) is None:
            return None
        if raw.ndim != 5:
            raise ValueError(
                f"stream {stream!r}: LossMaskSpec(unit='video_frame') counts units "
                f"on axis 2 of a raw video [B, C, F, H, W], but the raw tensor is {tuple(raw.shape)}")
        return masks.frame_padding(self.pad_key, raw, stream=stream, latent_frames=raw.shape[2],
                                   temporal_stride=temporal_stride)

    def valid(self, batch: Mapping[str, Any], raw: Tensor, *, stream: str,
              temporal_stride: int = 1) -> Tensor | None:
        """Return valid units or cells for loss reduction, or None when unmasked."""
        if self.is_cell_mask:
            return MaskInputs.for_batch(batch).cells(
                raw, stream=stream, valid_key=self.valid_key, pad_key=self.pad_key,
                dim_pad_key=self.dim_pad_key, keep_key=self.keep_key,
            )
        padded = self.padded(batch, raw, stream=stream, temporal_stride=temporal_stride)
        return None if padded is None else ~padded


@dataclass(frozen=True)
class VideoLossMask:
    """Build a video loss mask from causal frame padding and optional canvas validity.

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
    frame_pad_key: str
    window_frames: int | None = None
    frame_range: tuple[int | None, int | None] = (None, None)
    canvas_key: str | None = None
    output: Literal["latent", "patch"] = "latent"

    def __post_init__(self) -> None:
        if not isinstance(self.frame_pad_key, str) or not self.frame_pad_key:
            raise ValueError("VideoLossMask.frame_pad_key must be a non-empty string")
        if self.canvas_key is not None and (not isinstance(self.canvas_key, str) or not self.canvas_key):
            raise ValueError("VideoLossMask.canvas_key must be a non-empty string when given")
        if self.canvas_key == self.frame_pad_key:
            raise ValueError(f"VideoLossMask keys must be distinct, got {self.frame_pad_key!r}")
        resolved_frames = self.resolved_window_frames
        if isinstance(resolved_frames, bool) or not isinstance(resolved_frames, int) or resolved_frames < 1:
            raise ValueError(
                f"VideoLossMask.window_frames must be positive, got {resolved_frames!r}"
            )
        if not isinstance(self.frame_range, tuple) or len(self.frame_range) != 2:
            raise ValueError(
                f"VideoLossMask.frame_range must be a (start, stop) tuple, got {self.frame_range!r}"
            )
        for bound in self.frame_range:
            if bound is not None and (type(bound) is not int or not -resolved_frames <= bound <= resolved_frames):
                raise ValueError(f"Invalid frame_range={self.frame_range} for {resolved_frames} latent frames")
        start, stop = self.resolved_frame_range
        if start >= stop:
            raise ValueError("VideoLossMask.frame_range selects no frames")
        if self.output not in ("latent", "patch"):
            raise ValueError(f"Unknown VideoLossMask output: {self.output!r}")
        if self.output == "patch" and self.geometry.patch_size[0] != 1:
            raise ValueError("VideoLossMask patch output requires patch_size[0] == 1")

    @property
    def resolved_window_frames(self) -> int:
        """Use the current geometry when the spec leaves the window implicit."""
        return self.geometry.latent_grid[0] if self.window_frames is None else self.window_frames

    @cached_property
    def resolved_frame_range(self) -> tuple[int, int]:
        """Resolve open and negative bounds during validation, outside the compiled forward."""
        start, stop, _ = slice(*self.frame_range).indices(self.resolved_window_frames)
        return start, stop

    @property
    def mask_kind(self) -> Literal["unit", "element"]:
        """Granularity of the tensor returned by :meth:`valid`."""
        return "element" if self.output == "latent" else "unit"

    @property
    def batch_keys(self) -> tuple[str, ...]:
        return (
            (self.frame_pad_key,)
            if self.canvas_key is None
            else (self.frame_pad_key, self.canvas_key)
        )

    def covers_stream(self, batch: Mapping[str, Any], *, frames: int, temporal_stride: int) -> bool:
        """Explicit subwindows already select the supervised frames."""
        if self.output != "latent":
            return False
        window_frames = self.resolved_window_frames
        start, stop = self.resolved_frame_range
        # Flow targets always end at the last stream frame. A shorter window
        # shares this endpoint, and valid() checks its selected length.
        if window_frames > frames or stop != window_frames:
            raise ValueError(
                f"VideoLossMask frame_range={self.frame_range} must select the end of the "
                f"flow window ({window_frames} frames in a stream of {frames})")
        return window_frames == frames and start == 0

    def valid(
        self,
        batch: Mapping[str, Any],
        raw: Tensor,
        *,
        stream: str,
        temporal_stride: int = 1,
    ) -> Tensor | None:
        """Compute bool validity mask for ``raw`` over the configured frame slice and canvas."""
        window_frames = self.resolved_window_frames
        start, stop = self.resolved_frame_range
        frames = stop - start
        _, h, w = self.geometry.latent_grid
        if self.output == "latent":
            if raw.ndim != 5 or raw.shape[2:] != (frames, h, w):
                raise ValueError(
                    f"{stream}: latent loss mask expects [B,C,{frames},{h},{w}], "
                    f"got {tuple(raw.shape)}"
                )
        else:
            tokens_per_frame = self.geometry.tokens_per_frame
            if raw.ndim < 2 or raw.shape[1] != frames * tokens_per_frame:
                raise ValueError(
                    f"{stream}: patch loss mask expects [B,{frames * tokens_per_frame},...], "
                    f"got {tuple(raw.shape)}"
                )
        raw_frame_pad = batch.get(self.frame_pad_key)
        raw_canvas = None if self.canvas_key is None else batch.get(self.canvas_key)
        if raw_frame_pad is None and raw_canvas is None:
            return None
        masks = MaskInputs.for_batch(batch)
        padded = masks.frame_padding(
            self.frame_pad_key, raw, stream=stream,
            latent_frames=window_frames, temporal_stride=temporal_stride,
        )
        frame_valid = (
            raw.new_ones((raw.shape[0], window_frames), dtype=torch.bool)
            if padded is None else ~padded
        )[:, start:stop]
        spatial = None
        if self.canvas_key is not None:
            spatial = masks.canvas(self.canvas_key, raw, spatial_size=(h, w),
                                   patch_size=self.geometry.patch_size[1:] if self.output == "patch" else None)
        if self.output == "latent":
            valid_mask = frame_valid[:, None, :, None, None].expand_as(raw)
            return valid_mask if spatial is None else valid_mask & spatial[:, None, None]

        valid_mask = frame_valid[:, :, None].expand(-1, -1, self.geometry.tokens_per_frame)
        if spatial is not None:
            valid_mask = valid_mask & spatial[:, None, :]
        return valid_mask.flatten(1)


@dataclass(frozen=True)
class CosineDistance(LossObjective):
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
                 valid_mask: Tensor | None = None) -> Tensor:
        _reject_valid_mask(valid_mask, objective="CosineDistance")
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
class Bsmntw(TimestepWeight):
    """Bell-shaped, mean-normalized timestep weight (DiffSynth ``bsmntw``).

    ``exp(-2 * ((t - T/2) / T)^2)``, shifted so its minimum on the training
    grid is 0 and divided by its mean there. The grid depends on the source
    stream's ``UniformShift.shift``, which is read from the sampler rather
    than written here a second time. Used by the VPP2 action loss and both
    fastwam losses (master ``scheduler.py:training_weight``).

    Attributes:
        eps: Floor added to the normalizer; master uses 1e-10.
        grid_dtype: Precision of the grid statistics. ``float32`` computes
            them on the float32 ``shifted_grid`` exactly as LingBot-VA's
            scheduler builds its weight table: ``(y - min) * (N / sum)``.
    """

    eps: float = 1e-10
    grid_dtype: torch.dtype = torch.float64
    preserves_timestep_axes: ClassVar[bool] = True

    def check(self, sampler: TimestepSampler, *, loss: str) -> None:
        if isinstance(sampler.distribution, Constant):
            # The grid minimum sits at u=1, so a Constant(1.0) stream would get
            # weight 0 forever: a silently dead loss term (v2 T24).
            raise ValueError(
                f"LossSpec({loss!r}) weights a Constant timestep stream with Bsmntw, "
                "whose weight at sigma=1 is exactly 0; leave weight_of as None")
        if not isinstance(sampler.distribution, UniformShift):
            raise ValueError(
                f"LossSpec({loss!r}): Bsmntw normalizes on the UniformShift training "
                f"grid, but the source stream draws from {type(sampler.distribution).__name__}")

    def __call__(self, inputs: WeightInputs) -> Tensor:
        shift = float(inputs.sampler.distribution.shift)
        t = inputs.t.to(dtype=torch.float32)
        steps = float(inputs.num_train_timesteps)
        y = torch.exp(-2.0 * ((t - (steps / 2.0)) / steps) ** 2)
        if self.grid_dtype == torch.float32:
            y_min, scale = _bsmntw_stats_fp32(shift, int(inputs.num_train_timesteps))
            weight = (y - y_min) * scale
        else:
            y_min, norm = _bsmntw_stats(shift, int(inputs.num_train_timesteps))
            weight = (y - y_min) / (norm + self.eps)
        return weight.reshape(()) if weight.numel() == 1 else weight


@lru_cache(maxsize=None)
def _bsmntw_stats_fp32(shift: float, steps: int) -> tuple[float, float]:
    """Minimum and ``N / sum`` scale of the bell curve on the float32 grid."""
    t = shifted_grid(shift, steps) * steps
    y = torch.exp(-2 * ((t - steps / 2) / steps) ** 2)
    shifted = y - y.min()
    return float(y.min()), float(steps / shifted.sum())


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
        weight_of: Optional timestep weight. None leaves errors unweighted.
        target_key: Optional batch key holding the supervision target directly
            (offline teacher features, autoregressive labels, auxiliary heads).
        target_ref: Optional ``HiddenStateRef`` resolving the target from a
            captured stream hidden state (e.g. online self-distillation).
        target_fn: Optional ``TargetBuilder`` deriving the supervision target
            from clean stream tensors during ``WorldModel.add_noise``.
        loss_mask: Optional ``LossMaskBuilder`` for this term. ``LossMaskSpec``
            handles step, frame and cell masks. ``VideoLossMask`` combines
            frame padding with spatial validity for latent or patch targets.
        gate: Optional ``LossGate`` for per-sample runtime gating; logs
            ``loss_<name>_active`` when set.
        reducer: Strategy that applies the objective and reduces the term to a
            scalar. The default ``SampleMean`` weights and averages per-sample losses.
    """

    name: str
    stream: str | None = None
    head: str | None = None
    objective: LossObjective = MeanSquaredError()
    weight: float = 1.0
    ramp: WeightRamp | None = None
    broadcast: BroadcastSpec = DEFAULT_PER_SAMPLE
    enabled: bool = True
    weight_of: TimestepWeight | None = None
    target_key: str | None = None
    loss_mask: LossMaskBuilder | None = None
    gate: LossGate | None = None
    reducer: Reducer = SampleMean()
    target_ref: HiddenStateRef | None = None
    target_fn: TargetBuilder | None = None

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
        if self.target_ref is not None:
            from ..heads.hidden_ref import HiddenStateRef

            if not isinstance(self.target_ref, HiddenStateRef):
                raise TypeError(
                    f"LossSpec({self.name!r}).target_ref must be a HiddenStateRef, "
                    f"got {type(self.target_ref).__name__}"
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
        if self.loss_mask is not None:
            _check_loss_mask(self.loss_mask, f"LossSpec({self.name!r}).loss_mask")
        if self.stream is not None and self.loss_mask is not None:
            raise ValueError("stream losses take their valid_mask from WorldModelSpec.loss_masks")
        if not isinstance(self.objective, LossObjective):
            raise TypeError(
                f"LossSpec({self.name!r}).objective must implement LossObjective, "
                f"got {type(self.objective).__name__}"
            )
        if self.weight_of is not None and not isinstance(self.weight_of, TimestepWeight):
            raise TypeError(
                f"LossSpec({self.name!r}).weight_of must implement TimestepWeight, "
                f"got {type(self.weight_of).__name__}"
            )
        if self.gate is not None and not isinstance(self.gate, LossGate):
            raise TypeError(
                f"LossSpec({self.name!r}).gate must implement LossGate, "
                f"got {type(self.gate).__name__}"
            )
        if not isinstance(self.reducer, Reducer):
            raise TypeError(
                f"LossSpec({self.name!r}).reducer must implement Reducer, "
                f"got {type(self.reducer).__name__}"
            )
        self.reducer.check(self)

    @property
    def uses_stream_target(self) -> bool:
        """Whether this term uses the raw flow target and its stream mask."""
        return self.target_ref is None and self.target_fn is None and self.target_key is None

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
