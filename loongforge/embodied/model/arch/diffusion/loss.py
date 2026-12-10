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
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from ..broadcast import DEFAULT_PER_SAMPLE, BroadcastSpec
from ..loss_proto import (GateInputs, LossGate, LossObjective, ReduceInputs, Reducer,
                          TimestepWeight, WeightInputs)
from .timesteps import Constant, TimestepSampler, UniformShift

__all__ = [
    "BatchGate",
    "Bsmntw",
    "CosineDistance",
    "LossMaskSpec",
    "LossSpec",
    "MeanSquaredError",
    "SampleMean",
    "TokenMeanSquaredError",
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
class SampleMean(Reducer):
    """Default reducer: mean over samples, applying per-sample weights and gates.

    Calls ``objective(prediction, target, valid_mask=valid_mask)`` to get
    ``[B]`` per-sample losses, multiplies by ``weight`` if present, then
    computes the mean over ``active`` samples (clamped denominator when all are
    gated off). This is the per-sample reduction used by 12 of the 13 models
    without per-frame / per-token weighting.
    """

    def __call__(self, objective: LossObjective, inputs: ReduceInputs) -> Tensor:
        """``objective(prediction, target, valid_mask=...) -> [B]``, then weighted mean."""
        per_sample = objective(inputs.prediction, inputs.target,
                               valid_mask=inputs.valid_mask)
        if inputs.weight is not None:
            per_sample = per_sample * inputs.weight.to(
                device=per_sample.device, dtype=per_sample.dtype).reshape(-1)
        if inputs.active is None:
            return per_sample.mean()
        counted = inputs.active.to(dtype=per_sample.dtype)
        return (per_sample * counted).sum() / counted.sum().clamp(min=1.0)


def _reject_valid_mask(valid_mask: Tensor | None, *, objective: str) -> None:
    if valid_mask is not None:
        raise ValueError(
            f"{objective} has no masked reduction, but this loss has a "
            "loss_valid_mask; use TokenMeanSquaredError or a Reducer")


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
    non-batch axis, then the mean over ``axis`` counting only ``valid``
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
                 valid_mask: Tensor | None = None) -> Tensor:
        token_loss = self.unreduced(prediction, target)
        if valid_mask is None:
            return token_loss.mean(dim=1)
        if tuple(valid_mask.shape) != tuple(token_loss.shape):
            raise ValueError(
                f"TokenMeanSquaredError: valid_mask {tuple(valid_mask.shape)} must be "
                f"[B, T] = {tuple(token_loss.shape)}")
        counted = valid_mask.to(device=token_loss.device, dtype=torch.bool).to(dtype=token_loss.dtype)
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
    """

    pad_key: str
    keep_key: str | None = None
    unit: str = "step"

    def __post_init__(self) -> None:
        if not self.pad_key or self.keep_key == "":
            raise ValueError(
                "LossMaskSpec: pad_key must be a nonempty batch key, and so must "
                f"keep_key when given; got pad_key={self.pad_key!r}, "
                f"keep_key={self.keep_key!r}")
        if self.keep_key == self.pad_key:
            raise ValueError(
                f"LossMaskSpec: keep_key and pad_key are both {self.pad_key!r}")
        if self.unit not in _PADDING_UNITS:
            raise ValueError(
                f"LossMaskSpec.unit must be one of {_PADDING_UNITS}, got {self.unit!r}")
        if self.keep_key is not None and self.unit != "step":
            raise ValueError(
                f"LossMaskSpec.keep_key applies to unit='step' only; a padded "
                f"{self.unit} has no counterpart of a kept terminal step")

    @property
    def axis(self) -> int:
        """Axis of the tensor holding the units: 1 for steps, 2 for frames."""
        return 2 if self.unit == "video_frame" else 1

    @property
    def batch_keys(self) -> tuple[str, ...]:
        """The batch keys this declaration reads, in reading order."""
        return (self.pad_key,) if self.keep_key is None else (self.pad_key, self.keep_key)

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
        pad = self._columns(pad, self.pad_key, raw, stream=stream)
        if self.unit == "video_frame":
            pad = self._fold_frames(pad, units, temporal_stride, stream=stream)
        elif pad.shape[1] != units:
            raise ValueError(
                f"stream {stream!r}: batch[{self.pad_key!r}] has {pad.shape[1]} "
                f"columns, the raw tensor {units} units on axis {self.axis}")
        if keep is not None:
            keep = self._columns(keep, self.keep_key, raw, stream=stream)
            if keep.shape != pad.shape:
                raise ValueError(
                    f"stream {stream!r}: batch[{self.keep_key!r}] is "
                    f"{tuple(keep.shape)}, batch[{self.pad_key!r}] {tuple(pad.shape)}")
            pad = pad & ~keep
        return pad

    @staticmethod
    def _columns(mask: Any, key: str, raw: Tensor, *, stream: str) -> Tensor:
        if not isinstance(mask, Tensor) or mask.ndim != 2 or mask.shape[0] != raw.shape[0]:
            shape = tuple(mask.shape) if isinstance(mask, Tensor) else type(mask).__name__
            raise ValueError(
                f"stream {stream!r}: batch[{key!r}] must be a [B={raw.shape[0]}, N] "
                f"mask, got {shape}")
        return mask.to(device=raw.device, dtype=torch.bool)

    def _fold_frames(self, pad: Tensor, frames: int, stride: int, *, stream: str) -> Tensor:
        columns = int(pad.shape[1])
        if stride < 1 or columns != 1 + stride * (frames - 1):
            raise ValueError(
                f"stream {stream!r}: batch[{self.pad_key!r}] has {columns} pixel-frame "
                f"columns, which do not fold onto {frames} latent frames with VAE "
                f"temporal stride {stride} (that needs 1 + {stride} x ({frames} - 1))")
        tail = pad[:, 1:].reshape(pad.shape[0], frames - 1, stride).all(dim=2)
        return torch.cat([pad[:, :1], tail], dim=1)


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
    """

    eps: float = 1e-10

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
        y_min, norm = _bsmntw_stats(float(inputs.sampler.distribution.shift),
                                    int(inputs.num_train_timesteps))
        t = inputs.t.to(dtype=torch.float32)
        steps = float(inputs.num_train_timesteps)
        y = torch.exp(-2.0 * ((t - (steps / 2.0)) / steps) ** 2)
        weight = (y - y_min) / (norm + self.eps)
        return weight.reshape(()) if weight.numel() == 1 else weight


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
        weight_of: Timestep-dimension weight; None weights every timestep
            equally.
        target_key: Optional batch key holding the supervision target directly
            (offline teacher features, autoregressive labels, auxiliary heads).
        loss_mask: Optional per-term ``LossMaskSpec`` read from the batch, for
            explicit (``target_key`` / head) targets only. Flow targets take
            ``WorldModelSpec.loss_masks[stream]`` instead, sliced with the
            clean prefix.
        gate: Optional ``LossGate`` for per-sample runtime gating; logs
            ``loss_<name>_active`` when set.
        reducer: ``Reducer`` that turns ``objective``, prediction and target
            into the scalar term. ``SampleMean`` (default) reduces per sample;
            per-frame / per-token weighting needs a custom one.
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
    loss_mask: LossMaskSpec | None = None
    gate: LossGate | None = None
    reducer: Reducer = SampleMean()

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
        if self.loss_mask is not None and not isinstance(self.loss_mask, LossMaskSpec):
            raise TypeError(
                f"LossSpec({self.name!r}).loss_mask must be a LossMaskSpec, "
                f"got {type(self.loss_mask).__name__}"
            )
        # Flow targets have per-stream loss_masks; declaring a per-term loss_mask
        # would create ambiguity and would skip clean_prefix slicing.
        if self.stream is not None and self.loss_mask is not None:
            raise ValueError(
                f"LossSpec({self.name!r}): stream losses take their valid_mask from "
                f"WorldModelSpec.loss_masks[{self.stream!r}], not LossSpec.loss_mask; "
                f"declaring both is ambiguous"
            )
        # isinstance checks for the four abstract base classes.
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
