# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L3 timestep-dependent loss terms: weights and gates that read the training timestep grid (Lane C).

These implement ``losses/protocols.py`` (``TimestepWeight``, ``LossGate``) and
are the only loss terms that depend on a noise schedule; everything else lives
in ``losses/loss.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import TYPE_CHECKING, ClassVar

import torch
from torch import Tensor

from ..losses.protocols import GateInputs, LossGate, TimestepWeight, WeightInputs
from .timesteps import Constant, ShiftedGrid, TimestepSampler, UniformShift

if TYPE_CHECKING:
    from ..spec.world import WorldModelSpec

__all__ = ["Bsmntw", "GridWeight", "TimestepThresholdGate"]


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


@dataclass(frozen=True)
class GridWeight(TimestepWeight):
    """Per-timestep weight of a ``ShiftedGrid`` training grid (``ShiftedGrid.training_weight``)."""

    preserves_timestep_axes: ClassVar[bool] = True

    def check(self, sampler: TimestepSampler, *, loss: str) -> None:
        if not isinstance(sampler.distribution, ShiftedGrid):
            raise ValueError(
                f"LossSpec({loss!r}): GridWeight reads the ShiftedGrid training grid, but the source stream "
                f"draws from {type(sampler.distribution).__name__}")

    def __call__(self, inputs: WeightInputs) -> Tensor:
        return inputs.sampler.distribution.training_weight(inputs.t)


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
        y_min, norm = _bsmntw_stats(float(inputs.sampler.distribution.shift),
                                    int(inputs.num_train_timesteps))
        t = inputs.t.to(dtype=torch.float32)
        steps = float(inputs.num_train_timesteps)
        y = torch.exp(-2.0 * ((t - (steps / 2.0)) / steps) ** 2)
        weight = (y - y_min) / (norm + self.eps)
        return weight.reshape(()) if weight.numel() == 1 else weight
