# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L3 loss protocols: the contracts ``WorldModel`` computes losses through.

``WorldModel`` only ever calls these four interfaces, so a new kind of loss
(self-distillation, classification, a custom reduction) is one class that
implements one of them; nothing in ``builder.py`` changes. The implementations
and the ``LossSpec`` declaration live in ``diffusion/loss.py``.

This module imports no other arch module at runtime, so any package can
implement a protocol without an import cycle.

``LossGate``, ``Reducer`` and ``TimestepWeight`` each take one frozen inputs
object (``GateInputs``, ``ReduceInputs``, ``WeightInputs``) instead of a
keyword list. An implementation reads the fields it needs, so a field that
only another implementation uses never appears in its signature.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from torch import Tensor

if TYPE_CHECKING:
    from .diffusion.timesteps import TimestepSampler
    from .layout import TokenLayout

__all__ = ["GateInputs", "LossGate", "LossObjective", "ReduceInputs", "Reducer",
           "TimestepWeight", "WeightInputs"]


@dataclass(frozen=True)
class GateInputs:
    """What a ``LossGate`` may read.

    Attributes:
        batch: The training batch; empty when ``compute_losses`` got none.
        timesteps: Stream name to the training timestep
            (``DiffusionRuntime.model_timesteps``).
    """

    batch: Mapping[str, Any]
    timesteps: Mapping[str, Tensor]


@dataclass(frozen=True)
class ReduceInputs:
    """One loss term before reduction, as a ``Reducer`` receives it.

    ``weight``, ``valid_mask`` and ``active`` change the number. A reducer that
    does not implement one of them must raise when it is not None; ignoring
    it would silently drop a timestep weight, the padding or a gate.

    Attributes:
        prediction: Head output ``[B, ...]``.
        target: Regression target, same shape as ``prediction``.
        weight: Timestep weight from ``LossSpec.weight_of``, ``[B]`` or
            ``[B, units]``; None for no weighting.
        valid_mask: bool ``[B, T]`` over the objective's token axis, True
            where the unit counts; None when every unit counts.
        active: bool ``[B]`` from ``LossSpec.gate``, True where the sample
            counts; None when every sample counts.
        layout: The model's ``TokenLayout``, for per-token reductions.
    """

    prediction: Tensor
    target: Tensor
    weight: Tensor | None = None
    valid_mask: Tensor | None = None
    active: Tensor | None = None
    layout: TokenLayout | None = None


@dataclass(frozen=True)
class WeightInputs:
    """What a ``TimestepWeight`` may read.

    Attributes:
        t: Training timesteps of the source stream
            (``DiffusionRuntime.model_timesteps``).
        sampler: The source stream's ``TimestepSampler``.
        num_train_timesteps: ``FlowSchedule.num_train_timesteps``.
    """

    t: Tensor
    sampler: TimestepSampler
    num_train_timesteps: int


class LossObjective(ABC):
    """What is computed between prediction and target, producing ``[B]``.

    Why not a ``"mse"`` / ``"cosine"`` string: in the existing code that shows
    up as three separate ``if`` chains (weighting, logging, backward), so adding
    an objective means editing three places. As an object it has one
    implementation site.

    Why it returns ``[B]`` rather than a scalar: besides ``LossSpec.weight_at``
    there is per-sample weighting (``LossSpec.weight_of``) and gating
    (``LossSpec.gate``), and applying either after the batch mean is not
    equivalent. Models whose timestep weight varies per frame or token pass a
    ``Reducer`` on ``LossSpec.reducer``, which receives the unreduced
    elementwise error.
    """

    @abstractmethod
    def unreduced(self, prediction: Tensor, target: Tensor) -> Tensor:
        """``[B, ...]`` x ``[B, ...]`` -> ``[B, ...]`` elementwise error, no reduction.

        Implementations define the pointwise objective (squared error, cosine
        distance, etc.) without collapsing any axis. Used by ``Reducer`` to
        apply per-frame or per-token weighting before reduction.
        """
        ...

    @abstractmethod
    def __call__(self, prediction: Tensor, target: Tensor, *,
                 valid_mask: Tensor | None = None) -> Tensor:
        """``[B, ...]`` x ``[B, ...]`` -> ``[B]`` per-sample loss.

        ``valid_mask`` is a bool ``[B, T]`` over the objective's token axis
        (True counts); an objective without a masked reduction raises when
        given one.
        """
        ...


class Reducer(ABC):
    """Reduces an uncollapsed error tensor to a 0-D scalar term (Lane C v2 §1.5).

    Used when weighting or masking must happen *before* collapsing intra-sample
    axes (e.g. per-frame ``bsmntw`` in DreamZero / LingBot-VA, whole-batch
    masked token means in GR00T, or DP-collective reductions in InternW0-Delta).

    The reducer receives the ``objective`` and the term's ``ReduceInputs``,
    and can choose whether to call ``objective(prediction, target,
    valid_mask=...)`` or ``objective.unreduced(prediction, target)`` before
    applying weights and collapsing.
    """

    @abstractmethod
    def __call__(self, objective: LossObjective, inputs: ReduceInputs) -> Tensor:
        """Compute one loss term from ``objective``, returning a 0-D scalar tensor.

        Raises when ``inputs.weight``, ``inputs.valid_mask`` or
        ``inputs.active`` is set and this reducer does not implement it.
        """
        ...


class LossGate(ABC):
    """Per-sample runtime gate for a loss term (Lane C v2 §1.9, §1.17).

    Returns a bool ``[B]`` tensor (True counts) or ``None`` when every sample in
    the batch is active. Gated-out samples contribute 0 while keeping the head
    output attached to the autograd graph so DDP/FSDP never hangs on an all-off
    micro-batch.
    """

    @property
    @abstractmethod
    def batch_keys(self) -> tuple[str, ...]:
        """Batch keys the shell should forward into ``WorldModel`` when present."""
        ...

    @abstractmethod
    def __call__(self, inputs: GateInputs) -> Tensor | None:
        """Return bool ``[B]`` active mask, or ``None`` for all active."""
        ...


class TimestepWeight(ABC):
    """Timestep-dimension loss weight: per-sample or per-unit weight from ``t``.

    The input is the training timestep ``DiffusionRuntime.model_timesteps``
    (already cast per ``RngPolicy``), not sigma: the Wan family computes its
    weight from the cast t in float32, and multiplying sigma back by
    ``num_train_timesteps`` misses by one bf16 step (Lane C v2 §1.4).

    No weighting is ``LossSpec.weight_of=None``, not an implementation that
    returns None.
    """

    def check(self, sampler: TimestepSampler, *, loss: str) -> None:
        """Construction-time check against the source stream's sampler.

        The default accepts every sampler; override it when the weight is
        only defined for some distributions.
        """

    @abstractmethod
    def __call__(self, inputs: WeightInputs) -> Tensor:
        """Training timesteps -> weights, ``[B]`` or ``[B, units]``."""
        ...
