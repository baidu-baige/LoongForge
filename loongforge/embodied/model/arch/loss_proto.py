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
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, runtime_checkable

from torch import Tensor

if TYPE_CHECKING:
    import torch.distributed as dist

    from .diffusion.loss import LossSpec
    from .diffusion.timesteps import TimestepSampler
    from .layout import TokenLayout
    from .spec.world import WorldModelSpec

__all__ = [
    "GateInputs", "LossGate", "LossMaskBuilder", "LossObjective",
    "ReduceInputs", "Reducer", "ReducerContext", "SpecCheckable", "StreamWindowMask",
    "TargetBuilder", "TimestepWeight", "TypedLossMask", "WeightInputs",
]


@runtime_checkable
class SpecCheckable(Protocol):
    """Optional construction-time spec check implemented by targets or gates."""

    def check(self, spec: WorldModelSpec, *, loss: str) -> None:
        ...


@runtime_checkable
class TypedLossMask(Protocol):
    """Optional mask-granularity declaration on a ``LossMaskBuilder``."""

    @property
    def mask_kind(self) -> Literal["unit", "element"]:
        ...


@dataclass(frozen=True)
class GateInputs:
    """Encoded batch (empty when omitted) and training timesteps by stream."""

    batch: Mapping[str, Any]
    timesteps: Mapping[str, Tensor]


@dataclass(frozen=True)
class ReducerContext:
    """Per-step DP group and encoded batch forwarded uniformly to every ``Reducer``."""

    group: dist.ProcessGroup | None = None
    batch: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ReduceInputs:
    """Inputs for one loss term after target alignment and clean-prefix slicing.

    ``weight`` holds timestep weights. True in ``valid_mask`` counts a unit or
    element and True in ``active`` counts a sample. The layout and the step's
    shared context are available to reducers that need them.
    """

    prediction: Tensor
    target: Tensor
    weight: Tensor | None = None
    valid_mask: Tensor | None = None
    active: Tensor | None = None
    layout: TokenLayout | None = None
    context: ReducerContext = ReducerContext()
    weight_axes: tuple[str, ...] = ()


@dataclass(frozen=True)
class WeightInputs:
    """Training timesteps and sampler of the source stream, plus the schedule length."""

    t: Tensor
    sampler: TimestepSampler
    num_train_timesteps: int


class LossObjective(ABC):
    """The two error granularities available to a reducer."""

    # True only when unreduced errors retain all prediction axes.
    elementwise = False

    @property
    def unit_axis(self) -> int | None:
        """Input axis retained in a [B, units] error, if the objective guarantees that form."""
        return None

    def check_mask(self, mask: LossMaskBuilder, *, loss: str, stream: str) -> None:
        """Reject known incompatible masks when the reducer delegates masking to this objective."""

    @abstractmethod
    def unreduced(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Return errors with the token, frame or element axes needed for weighting."""
        ...

    @abstractmethod
    def __call__(self, prediction: Tensor, target: Tensor, *,
                 valid_mask: Tensor | None = None) -> Tensor:
        """Return [B] errors, counting only True positions in an optional [B, T] mask.

        Objectives without masked reduction must reject a supplied mask.
        """
        ...


class Reducer(ABC):
    """Choose the objective's granularity and reduce one term to a scalar."""

    def check(self, loss: LossSpec) -> None:
        """Check local constraints when the loss term is declared."""

    def check_mask(self, loss: LossSpec, mask: LossMaskBuilder | None, *, stream: str) -> None:
        """Check the effective mask once the source stream and inherited masks are known."""

    def check_raw_mask(self, loss: LossSpec, mask: LossMaskBuilder, *, raw_ndim: int) -> None:
        """Check known raw stream shapes. Auxiliary projections may have a different rank."""

    @abstractmethod
    def __call__(self, objective: LossObjective, inputs: ReduceInputs) -> Tensor:
        """Apply or reject each supplied weight, validity mask and gate."""
        ...


@runtime_checkable
class LossMaskBuilder(Protocol):
    """Build a validity mask for a stream or an individual loss term.

    ``valid()`` returns a bool tensor aligned with the loss target or error
    (True counts), or ``None`` when every unit in the batch is valid.
    """

    @property
    def batch_keys(self) -> tuple[str, ...]:
        """Batch keys the shell should forward into ``WorldModel`` when present."""
        ...

    def valid(self, batch: Mapping[str, Any], raw: Tensor, *, stream: str,
              temporal_stride: int = 1) -> Tensor | None:
        """Compute a bool validity mask aligned with ``raw`` (True counts), or ``None`` when unmasked.

        Only reads batch mask flags and aligns them to ``raw``'s shape/device; shape checks
        prevent silent broadcasting and never inspect tensor values or mutate inputs.
        """
        ...


@runtime_checkable
class StreamWindowMask(LossMaskBuilder, Protocol):
    """A per-term video mask that can cover the entire stream including clean frames."""

    def covers_stream(self, batch: Mapping[str, Any], *, frames: int, temporal_stride: int) -> bool:
        """Return True to align the mask before slicing off the clean prefix."""
        ...


def _check_loss_mask(mask: object, owner: str) -> None:
    """Validate structural conformance to the ``LossMaskBuilder`` protocol."""
    if not (
        isinstance(mask, LossMaskBuilder)
        and callable(mask.valid)
        and isinstance(mask.batch_keys, tuple)
        and all(isinstance(key, str) for key in mask.batch_keys)
    ):
        raise TypeError(
            f"{owner} must implement LossMaskBuilder (e.g. LossMaskSpec) with valid() and tuple[str, ...] batch_keys, "
            f"got {type(mask).__name__}"
        )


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

    # Pointwise weights inherit the sampler's axes. Other weights can construct per-unit values.
    preserves_timestep_axes: ClassVar[bool] = False

    def check(self, sampler: TimestepSampler, *, loss: str) -> None:
        """Construction-time check against the source stream's sampler.

        The default accepts every sampler; override it when the weight is
        only defined for some distributions.
        """

    @abstractmethod
    def __call__(self, inputs: WeightInputs) -> Tensor:
        """Training timesteps -> weights, ``[B]`` or ``[B, units]``."""
        ...


class TargetBuilder(Protocol):
    """Builds a derived supervision target from clean stream tensors (Lane C).

    Called by ``WorldModel.add_noise`` with the batch, the (value-masked) clean
    stream tensors, and the active ``WorldModelSpec`` so derived targets such as
    inter-frame deltas live on ``LossSpec.target_fn`` rather than in a
    ``WorldModel`` subclass.
    """

    def __call__(self, batch: Mapping[str, Any], clean_streams: Mapping[str, Tensor],
                 spec: WorldModelSpec) -> Tensor:
        """Return the supervision target tensor for one ``LossSpec``."""
        ...
