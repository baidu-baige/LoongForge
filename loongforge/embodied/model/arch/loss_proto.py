# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L3 loss protocols: the contracts ``WorldModel`` computes losses through.

``WorldModel`` only ever calls these four interfaces, so a new kind of loss
(self-distillation, classification, a custom reduction) is one class that
implements one of them; nothing in ``builder.py`` changes. The implementations
and the ``LossSpec`` declaration live in ``diffusion/loss.py``.

This module imports no other arch module at runtime, so any package can
implement a protocol without an import cycle.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from torch import Tensor

if TYPE_CHECKING:
    import torch.distributed as dist

    from .diffusion.timesteps import TimestepSampler
    from .layout import TokenLayout
    from .spec.world import WorldModelSpec

__all__ = [
    "LossGate", "LossMask", "LossObjective", "MaskCheckableObjective",
    "Reducer", "ReducerContext", "SpecCheckable", "TargetBuilder",
    "TimestepWeight", "TypedLossMask",
]


@runtime_checkable
class SpecCheckable(Protocol):
    """Optional construction-time spec check implemented by targets or gates."""

    def check(self, spec: WorldModelSpec, *, loss: str) -> None:
        ...


@runtime_checkable
class MaskCheckableObjective(Protocol):
    """Optional construction-time mask compatibility check on a ``LossObjective``."""

    def check_mask(self, mask: LossMask, *, loss: str, stream: str) -> None:
        ...


@runtime_checkable
class TypedLossMask(Protocol):
    """Optional mask-granularity declaration on a ``LossMask``."""

    @property
    def mask_kind(self) -> Literal["unit", "element"]:
        ...


class LossObjective(Protocol):
    """What is computed between prediction and target, producing ``[B]``.

    Why not a ``"mse"`` / ``"cosine"`` string: in the existing code that shows
    up as three separate ``if`` chains (weighting, logging, backward), so adding
    an objective means editing three places. As an object it has one
    implementation site.

    Why it returns ``[B]`` rather than a scalar: besides ``LossSpec.weight_at``
    there is per-sample weighting (``LossSpec.weight_of``) and gating
    (``LossSpec.gate``), and applying either after the batch mean is not
    equivalent. Models whose timestep weight varies per frame or token pass a
    ``Reducer`` on ``LossSpec.reducer``, which receives the unreduced error via
    ``unreduced`` when implemented.
    """

    def __call__(self, prediction: Tensor, target: Tensor, *,
                 valid: Tensor | None = None) -> Tensor:
        """``[B, ...]`` x ``[B, ...]`` -> ``[B]``.

        ``valid`` is a bool ``[B, T]`` over the objective's token axis (True
        counts); an objective without a masked reduction raises when given one.
        """
        ...


@dataclass(frozen=True)
class ReducerContext:
    """Per-step DP group and encoded batch forwarded uniformly to every ``Reducer``."""

    group: dist.ProcessGroup | None = None
    batch: Mapping[str, Any] | None = None


class Reducer(Protocol):
    """Reduces an uncollapsed error tensor to a 0-D scalar term (Lane C v2 §1.5).

    Used when weighting or masking must happen *before* collapsing intra-sample
    axes (e.g. per-frame ``bsmntw`` in DreamZero / LingBot-VA, whole-batch
    masked token means in GR00T, or DP-collective reductions in InternW0-Delta).
    """

    def __call__(self, error: Tensor, *,
                 weight: Tensor | None = None,
                 valid: Tensor | None = None,
                 active: Tensor | None = None,
                 layout: TokenLayout | None = None,
                 context: ReducerContext | None = None) -> Tensor:
        """Reduce ``error`` ``[B, ...]`` to a 0-D scalar tensor."""
        ...


@runtime_checkable
class LossMask(Protocol):
    """Per-term validity mask for a ``LossSpec`` (L3 supervision).

    Returns a bool validity mask aligned with the loss target/error layout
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


class LossGate(Protocol):
    """Per-sample runtime gate for a loss term (Lane C v2 §1.9, §1.17).

    Returns a bool ``[B]`` tensor (True counts) or ``None`` when every sample in
    the batch is active. Gated-out samples contribute 0 while keeping the head
    output attached to the autograd graph so DDP/FSDP never hangs on an all-off
    micro-batch.
    """

    @property
    def batch_keys(self) -> tuple[str, ...]:
        """Batch keys the shell should forward into ``WorldModel`` when present."""
        ...

    def __call__(self, batch: Mapping[str, Any], *,
                 timesteps: Mapping[str, Tensor]) -> Tensor | None:
        """Return bool ``[B]`` active mask, or ``None`` for all active."""
        ...


class TimestepWeight(Protocol):
    """Timestep-dimension loss weight: per-sample or per-unit weight from ``t``.

    The input is the training timestep ``DiffusionRuntime.model_timesteps``
    (already cast per ``RngPolicy``), not sigma: the Wan family computes its
    weight from the cast t in float32, and multiplying sigma back by
    ``num_train_timesteps`` misses by one bf16 step (Lane C v2 §1.4).
    """

    def check(self, sampler: TimestepSampler, *, loss: str) -> None:
        """Construction-time check against the source stream's sampler."""
        ...

    def __call__(self, t: Tensor, *, sampler: TimestepSampler,
                 num_train_timesteps: int) -> Tensor | None:
        """Training timesteps -> weights, or ``None`` for no weighting."""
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
