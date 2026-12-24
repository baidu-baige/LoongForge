# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, NamedTuple

from .errors import ConfigError, InfeasibleError


@dataclass(frozen=True)
class PassCost:
    """Interval cost of one pass (forward or backward) on one stage.

    ``cost(x, y) = fixed + (linear + pair/2)(y-x) + pair (y-x)(x+y)/2
    + length_square (y-x)^2 + routing sqrt(y-x)``.
    With nonnegative coefficients it increases in ``y`` and decreases in ``x``.
    """

    fixed: float
    linear: float
    pair: float
    routing: float = 0.0
    length_square: float = 0.0

    @property
    def potential_linear(self) -> float:
        return self.linear + self.pair / 2.0

    def potential(self, position: float) -> float:
        return self.potential_linear * position + self.pair * position * position / 2.0

    @property
    def is_zero(self) -> bool:
        return (
            self.fixed == 0 and self.linear == 0 and self.pair == 0
            and self.routing == 0 and self.length_square == 0
        )

    def dominated_by(self, other: PassCost) -> bool:
        """Every coefficient is at most ``other``'s, so ``cost <= other.cost`` on every interval.

        Rounding is monotone, so the inequality also holds for the floating-point costs.
        """
        return (
            self.fixed <= other.fixed and self.linear <= other.linear and self.pair <= other.pair
            and self.routing <= other.routing and self.length_square <= other.length_square
        )

    def cost(self, start: float, end: float) -> float:
        length = end - start
        if not math.isfinite(start) or not math.isfinite(end) or length <= 0:
            return math.inf
        value = (
            self.fixed
            + (self.linear + self.pair / 2.0) * length
            + self.pair * length * (start + end) / 2.0
            + self.length_square * length * length
            + self.routing * math.sqrt(length)
        )
        return value if math.isfinite(value) else math.inf

    def max_end(self, start: float, threshold: float, cap: float) -> float | None:
        if threshold < self.fixed:
            return None
        if self.cost(start, cap) <= threshold:
            return cap
        if self.linear == 0 and self.pair == 0 and self.routing == 0 and self.length_square == 0:
            return cap
        if self.routing == 0:
            # cost(start, start + s) - fixed = a s^2 + b s, solved for s without cancellation.
            a = self.pair / 2.0 + self.length_square
            b = self.potential_linear + self.pair * start
            budget = threshold - self.fixed
            if a == 0:
                length = budget / b
            else:
                length = 2.0 * budget / (b + math.sqrt(b * b + 4.0 * a * budget))
            return min(cap, start + length)
        low = start
        high = cap
        for _ in range(80):
            middle = (low + high) / 2.0
            if self.cost(start, middle) <= threshold:
                low = middle
            else:
                high = middle
        return low


@dataclass(frozen=True)
class StageCost:
    """Per-stage chunk cost.

    ``fixed``/``linear``/``pair``/``routing`` are forward+backward totals; the
    ``forward_*`` terms are the forward part of each total. The backward pass is
    the difference; a recomputed chunk runs the forward pass again inside its
    backward pass.
    """

    name: str
    fixed: float
    linear: float
    pair: float
    routing: float = 0.0
    forward_linear: float = 0.0
    forward_pair: float = 0.0
    forward_routing: float = 0.0
    forward_fixed: float = 0.0
    length_square: float = 0.0
    forward_length_square: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "fixed", "linear", "pair", "routing", "length_square",
            "forward_fixed", "forward_linear", "forward_pair", "forward_routing",
            "forward_length_square",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ConfigError(f"stage {self.name}: {name} must be finite and nonnegative")
        for name in ("fixed", "linear", "pair", "routing", "length_square"):
            if getattr(self, f"forward_{name}") > getattr(self, name):
                raise ConfigError(
                    f"stage {self.name}: forward_{name} exceeds the forward+backward total {name}"
                )

    @cached_property
    def _passes(self) -> tuple[PassCost, PassCost, PassCost, PassCost]:
        total = PassCost(self.fixed, self.linear, self.pair, self.routing, self.length_square)
        forward = PassCost(
            self.forward_fixed, self.forward_linear, self.forward_pair,
            self.forward_routing, self.forward_length_square,
        )
        backward = PassCost(
            self.fixed - self.forward_fixed,
            self.linear - self.forward_linear,
            self.pair - self.forward_pair,
            self.routing - self.forward_routing,
            self.length_square - self.forward_length_square,
        )
        recomputed_total = PassCost(
            self.fixed + self.forward_fixed,
            self.linear + self.forward_linear,
            self.pair + self.forward_pair,
            self.routing + self.forward_routing,
            self.length_square + self.forward_length_square,
        )
        return forward, backward, total, recomputed_total

    def forward_pass(self) -> PassCost:
        return self._passes[0]

    def backward_pass(self, recompute: bool = False) -> PassCost:
        return self._passes[2] if recompute else self._passes[1]

    def total_pass(self, recompute: bool = False) -> PassCost:
        return self._passes[3] if recompute else self._passes[2]

    def cost(self, start: float, end: float, recompute: bool = False) -> float:
        return self.total_pass(recompute).cost(start, end)

    def pass_costs(self, start: float, end: float, recompute: bool = False) -> tuple[float, float]:
        return self.forward_pass().cost(start, end), self.backward_pass(recompute).cost(start, end)


class PassLimits(NamedTuple):
    """Per-group upper limits on every chunk's forward and backward cost.

    ``forward[g]`` and ``backward[g]`` bound the cost of every stage in group
    ``g``; ``math.inf`` leaves a group unconstrained.
    """

    forward: tuple[float, ...]
    backward: tuple[float, ...]


@dataclass(frozen=True)
class PassGroup:
    """Stages that share one device and therefore one 1F1B time slot.

    A slot on the device runs one forward and one backward of its stages, so
    the group's slot bound is ``max F + max B`` over its stages and chunks.
    """

    name: str
    stages: tuple[int, ...]


@dataclass(frozen=True)
class ChunkConstraints:
    sequence_length: int
    chunk_count: int
    alignment: int
    min_chunk_tokens: int
    max_chunk_tokens: int

    def validate(self) -> None:
        for name in ("sequence_length", "chunk_count", "alignment", "min_chunk_tokens", "max_chunk_tokens"):
            value = getattr(self, name)
            if value <= 0:
                raise ConfigError(f"chunking.{name} must be positive")
        if self.min_chunk_tokens > self.max_chunk_tokens:
            raise InfeasibleError("minimum chunk length exceeds maximum chunk length")
        total = self.sequence_length
        if not self.chunk_count * self.min_chunk_tokens <= total <= self.chunk_count * self.max_chunk_tokens:
            raise InfeasibleError("chunk count and length bounds cannot cover the sequence")
        if total % self.alignment != 0:
            raise InfeasibleError("sequence length must be divisible by boundary alignment")
        q_min = math.ceil(self.min_chunk_tokens / self.alignment)
        q_max = math.floor(self.max_chunk_tokens / self.alignment)
        if self.chunk_count * q_min > total // self.alignment:
            raise InfeasibleError("aligned minimum lengths cannot cover the sequence")
        if self.chunk_count * q_max < total // self.alignment:
            raise InfeasibleError("aligned maximum lengths cannot cover the sequence")


@dataclass(frozen=True)
class RecomputePolicy:
    """PanPipe activation-recomputation policy.

    ``keep_activations_chunks`` chunks at the tail of the sequence keep their
    activations; the earlier ``chunk_count - keep_activations_chunks`` chunks are
    checkpointed and re-run their forward pass during backward.
    """

    keep_activations_chunks: int

    def recompute(self, index: int, chunk_count: int) -> bool:
        return index < chunk_count - self.keep_activations_chunks


@dataclass(frozen=True)
class WorkloadProblem:
    """Boundary problem with objective ``max_g (max_{p in g, i} F_{p,i} + max_{p in g, i} B_{p,i})``.

    ``F_{p,i}`` and ``B_{p,i}`` are the forward and backward costs of chunk ``i``
    on stage ``p``. A 1F1B slot pairs one forward with one backward on the same
    device, so the two maxima are taken inside a device group ``g`` before the
    maximum over groups; a forward peak on one device never shares a slot with
    a backward peak on another.
    """

    constraints: ChunkConstraints
    stages: tuple[StageCost, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    recompute: RecomputePolicy | None = None

    def validate(self) -> None:
        self.constraints.validate()
        if not self.stages:
            raise ConfigError("at least one pipeline stage is required")
        names = [stage.name for stage in self.stages]
        if len(names) != len(set(names)):
            raise ConfigError("pipeline stage names must be unique")
        length = self.constraints.sequence_length
        for stage in self.stages:
            if not math.isfinite(stage.cost(0, length)):
                raise ConfigError(f"stage {stage.name}: cost over the configured sequence is not finite")
            if self.recompute is not None and not math.isfinite(stage.cost(0, length, True)):
                raise ConfigError(
                    f"stage {stage.name}: recompute cost over the configured sequence is not finite"
                )

    @cached_property
    def groups(self) -> tuple[PassGroup, ...]:
        """Device groups: stages sharing ``metadata['pp_rank']``, else one group per stage."""
        ranks = [stage.metadata.get("pp_rank") for stage in self.stages]
        if any(rank is None for rank in ranks):
            return tuple(PassGroup(stage.name, (index,)) for index, stage in enumerate(self.stages))
        members: dict[Any, list[int]] = {}
        for index, rank in enumerate(ranks):
            members.setdefault(rank, []).append(index)
        return tuple(
            PassGroup(
                self.stages[indices[0]].name if len(indices) == 1 else f"device_{rank}",
                tuple(indices),
            )
            for rank, indices in members.items()
        )

    @cached_property
    def _stage_group(self) -> tuple[int, ...]:
        owner = [0] * len(self.stages)
        for group_index, group in enumerate(self.groups):
            for stage_index in group.stages:
                owner[stage_index] = group_index
        return tuple(owner)

    def _group_passes(self, group: PassGroup) -> tuple[list[PassCost], list[PassCost]]:
        forward = [self.stages[index].forward_pass() for index in group.stages]
        backward = [self.stages[index].backward_pass() for index in group.stages]
        if self.recompute is not None:
            backward += [self.stages[index].backward_pass(True) for index in group.stages]
        return forward, backward

    def _dominates(self, upper: PassGroup, lower: PassGroup) -> bool:
        upper_forward, upper_backward = self._group_passes(upper)
        lower_forward, lower_backward = self._group_passes(lower)
        return all(
            any(cost.dominated_by(bound) for bound in upper_forward) for cost in lower_forward
        ) and all(
            any(cost.dominated_by(bound) for bound in upper_backward) for cost in lower_backward
        )

    @cached_property
    def search_groups(self) -> tuple[int, ...]:
        """Groups that can be the bottleneck.

        A group whose every forward and backward pass is coefficient-wise
        dominated by another group's never has a larger slot bound; it is
        dropped from the search (the first of two equal groups is kept).
        """
        groups = self.groups
        kept = []
        for index, group in enumerate(groups):
            dominated = any(
                other != index
                and self._dominates(groups[other], group)
                and (other < index or not self._dominates(group, groups[other]))
                for other in range(len(groups))
            )
            if not dominated:
                kept.append(index)
        return tuple(kept)

    def limits(self, forward: dict[int, float], backward: dict[int, float]) -> PassLimits:
        """Limits on the listed groups; every other group is unconstrained."""
        count = len(self.groups)
        return PassLimits(
            tuple(forward.get(index, math.inf) for index in range(count)),
            tuple(backward.get(index, math.inf) for index in range(count)),
        )

    def _recompute(self, index: int | None) -> bool:
        if self.recompute is None:
            return False
        if index is None:
            raise ConfigError("recompute policy is active but the chunk index was not supplied")
        return self.recompute.recompute(index, self.constraints.chunk_count)

    def is_recomputed(self, index: int) -> bool:
        return self._recompute(index)

    def pass_costs(self, start: float, end: float, index: int | None = None) -> tuple[float, float]:
        """Largest forward and largest backward cost of the chunk over all stages."""
        recompute = self._recompute(index)
        forward = backward = -math.inf
        for stage in self.stages:
            f, b = stage.pass_costs(start, end, recompute)
            forward = max(forward, f)
            backward = max(backward, b)
        return forward, backward

    def group_pass_costs(
        self, start: float, end: float, index: int | None = None
    ) -> tuple[tuple[float, float], ...]:
        """Per group, the largest forward and largest backward cost of the chunk."""
        recompute = self._recompute(index)
        result = []
        for group in self.groups:
            forward = backward = -math.inf
            for stage_index in group.stages:
                f, b = self.stages[stage_index].pass_costs(start, end, recompute)
                forward = max(forward, f)
                backward = max(backward, b)
            result.append((forward, backward))
        return tuple(result)

    def within_limits(
        self, start: float, end: float, limits: PassLimits, index: int | None = None
    ) -> bool:
        recompute = self._recompute(index)
        for stage, group in zip(self.stages, self._stage_group):
            if stage.forward_pass().cost(start, end) > limits.forward[group]:
                return False
            if stage.backward_pass(recompute).cost(start, end) > limits.backward[group]:
                return False
        return True

    def pass_max_end(
        self, start: float, limits: PassLimits, cap: float, index: int | None = None
    ) -> float | None:
        recompute = self._recompute(index)
        upper = cap
        for stage, group in zip(self.stages, self._stage_group):
            for cost, limit in (
                (stage.forward_pass(), limits.forward[group]),
                (stage.backward_pass(recompute), limits.backward[group]),
            ):
                if limit == math.inf:
                    continue
                stage_upper = cost.max_end(start, limit, cap)
                if stage_upper is None:
                    return None
                upper = min(upper, stage_upper)
        return upper

    def group_pass_maxima(
        self, boundaries: tuple[float, ...] | list[float]
    ) -> tuple[tuple[float, float], ...]:
        """Per group ``(max_{p in g, i} F_{p,i}, max_{p in g, i} B_{p,i})`` of a boundary vector."""
        maxima = [[-math.inf, -math.inf] for _ in self.groups]
        for index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
            for slot, (f, b) in zip(maxima, self.group_pass_costs(start, end, index)):
                slot[0] = max(slot[0], f)
                slot[1] = max(slot[1], b)
        return tuple((f, b) for f, b in maxima)

    def objective(self, boundaries: tuple[float, ...] | list[float]) -> float:
        return max(f + b for f, b in self.group_pass_maxima(boundaries))

    def pass_lower_bounds(self) -> tuple[tuple[float, float], ...]:
        """Per group, averaging lower bounds on ``max F`` and ``max B`` for any boundary vector."""
        c = self.constraints
        mean_length = c.sequence_length / c.chunk_count

        def bound(cost: PassCost) -> float:
            # Mean chunk cost; sum of s_i^2 is at least L^2 / N.
            return (
                cost.fixed
                + cost.potential(c.sequence_length) / c.chunk_count
                + cost.length_square * mean_length * mean_length
            )

        return tuple(
            (
                max(bound(self.stages[index].forward_pass()) for index in group.stages),
                max(bound(self.stages[index].backward_pass()) for index in group.stages),
            )
            for group in self.groups
        )

    def forward_is_zero(self, group: int) -> bool:
        return all(self.stages[index].forward_pass().is_zero for index in self.groups[group].stages)

    def backward_is_zero(self, group: int) -> bool:
        stages = [self.stages[index] for index in self.groups[group].stages]
        if self.recompute is not None and self.recompute.keep_activations_chunks < self.constraints.chunk_count:
            return all(stage.backward_pass(True).is_zero for stage in stages)
        return all(stage.backward_pass().is_zero for stage in stages)


@dataclass(frozen=True)
class SolveResult:
    boundaries: tuple[int | float, ...]
    objective: float
    solver: str
    exact_on_domain: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def chunk_lengths(self) -> tuple[int | float, ...]:
        return tuple(right - left for left, right in zip(self.boundaries, self.boundaries[1:]))
