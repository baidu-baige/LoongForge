# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass
from typing import Any, Callable

from ..domain import PassLimits, SolveResult, WorkloadProblem
from ..errors import SolverError
from .base import BoundarySolver


@dataclass(frozen=True)
class GridStep:
    low: int
    high: int


@dataclass(frozen=True)
class ScaledSolve:
    """Smallest feasible scale ``C`` for a family of limits ``limits_of(C)``.

    ``lower`` is infeasible or an averaging lower bound, ``upper`` is feasible.
    ``maxima`` holds the per-group ``(max F, max B)`` of the split found at ``upper``.
    """

    lower: float
    upper: float
    boundaries: tuple[int, ...]
    maxima: tuple[tuple[float, float], ...]

    def value(self, groups: tuple[int, ...]) -> float:
        return max((self.maxima[g][0] + self.maxima[g][1] for g in groups), default=0.0)


@dataclass(frozen=True)
class Branching:
    best: ScaledSolve
    lower: float
    nodes: int


def _scale(value: float, weight: float) -> float:
    """Smallest ``C`` with ``value <= weight * C``."""
    if value <= 0:
        return 0.0
    return value / weight if weight > 0 else math.inf


class GridThresholdSolver(BoundarySolver):
    """Exact minimizer of ``max_g (max F_g + max B_g)`` on the aligned grid.

    ``F_g``/``B_g`` are the forward/backward costs on device group ``g``. At an
    optimum with value ``C`` every group has ratio ``r_g = F_g / (F_g + B_g)``,
    and the split satisfies the limits ``(r_g C, (1 - r_g) C)``. For fixed
    ratios ``H(a, b)``, the smallest ``C`` for which limits ``(a_g C, b_g C)``
    are feasible, is found by bisection over the reach test, because
    feasibility is monotone in ``C``. Branch and bound over a box
    ``l <= r <= u`` uses three lower bounds on ``C``:

    - the corner ``H(u, 1 - l)``, since every group's limits are looser there;
    - for the bottleneck group ``g`` (``F_g + B_g = C``),
      ``F_g >= l_g H(A_g)`` and ``B_g >= (1 - u_g) H(B_g')``, where ``A_g`` puts
      ``g`` at ``(l_g, 1 - l_g)`` and ``B_g'`` at ``(u_g, 1 - u_g)`` with the other
      groups at the corner; ``g`` is unknown, so the minimum over ``g`` is used;
    - ``max_g`` of the single-group optima, solved first with the other groups
      unconstrained.

    With one group the second bound is ``g(t2) + t1 g(t1)`` of the scalar
    ratio ``t = B/F``. Groups dominated coefficient-wise by another group are
    never the bottleneck and are left unconstrained.
    """

    name = "grid_threshold"

    def solve(self, problem: WorkloadProblem, options: dict[str, Any]) -> SolveResult:
        problem.validate()
        c = problem.constraints
        alignment = c.alignment
        total = c.sequence_length // alignment
        q_min = math.ceil(c.min_chunk_tokens / alignment)
        q_max = math.floor(c.max_chunk_tokens / alignment)
        seed = [alignment * value for value in self._seed_units(total, c.chunk_count, q_min, q_max)]
        seed_maxima = problem.group_pass_maxima(seed)
        averages = problem.pass_lower_bounds()
        max_iterations = int(options.get("max_iterations", 200))
        max_nodes = int(options.get("max_ratio_nodes", 400))
        rel_tol = float(options.get("relative_load_tolerance", 1e-13))
        abs_tol = float(options.get("absolute_load_tolerance", 1e-6))
        group_count = len(problem.groups)
        search = tuple(
            g for g in problem.search_groups
            if not (problem.forward_is_zero(g) and problem.backward_is_zero(g))
        )
        candidates: list[ScaledSolve] = [
            ScaledSolve(0.0, 0.0, tuple(seed), seed_maxima)
        ]
        cache: dict[tuple[tuple[float, ...], tuple[float, ...]], ScaledSolve | None] = {}

        def tolerance(value: float) -> float:
            return max(abs_tol, rel_tol * abs(value))

        def scaled(forward: dict[int, float], backward: dict[int, float]) -> ScaledSolve | None:
            """``H`` for weights ``forward[g]``, ``backward[g]``; ``None`` if no ``C`` is feasible."""
            key = (
                tuple(forward.get(g, math.inf) for g in range(group_count)),
                tuple(backward.get(g, math.inf) for g in range(group_count)),
            )
            if key not in cache:
                low = high = 0.0
                for weights, side in ((forward, 0), (backward, 1)):
                    for g, weight in weights.items():
                        low = max(low, _scale(averages[g][side], weight))
                        high = max(high, _scale(seed_maxima[g][side], weight))
                if not math.isfinite(high):
                    cache[key] = None
                else:
                    result = self._minimize(
                        problem,
                        lambda value: problem.limits(
                            {g: w * value for g, w in forward.items()},
                            {g: w * value for g, w in backward.items()},
                        ),
                        min(low, high),
                        high,
                        max_iterations,
                    )
                    candidates.append(result)
                    cache[key] = result
            return cache[key]

        # Smallest max F and smallest max B of each group alone.
        forward_only: dict[int, ScaledSolve] = {}
        backward_only: dict[int, ScaledSolve] = {}
        for g in search:
            if not problem.forward_is_zero(g):
                forward_only[g] = scaled({g: 1.0}, {})
            if not problem.backward_is_zero(g):
                backward_only[g] = scaled({}, {g: 1.0})

        def branch(groups: tuple[int, ...], floor: float) -> Branching:
            def best() -> ScaledSolve:
                return min(candidates, key=lambda item: item.value(groups))

            upper = best().value(groups)
            if upper <= 0:
                return Branching(best(), 0.0, 0)
            low_ratio, high_ratio = [], []
            for g in groups:
                if g not in forward_only:
                    low, high = 0.0, 0.0
                elif g not in backward_only:
                    low, high = 1.0, 1.0
                else:
                    low = min(1.0, forward_only[g].lower / upper)
                    high = max(0.0, 1.0 - backward_only[g].lower / upper)
                    low = min(low, high)
                low_ratio.append(low)
                high_ratio.append(high)

            def solve_at(forward: list[float], backward: list[float]) -> ScaledSolve | None:
                return scaled(dict(zip(groups, forward)), dict(zip(groups, backward)))

            def lower_of(result: ScaledSolve | None) -> float:
                return math.inf if result is None else result.lower

            def bound(
                low: tuple[float, ...], high: tuple[float, ...]
            ) -> tuple[float, ScaledSolve | None]:
                loose_backward = [1.0 - value for value in low]
                corner = solve_at(list(high), loose_backward)
                cases = math.inf
                for i in range(len(groups)):
                    forward_part = backward_part = 0.0
                    if low[i] > 0:
                        forward = list(high)
                        forward[i] = low[i]
                        forward_part = low[i] * lower_of(solve_at(forward, loose_backward))
                    if high[i] < 1:
                        backward = list(loose_backward)
                        backward[i] = 1.0 - high[i]
                        backward_part = (1.0 - high[i]) * lower_of(solve_at(list(high), backward))
                    cases = min(cases, forward_part + backward_part)
                return max(floor, lower_of(corner), cases), corner

            def cut(
                low: tuple[float, ...], high: tuple[float, ...], corner: ScaledSolve | None
            ) -> tuple[int, float]:
                """Axis and split point that exclude the corner's split from both children.

                At the corner the split has ``F_k <= u_k C`` and ``B_k <= (1 - l_k) C``
                with ``C`` the corner value; when ``F_k + B_k > C`` any point strictly
                between ``1 - B_k / C`` and ``F_k / C`` leaves it infeasible at ``C`` on
                both sides. The group exceeding ``C`` the most is split; otherwise the
                widest axis at its midpoint.
                """
                if corner is not None and corner.upper > 0:
                    value = corner.upper
                    excess = [
                        corner.maxima[g][0] + corner.maxima[g][1] - value for g in groups
                    ]
                    axis = max(range(len(groups)), key=lambda i: excess[i])
                    if excess[axis] > 0:
                        forward, backward = corner.maxima[groups[axis]]
                        left = max(low[axis], 1.0 - backward / value)
                        right = min(high[axis], forward / value)
                        middle = (left + right) / 2.0
                        if low[axis] < middle < high[axis]:
                            return axis, middle
                axis = max(range(len(groups)), key=lambda i: high[i] - low[i])
                return axis, (low[axis] + high[axis]) / 2.0

            order = itertools.count()
            root = (tuple(low_ratio), tuple(high_ratio))
            root_bound, root_corner = bound(*root)
            heap = [(root_bound, next(order), *root, root_corner)]
            nodes = 0
            # Smallest bound among boxes that were pruned or cannot be split further.
            closed = math.inf
            while heap:
                upper = best().value(groups)
                node_bound, _, low, high, corner = heap[0]
                if node_bound >= upper - tolerance(upper) or nodes >= max_nodes:
                    break
                heapq.heappop(heap)
                axis, middle = cut(low, high, corner)
                if not low[axis] < middle < high[axis]:
                    closed = min(closed, node_bound)
                    continue
                nodes += 1
                for child_low, child_high in (
                    (low, high[:axis] + (middle,) + high[axis + 1:]),
                    (low[:axis] + (middle,) + low[axis + 1:], high),
                ):
                    child, child_corner = bound(child_low, child_high)
                    child = max(node_bound, child)
                    if child < upper - tolerance(upper):
                        heapq.heappush(
                            heap, (child, next(order), child_low, child_high, child_corner)
                        )
                    else:
                        closed = min(closed, child)
            lower = min(heap[0][0] if heap else math.inf, closed)
            winner = best()
            return Branching(winner, min(lower, winner.value(groups)), nodes)

        nodes = 0
        floor = 0.0
        group_bounds: dict[int, float] = {}
        for g in search:
            single = branch((g,), 0.0)
            nodes += single.nodes
            group_bounds[g] = single.lower
            floor = max(floor, single.lower)
        lower_bound = floor
        best = min(candidates, key=lambda item: item.value(search))
        if len(search) > 1 and best.value(search) - floor > tolerance(best.value(search)):
            joint = branch(search, floor)
            nodes += joint.nodes
            lower_bound = max(floor, joint.lower)
            best = joint.best

        maxima = best.maxima
        objective = problem.objective(best.boundaries)
        # Ties go to a searched group; a dominated group only ever ties.
        bottleneck = max(range(group_count), key=lambda g: (maxima[g][0] + maxima[g][1], g in search))
        lower_bound = min(lower_bound, objective)
        gap = objective - lower_bound
        return SolveResult(
            boundaries=best.boundaries,
            objective=objective,
            solver=self.name,
            exact_on_domain=gap <= tolerance(objective),
            metadata={
                "forward_max": maxima[bottleneck][0],
                "backward_max": maxima[bottleneck][1],
                "bottleneck_group": problem.groups[bottleneck].name,
                "lower_bound": lower_bound,
                "gap": gap,
                "tolerance": tolerance(objective),
                "ratio_nodes": nodes,
                "search_groups": [problem.groups[g].name for g in search],
                "group_lower_bounds": {
                    problem.groups[g].name: value for g, value in group_bounds.items()
                },
                "min_forward_max": {
                    problem.groups[g].name: item.upper for g, item in forward_only.items()
                },
                "min_backward_max": {
                    problem.groups[g].name: item.upper for g, item in backward_only.items()
                },
            },
        )

    def _minimize(
        self,
        problem: WorkloadProblem,
        limits_of: Callable[[float], PassLimits],
        low: float,
        high: float,
        max_iterations: int,
    ) -> ScaledSolve:
        low = max(low, 0.0)
        high = max(high, low)
        feasible, steps = self.reach(problem, limits_of(low))
        if feasible:
            high = low
        else:
            grow = 0
            while True:
                feasible, steps = self.reach(problem, limits_of(high))
                if feasible:
                    break
                grow += 1
                if grow > 64 or not math.isfinite(high):
                    raise SolverError("failed to recover a feasible grid split")
                high = math.nextafter(high, math.inf) if grow == 1 else high * 2.0 + math.ulp(1.0)
            for _ in range(max_iterations):
                middle = (low + high) / 2.0
                if middle == low or middle == high:
                    break
                candidate, candidate_steps = self.reach(problem, limits_of(middle))
                if candidate:
                    high = middle
                    steps = candidate_steps
                else:
                    low = middle
        units = self.backtrack(problem, limits_of(high), steps)
        a = problem.constraints.alignment
        boundaries = tuple(value * a for value in units)
        return ScaledSolve(low, high, boundaries, problem.group_pass_maxima(boundaries))

    def reach(self, problem: WorkloadProblem, limits: PassLimits) -> tuple[bool, list[GridStep]]:
        c = problem.constraints
        a = c.alignment
        total = c.sequence_length // a
        q_min = math.ceil(c.min_chunk_tokens / a)
        q_max = math.floor(c.max_chunk_tokens / a)
        steps = [GridStep(0, 0)]
        for used in range(c.chunk_count):
            current = steps[-1]
            if not problem.within_limits(current.low * a, (current.low + q_min) * a, limits, used):
                return False, steps
            if problem.within_limits(current.high * a, (current.high + q_min) * a, limits, used):
                predecessor_high = current.high
            else:
                left, right = current.low, current.high
                while left < right:
                    middle = (left + right + 1) // 2
                    if problem.within_limits(middle * a, (middle + q_min) * a, limits, used):
                        left = middle
                    else:
                        right = middle - 1
                predecessor_high = left
            cap_units = min(total, predecessor_high + q_max)
            max_end = problem.pass_max_end(predecessor_high * a, limits, cap_units * a, used)
            if max_end is None:
                return False, steps
            edge_high = min(cap_units, max(predecessor_high, math.floor(max_end / a)))
            while edge_high < cap_units and problem.within_limits(
                predecessor_high * a, (edge_high + 1) * a, limits, used
            ):
                edge_high += 1
            while edge_high >= predecessor_high + q_min and not problem.within_limits(
                predecessor_high * a, edge_high * a, limits, used
            ):
                edge_high -= 1
            next_low = current.low + q_min
            next_high = min(predecessor_high + q_max, edge_high)
            remaining = c.chunk_count - used - 1
            next_low = max(next_low, total - remaining * q_max)
            next_high = min(next_high, total - remaining * q_min)
            if next_low > next_high:
                return False, steps
            steps.append(GridStep(next_low, next_high))
        return steps[-1].low <= total <= steps[-1].high, steps

    def backtrack(self, problem: WorkloadProblem, limits: PassLimits, steps: list[GridStep]) -> list[int]:
        c = problem.constraints
        a = c.alignment
        q_min = math.ceil(c.min_chunk_tokens / a)
        q_max = math.floor(c.max_chunk_tokens / a)
        result = [c.sequence_length // a]
        end = result[0]
        for used in range(c.chunk_count, 0, -1):
            interval = steps[used - 1]
            low = max(interval.low, end - q_max)
            high = min(interval.high, end - q_min)
            if low > high:
                raise SolverError("grid backtracking found no legal predecessor")
            start = high
            if not problem.within_limits(start * a, end * a, limits, used - 1):
                raise SolverError("grid backtracking violated the pass limits")
            result.append(start)
            end = start
        result.reverse()
        return result

    @staticmethod
    def _seed_units(total: int, count: int, q_min: int, q_max: int) -> list[int]:
        lengths = [q_min] * count
        remaining = total - count * q_min
        capacity = q_max - q_min
        for index in range(count):
            add = min(capacity, remaining // (count - index))
            lengths[index] += add
            remaining -= add
        if remaining:
            for index in range(count):
                add = min(capacity - (lengths[index] - q_min), remaining)
                lengths[index] += add
                remaining -= add
                if remaining == 0:
                    break
        boundaries = [0]
        for length in lengths:
            boundaries.append(boundaries[-1] + length)
        return boundaries
