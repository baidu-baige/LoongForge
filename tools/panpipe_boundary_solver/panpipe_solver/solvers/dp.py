# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from typing import Any, NamedTuple

from ..domain import SolveResult, WorkloadProblem
from ..errors import SolverError
from .base import BoundarySolver


class Label(NamedTuple):
    # Per search group, ``max F`` then ``max B`` over the prefix.
    maxima: tuple[float, ...]
    start: int
    parent: int


def _dominates(left: tuple[float, ...], right: tuple[float, ...]) -> bool:
    return all(a <= b for a, b in zip(left, right))


def _pareto(labels: list[Label]) -> list[Label]:
    labels.sort(key=lambda item: item.maxima)
    front: list[Label] = []
    for label in labels:
        # Sorted lexicographically, so a later label never dominates an earlier one
        # unless they are equal; equal labels are dropped as well.
        if not any(_dominates(kept.maxima, label.maxima) for kept in front):
            front.append(label)
    return front


def _value(maxima: tuple[float, ...]) -> float:
    return max(maxima[k] + maxima[k + 1] for k in range(0, len(maxima), 2))


class MinimaxDPSolver(BoundarySolver):
    """Exhaustive DP for ``max_g (max F_g + max B_g)`` on the aligned grid.

    Each state ``(chunks used, end)`` keeps the Pareto front of the vector of
    per-group ``(max F, max B)`` over its prefixes; the answer is the smallest
    ``max_g (F_g + B_g)`` on the final front. Groups dominated by another group
    are never the bottleneck and are left out of the labels.
    """

    name = "minimax_dp"

    def solve(self, problem: WorkloadProblem, options: dict[str, Any]) -> SolveResult:
        problem.validate()
        c = problem.constraints
        a = c.alignment
        total = c.sequence_length // a
        q_min = math.ceil(c.min_chunk_tokens / a)
        q_max = math.floor(c.max_chunk_tokens / a)
        max_states = int(options.get("max_grid_states", 200000))
        groups = problem.search_groups
        transitions = 0
        for used in range(1, c.chunk_count + 1):
            min_end = max(used * q_min, total - (c.chunk_count - used) * q_max)
            max_end = min(used * q_max, total - (c.chunk_count - used) * q_min)
            for end in range(min_end, max_end + 1):
                low = max((used - 1) * q_min, end - q_max)
                high = min((used - 1) * q_max, end - q_min)
                transitions += max(0, high - low + 1)
        if transitions > max_states:
            raise SolverError(
                f"DP transition budget exceeded: {transitions} > {max_states}; use grid_threshold"
            )
        layers: list[dict[int, list[Label]]] = [{0: [Label((-math.inf,) * (2 * len(groups)), -1, -1)]}]
        for used in range(1, c.chunk_count + 1):
            candidates: dict[int, list[Label]] = {}
            min_end = max(used * q_min, total - (c.chunk_count - used) * q_max)
            max_end = min(used * q_max, total - (c.chunk_count - used) * q_min)
            for start, labels in layers[-1].items():
                low = max(min_end, start + q_min)
                high = min(max_end, start + q_max)
                for end in range(low, high + 1):
                    costs = problem.group_pass_costs(start * a, end * a, used - 1)
                    chunk = tuple(value for g in groups for value in costs[g])
                    bucket = candidates.setdefault(end, [])
                    for index, label in enumerate(labels):
                        bucket.append(
                            Label(tuple(map(max, label.maxima, chunk)), start, index)
                        )
            layers.append({end: _pareto(labels) for end, labels in candidates.items()})
        final = layers[-1].get(total)
        if not final:
            raise SolverError("DP found no feasible boundary vector")
        best_index = min(range(len(final)), key=lambda i: _value(final[i].maxima))
        units = [total]
        end, index = total, best_index
        for used in range(c.chunk_count, 0, -1):
            label = layers[used][end][index]
            end, index = label.start, label.parent
            units.append(end)
        units.reverse()
        if units[0] != 0:
            raise SolverError("DP predecessor chain is incomplete")
        boundaries = tuple(value * a for value in units)
        maxima = problem.group_pass_maxima(boundaries)
        bottleneck = max(range(len(maxima)), key=lambda g: (maxima[g][0] + maxima[g][1], g in groups))
        return SolveResult(
            boundaries=boundaries,
            objective=_value(final[best_index].maxima),
            solver=self.name,
            exact_on_domain=True,
            metadata={
                "forward_max": maxima[bottleneck][0],
                "backward_max": maxima[bottleneck][1],
                "bottleneck_group": problem.groups[bottleneck].name,
                "transitions_budget_estimate": transitions,
            },
        )
