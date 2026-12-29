# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from typing import Any

from .domain import SolveResult, WorkloadProblem
from .errors import SolverError


def verify_result(problem: WorkloadProblem, result: SolveResult) -> dict[str, Any]:
    c = problem.constraints
    boundaries = result.boundaries
    structural_errors: list[str] = []
    if isinstance(result.objective, bool) or not isinstance(result.objective, (int, float)):
        structural_errors.append("reported objective must be a real number")
    elif not math.isfinite(result.objective):
        structural_errors.append("reported objective is not finite")
    if len(boundaries) != c.chunk_count + 1:
        structural_errors.append("boundary count mismatch")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in boundaries
    ):
        structural_errors.append("boundaries must contain only finite real numbers")
    if structural_errors:
        raise SolverError("solution verification failed: " + "; ".join(structural_errors))

    errors: list[str] = []
    if not boundaries or abs(boundaries[0]) > 1e-7 or abs(boundaries[-1] - c.sequence_length) > 1e-7:
        errors.append("boundaries do not cover [0, sequence_length]")
    edge_records: list[dict[str, Any]] = []
    groups = problem.groups
    group_maxima = [[-math.inf, -math.inf] for _ in groups]
    for index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        length = end - start
        if length <= 0:
            errors.append(f"chunk {index} is not strictly positive")
        if length < c.min_chunk_tokens - 1e-7 or length > c.max_chunk_tokens + 1e-7:
            errors.append(f"chunk {index} violates length bounds")
        if start % c.alignment != 0 or end % c.alignment != 0:
            errors.append(f"chunk {index} violates alignment")
        recompute = problem.is_recomputed(index)
        forward = {stage.name: stage.forward_pass().cost(start, end) for stage in problem.stages}
        backward = {stage.name: stage.backward_pass(recompute).cost(start, end) for stage in problem.stages}
        if any(not math.isfinite(value) for value in (*forward.values(), *backward.values())):
            errors.append(f"chunk {index} has a non-finite stage cost")
        for slot, group in zip(group_maxima, groups):
            names = [problem.stages[stage].name for stage in group.stages]
            slot[0] = max(slot[0], max(forward[name] for name in names))
            slot[1] = max(slot[1], max(backward[name] for name in names))
        edge_records.append({
            "index": index,
            "start": start,
            "end": end,
            "length": length,
            "recompute": recompute,
            "forward": _pass_record(forward),
            "backward": _pass_record(backward),
            "min_clipped": abs(length - c.min_chunk_tokens) <= 1e-7,
            "max_clipped": abs(length - c.max_chunk_tokens) <= 1e-7,
        })
    # A 1F1B slot pairs a forward and a backward on the same device: per group
    # max F + max B, then the largest group.
    search = set(problem.search_groups)
    bottleneck = max(
        range(len(groups)), key=lambda g: (group_maxima[g][0] + group_maxima[g][1], g in search)
    )
    forward_max, backward_max = group_maxima[bottleneck]
    objective = forward_max + backward_max
    if math.isfinite(objective) and math.isfinite(result.objective):
        if not math.isclose(objective, result.objective, rel_tol=1e-12, abs_tol=0.0):
            errors.append("reported objective does not equal recomputed max_g (max F_g + max B_g)")
    else:
        errors.append("recomputed objective is not finite")
    if errors:
        raise SolverError("solution verification failed: " + "; ".join(errors))
    bottleneck_names = [problem.stages[stage].name for stage in groups[bottleneck].stages]
    for record in edge_records:
        for side, peak in (("forward", forward_max), ("backward", backward_max)):
            costs = record[side]["stage_costs"]
            record[side]["tight"] = _close(max(costs[name] for name in bottleneck_names), peak)
    return {
        "constraints_valid": True,
        "forward_max": forward_max,
        "backward_max": backward_max,
        "bottleneck_group": groups[bottleneck].name,
        "groups": [
            {
                "name": group.name,
                "stages": [problem.stages[stage].name for stage in group.stages],
                "forward_max": f,
                "backward_max": b,
                "slot": f + b,
                "searched": index in search,
            }
            for index, (group, (f, b)) in enumerate(zip(groups, group_maxima))
        ],
        "objective_recomputed": objective,
        "max_objective_residual": objective - result.objective,
        "chunks": edge_records,
    }


def _pass_record(costs: dict[str, float]) -> dict[str, Any]:
    bottleneck = max(costs.values())
    return {
        "bottleneck": bottleneck,
        "active_stages": [name for name, value in costs.items() if _close(value, bottleneck)],
        "stage_costs": costs,
    }


def _close(value: float, reference: float) -> bool:
    return reference - value <= 1e-9 * max(1.0, abs(reference))
