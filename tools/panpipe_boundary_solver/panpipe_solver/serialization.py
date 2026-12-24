# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .domain import SolveResult, WorkloadProblem


def problem_snapshot(problem: WorkloadProblem) -> dict[str, Any]:
    c = problem.constraints
    snapshot = {
        "schema_version": "panpipe-coefficients/v1",
        "sequence_length": c.sequence_length,
        "chunk_count": c.chunk_count,
        "objective_unit": problem.metadata.get("objective_unit", "flops"),
        "constraints": {
            "alignment": c.alignment,
            "min_chunk_tokens": c.min_chunk_tokens,
            "max_chunk_tokens": c.max_chunk_tokens,
        },
        "stages": [
            {
                "name": stage.name,
                "fixed": stage.fixed,
                "linear": stage.linear,
                "pair": stage.pair,
                "routing": stage.routing,
                "length_square": stage.length_square,
                "forward_fixed": stage.forward_fixed,
                "forward_linear": stage.forward_linear,
                "forward_pair": stage.forward_pair,
                "forward_routing": stage.forward_routing,
                "forward_length_square": stage.forward_length_square,
                "metadata": stage.metadata,
            }
            for stage in problem.stages
        ],
        "metadata": problem.metadata,
    }
    if problem.recompute is not None:
        snapshot["recompute"] = {
            "keep_activations_chunks": problem.recompute.keep_activations_chunks,
            "recompute_chunk_count": c.chunk_count - problem.recompute.keep_activations_chunks,
        }
    return snapshot


def solution_document(
    problem: WorkloadProblem, result: SolveResult, verification: dict[str, Any]
) -> dict[str, Any]:
    c = problem.constraints
    pipeline = problem.metadata.get("pipeline")
    chunks = _augment_chunks(verification["chunks"], problem, pipeline)
    document = {
        "schema_version": "panpipe-boundary-output/v2",
        "sequence_length": c.sequence_length,
        "chunk_count": c.chunk_count,
        "alignment": c.alignment,
        "boundaries": list(result.boundaries),
        "chunk_lengths": list(result.chunk_lengths),
        "objective": {
            "type": "forward_backward_minimax",
            "unit": problem.metadata.get("objective_unit", "flops"),
            "value": result.objective,
            "definition": "max over devices g of (max_{p in g, i} F + max_{p in g, i} B)",
            # forward_max/backward_max belong to the bottleneck group.
            "forward_max": verification["forward_max"],
            "backward_max": verification["backward_max"],
            "bottleneck_group": verification.get("bottleneck_group"),
            "groups": verification.get("groups", []),
        },
        "certificate": {
            "solver": result.solver,
            "exact_on_configured_domain": result.exact_on_domain,
            "total_length_valid": verification["constraints_valid"],
            "alignment_valid": verification["constraints_valid"],
            "constraints_valid": verification["constraints_valid"],
            "max_objective_residual": verification["max_objective_residual"],
            **result.metadata,
        },
    }
    if pipeline is not None:
        document["pipeline"] = pipeline
    if problem.recompute is not None:
        document["recompute"] = {
            "keep_activations_chunks": problem.recompute.keep_activations_chunks,
            "recompute_chunk_count": c.chunk_count - problem.recompute.keep_activations_chunks,
        }
    document["chunks"] = chunks
    return document


def _augment_chunks(
    chunks: list[dict[str, Any]], problem: WorkloadProblem, pipeline: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """Add per-device forward/backward aggregation to each chunk when VPP interleaving is active."""
    if not pipeline or int(pipeline.get("virtual_pipeline_parallel", 1)) <= 1:
        return chunks
    pp_rank_of = {
        stage.name: int(stage.metadata.get("pp_rank", 0)) for stage in problem.stages
    }
    augmented: list[dict[str, Any]] = []
    for chunk in chunks:
        record = dict(chunk)
        for pass_name in ("forward", "backward"):
            block = dict(chunk[pass_name])
            device_costs: dict[str, float] = {}
            for name, cost in block["stage_costs"].items():
                key = f"device_{pp_rank_of.get(name, 0)}"
                device_costs[key] = device_costs.get(key, 0.0) + cost
            block["device_costs"] = device_costs
            block["device_bottleneck"] = max(device_costs.values()) if device_costs else 0.0
            record[pass_name] = block
        augmented.append(record)
    return augmented


def write_yaml(path: str | Path, data: dict[str, Any]) -> None:
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=120),
        encoding="utf-8",
    )
