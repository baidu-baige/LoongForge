# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from typing import Any

from .builder import build_static_problem
from .config import InputConfig, load_config
from .domain import WorkloadProblem
from .registry import create_solver
from .serialization import problem_snapshot, solution_document, write_yaml
from .verification import verify_result


def build_problem(config: InputConfig | str | Path) -> WorkloadProblem:
    loaded = load_config(config) if isinstance(config, (str, Path)) else config
    return build_static_problem(loaded)


def solve_config(config: InputConfig | str | Path) -> dict[str, Any]:
    loaded = load_config(config) if isinstance(config, (str, Path)) else config
    problem = build_static_problem(loaded)
    solver_section = loaded.section("solver")
    name = str(solver_section.get("algorithm", "auto"))
    solver = create_solver(name, problem, solver_section)
    specific = _solver_options(solver.name, solver_section)
    result = solver.solve(problem, specific)
    verification = verify_result(problem, result)
    document = solution_document(problem, result, verification)
    artifacts = loaded.section("artifacts")
    output = _resolve_path(loaded, artifacts["output_path"])
    write_yaml(output, document)
    snapshot_path = artifacts.get("coefficient_snapshot_path")
    if snapshot_path:
        write_yaml(_resolve_path(loaded, snapshot_path), problem_snapshot(problem))
    return document


def _solver_options(name: str, section: dict[str, Any]) -> dict[str, Any]:
    common = {key: value for key, value in section.items() if not isinstance(value, dict)}
    key = {
        "grid_threshold": "integer",
        "minimax_dp": "fallback",
    }[name]
    return {**common, **section.get(key, {})}


def _resolve_path(config: InputConfig, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (config.path.parent / path).resolve()
