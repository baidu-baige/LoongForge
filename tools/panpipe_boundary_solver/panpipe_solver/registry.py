# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, Callable

from .domain import WorkloadProblem
from .errors import ConfigError
from .solvers import BoundarySolver, GridThresholdSolver, MinimaxDPSolver

SolverFactory = Callable[[], BoundarySolver]

_REGISTRY: dict[str, SolverFactory] = {}


def register_solver(name: str, factory: SolverFactory) -> None:
    if not name:
        raise ValueError("solver name cannot be empty")
    _REGISTRY[name] = factory


def create_solver(name: str, problem: WorkloadProblem, options: dict[str, Any]) -> BoundarySolver:
    if name == "auto":
        name = "grid_threshold"
    try:
        return _REGISTRY[name]()
    except KeyError as error:
        choices = ", ".join(sorted(_REGISTRY))
        raise ConfigError(f"unknown solver {name!r}; available: {choices}, auto") from error


register_solver("grid_threshold", GridThresholdSolver)
register_solver("minimax_dp", MinimaxDPSolver)
