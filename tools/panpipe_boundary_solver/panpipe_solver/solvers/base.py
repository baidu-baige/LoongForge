# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..domain import SolveResult, WorkloadProblem


class BoundarySolver(ABC):
    """Framework-independent boundary solver interface."""

    name: str

    @abstractmethod
    def solve(self, problem: WorkloadProblem, options: dict[str, Any]) -> SolveResult:
        """Solve a normalized workload problem."""
