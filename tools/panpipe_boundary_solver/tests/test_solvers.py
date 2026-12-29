# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import math
import unittest

from panpipe_solver.domain import ChunkConstraints, PassLimits, SolveResult, StageCost, WorkloadProblem
from panpipe_solver.errors import ConfigError, SolverError
from panpipe_solver.registry import create_solver
from panpipe_solver.solvers.dp import MinimaxDPSolver
from panpipe_solver.solvers.grid import GridThresholdSolver
from panpipe_solver.verification import verify_result


class SolverTest(unittest.TestCase):
    def test_stage_cost_avoids_potential_cancellation(self) -> None:
        stage = StageCost("p0", 0.0, 0.0, 1.0)
        self.assertEqual(stage.cost(10_000_000_000, 10_000_000_001), 10_000_000_001.0)

    def test_routing_inverse_avoids_quartic_overflow(self) -> None:
        stage = StageCost("p0", 0.0, 0.0, 1e-320, 1.0)
        result = stage.backward_pass().max_end(0.0, 1e70, 1e160)
        self.assertIsNotNone(result)
        self.assertTrue(math.isfinite(result))

    def test_grid_recovers_closed_form_on_proportional_homogeneous_case(self) -> None:
        # Every term has forward share 1/3, so max F + max B = max T and the
        # continuous optimum equalizes Phi(x) = (A + B/2) x + B x^2 / 2.
        stage = StageCost(
            "p0", 3.0, 100.0, 2.0,
            forward_fixed=1.0, forward_linear=100.0 / 3.0, forward_pair=2.0 / 3.0,
        )
        length, count = 1024, 8
        problem = WorkloadProblem(ChunkConstraints(length, count, 1, 1, length), (stage,))
        grid = GridThresholdSolver().solve(problem, {})
        verify_result(problem, grid)
        self.assertTrue(grid.exact_on_domain)
        phi = stage.total_pass()
        continuous = stage.fixed + phi.potential(length) / count
        one_token = phi.potential_linear + stage.pair * length
        self.assertGreaterEqual(grid.objective, continuous * (1 - 1e-12))
        self.assertLessEqual(grid.objective, continuous + one_token)
        crossover = phi.potential_linear / stage.pair
        for index, boundary in enumerate(grid.boundaries):
            closed = math.sqrt(crossover**2 + index / count * length * (length + 2 * crossover)) - crossover
            self.assertLessEqual(abs(boundary - closed), 1.0)

    def test_grid_matches_dp_and_bruteforce(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(24, 4, 2, 4, 10),
            (
                StageCost("p0", 0, 13, 3, 2),
                StageCost("p1", 1, 17, 1, 0),
            ),
        )
        grid = GridThresholdSolver().solve(problem, {"absolute_load_tolerance": 1e-10})
        dp = MinimaxDPSolver().solve(problem, {"max_grid_states": 100000})
        candidates = []
        for inner in itertools.combinations(range(2, 24, 2), 3):
            boundaries = (0, *inner, 24)
            lengths = [y - x for x, y in zip(boundaries, boundaries[1:])]
            if all(4 <= length <= 10 for length in lengths):
                candidates.append(problem.objective(boundaries))
        brute = min(candidates)
        self.assertTrue(math.isclose(grid.objective, brute, rel_tol=0, abs_tol=1e-9))
        self.assertTrue(math.isclose(dp.objective, brute, rel_tol=0, abs_tol=1e-9))

    def test_auto_uses_integer_grid_when_alignment_is_one(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(5, 2, 1, 1, 4),
            (StageCost("p0", 0.0, 0.0, 1.0),),
        )
        solver = create_solver("auto", problem, {})
        self.assertIsInstance(solver, GridThresholdSolver)
        result = solver.solve(problem, {})
        verify_result(problem, result)
        self.assertEqual(result.boundaries, (0, 3, 5))
        self.assertEqual(result.objective, 9.0)

    def test_unknown_solver_is_rejected(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(4, 2, 1, 1, 3),
            (StageCost("p0", 0.0, 1.0, 0.0),),
        )
        with self.assertRaisesRegex(ConfigError, "grid_threshold"):
            create_solver("closed_form", problem, {})

    def test_grid_zero_tolerance_terminates_at_float_adjacency(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(8, 2, 1, 1, 7),
            (StageCost("p0", 0.0, 1.0, 1.0),),
        )
        grid = GridThresholdSolver().solve(
            problem,
            {"absolute_load_tolerance": 0.0, "relative_load_tolerance": 0.0, "max_iterations": 200},
        )
        dp = MinimaxDPSolver().solve(problem, {"max_grid_states": 1000})
        self.assertEqual(grid.objective, dp.objective)

    def test_grid_reaches_exact_endpoint_at_large_offset(self) -> None:
        stage = StageCost(
            "p0",
            8.022650611681835,
            8.843055044127389e-12,
            2.6003059159945993e-14,
        )
        start = 623347347957
        end = 623348236556
        threshold = stage.cost(start, end)
        solver = GridThresholdSolver()
        maximum = stage.backward_pass().max_end(start, threshold, end + 100)
        self.assertLessEqual(abs(maximum - end), 1.0)
        synthetic = WorkloadProblem(
            ChunkConstraints(end - start, 1, 1, 1, end - start),
            (StageCost("shifted", stage.fixed, stage.linear + stage.pair * start, stage.pair),),
        )
        limits = PassLimits((math.inf,), (threshold,))
        feasible, steps = solver.reach(synthetic, limits)
        self.assertTrue(feasible)
        boundaries = solver.backtrack(synthetic, limits, steps)
        self.assertEqual(boundaries[-1], end - start)

    def test_grid_loose_tolerance_still_finds_exact_grid_optimum(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(9, 5, 1, 1, 5),
            (
                StageCost("p0", 0.3, 7.0, 0.2, 5.0),
                StageCost("p1", 2.0, 1.0, 4.0, 0.4),
            ),
        )
        grid = GridThresholdSolver().solve(problem, {"absolute_load_tolerance": 1.0})
        dp = MinimaxDPSolver().solve(problem, {"max_grid_states": 100000})
        self.assertEqual(grid.objective, dp.objective)
        self.assertTrue(grid.exact_on_domain)

    def test_dp_budget_uses_reachable_transition_count(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(200, 200, 1, 1, 1),
            (StageCost("p0", 0.0, 1.0, 0.0),),
        )
        result = MinimaxDPSolver().solve(problem, {"max_grid_states": 200})
        self.assertEqual(result.metadata["transitions_budget_estimate"], 200)

    def test_verifier_rejects_small_relative_objective_error(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(2, 2, 1, 1, 1),
            (StageCost("p0", 0.0, 1e-12, 0.0),),
        )
        with self.assertRaisesRegex(SolverError, "objective"):
            verify_result(problem, SolveResult((0, 1, 2), 0.0, "bad", False))

    def test_verifier_rejects_malformed_boundaries(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(2, 2, 1, 1, 1),
            (StageCost("p0", 0.0, 1.0, 0.0),),
        )
        for boundaries in ((0, "bad", 2), (0, None, 2), (0, True, 2)):
            with self.subTest(boundaries=boundaries):
                with self.assertRaisesRegex(SolverError, "finite real numbers"):
                    verify_result(problem, SolveResult(boundaries, 1.0, "bad", False))

    def test_verifier_rejects_nonfinite_result(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(10, 2, 1, 1, 9),
            (StageCost("p0", 0.0, 1.0, 1.0, 1.0),),
        )
        with self.assertRaisesRegex(SolverError, "finite"):
            verify_result(problem, SolveResult((0.0, math.nan, 10.0), math.nan, "bad", False))

    def test_problem_rejects_duplicate_stage_names(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(10, 2, 1, 1, 9),
            (
                StageCost("duplicate", 0.0, 10.0, 0.0),
                StageCost("duplicate", 0.0, 1.0, 0.0),
            ),
        )
        with self.assertRaisesRegex(ConfigError, "unique"):
            problem.validate()

    def test_problem_rejects_overflowing_costs(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(10, 2, 1, 1, 9),
            (StageCost("p0", 1e308, 1e308, 0.0),),
        )
        with self.assertRaisesRegex(ConfigError, "not finite"):
            problem.validate()


if __name__ == "__main__":
    unittest.main()
