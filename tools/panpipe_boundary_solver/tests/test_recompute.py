# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import math
import tempfile
import unittest
from pathlib import Path

from panpipe_solver.builder import _recompute_policy, build_static_problem
from panpipe_solver.config import InputConfig, load_config
from panpipe_solver.domain import (
    ChunkConstraints,
    RecomputePolicy,
    StageCost,
    WorkloadProblem,
)
from panpipe_solver.errors import ConfigError, SolverError
from panpipe_solver.serialization import problem_snapshot, solution_document
from panpipe_solver.solvers.dp import MinimaxDPSolver
from panpipe_solver.solvers.grid import GridThresholdSolver
from panpipe_solver.verification import verify_result

ROOT = Path(__file__).resolve().parents[1]


def _brute_force(problem: WorkloadProblem) -> float:
    """Exhaustive ``min max_g (max F_g + max B_g)`` over all aligned boundary
    vectors; a checkpointed (earlier) chunk re-runs its forward inside its backward."""
    c = problem.constraints
    best = math.inf
    for inner in itertools.combinations(
        range(c.alignment, c.sequence_length, c.alignment), c.chunk_count - 1
    ):
        boundaries = (0, *inner, c.sequence_length)
        lengths = [y - x for x, y in zip(boundaries, boundaries[1:])]
        if all(c.min_chunk_tokens <= length <= c.max_chunk_tokens for length in lengths):
            best = min(best, problem.objective(boundaries))
    return best


class RecomputeStageCostTest(unittest.TestCase):
    def test_recompute_adds_exact_forward_terms(self) -> None:
        # merged forward+backward: linear=10, pair=2, routing=1
        # forward-only:            linear=4, pair=1, routing=0.5
        stage = StageCost(
            "p0", 0.0, 10.0, 2.0, 1.0,
            forward_linear=4.0, forward_pair=1.0, forward_routing=0.5,
        )
        # cost(0, 4, False) = (10+1)*4 + 2*4*4/2 + 1*2 = 44 + 16 + 2 = 62
        self.assertEqual(stage.cost(0.0, 4.0, False), 62.0)
        # recompute adds (4+0.5)*4 + 1*4*4/2 + 0.5*2 = 18 + 8 + 1 = 27 -> 89
        self.assertEqual(stage.cost(0.0, 4.0, True), 89.0)

    def test_recompute_forward_pair_is_position_dependent(self) -> None:
        stage = StageCost(
            "p0", 0.0, 10.0, 2.0, 1.0,
            forward_linear=4.0, forward_pair=1.0, forward_routing=0.5,
        )
        # cost(2, 6, False) = 44 + 2*4*8/2 + 2 = 44 + 32 + 2 = 78
        self.assertEqual(stage.cost(2.0, 6.0, False), 78.0)
        # recompute adds 18 + 1*4*8/2 + 1 = 18 + 16 + 1 = 35 -> 113
        self.assertEqual(stage.cost(2.0, 6.0, True), 113.0)


class RecomputePolicyTest(unittest.TestCase):
    def test_index_threshold_switches_at_tail(self) -> None:
        policy = RecomputePolicy(keep_activations_chunks=2)
        self.assertTrue(policy.recompute(0, 5))
        self.assertTrue(policy.recompute(1, 5))
        self.assertTrue(policy.recompute(2, 5))
        self.assertFalse(policy.recompute(3, 5))
        self.assertFalse(policy.recompute(4, 5))

    def test_keep_zero_recomputes_every_chunk(self) -> None:
        policy = RecomputePolicy(keep_activations_chunks=0)
        self.assertTrue(all(policy.recompute(i, 5) for i in range(5)))


class RecomputePassCostTest(unittest.TestCase):
    def _problem(self) -> WorkloadProblem:
        # total = 3 per token, forward = 1 per token; recompute adds the forward
        stage = StageCost("p0", 0.0, 3.0, 0.0, forward_linear=1.0)
        return WorkloadProblem(
            ChunkConstraints(10, 4, 1, 1, 9),
            (stage,),
            recompute=RecomputePolicy(keep_activations_chunks=1),
        )

    def test_pass_costs_put_recompute_into_backward(self) -> None:
        problem = self._problem()
        # chunk_count=4, keep=1 -> indices 0..2 recompute, index 3 does not
        self.assertEqual(problem.pass_costs(0.0, 2.0, 0), (2.0, 6.0))
        self.assertEqual(problem.pass_costs(0.0, 2.0, 2), (2.0, 6.0))
        self.assertEqual(problem.pass_costs(0.0, 2.0, 3), (2.0, 4.0))

    def test_pass_costs_require_index_when_recompute_active(self) -> None:
        problem = self._problem()
        with self.assertRaisesRegex(ConfigError, "index"):
            problem.pass_costs(0.0, 2.0)


class RecomputeSolverTest(unittest.TestCase):
    def test_grid_and_dp_match_bruteforce_under_recompute(self) -> None:
        stage = StageCost("p0", 0.0, 3.0, 0.0, forward_linear=1.0)
        problem = WorkloadProblem(
            ChunkConstraints(4, 2, 1, 1, 3),
            (stage,),
            recompute=RecomputePolicy(keep_activations_chunks=1),
        )
        grid = GridThresholdSolver().solve(problem, {})
        dp = MinimaxDPSolver().solve(problem, {})
        brute = _brute_force(problem)
        # chunk 0 (checkpointed): F = a, B = 3a; chunk 1: F = 4-a, B = 2(4-a).
        # a=1: 3+6, a=2: 2+6, a=3: 3+9 -> optimum a=2, objective 8
        self.assertTrue(math.isclose(grid.objective, brute, rel_tol=0, abs_tol=1e-9))
        self.assertTrue(math.isclose(dp.objective, brute, rel_tol=0, abs_tol=1e-9))
        self.assertEqual(grid.boundaries, (0, 2, 4))
        self.assertEqual(dp.boundaries, (0, 2, 4))
        self.assertEqual(grid.objective, 8.0)

    def test_verify_result_accepts_recompute_solution(self) -> None:
        stage = StageCost("p0", 0.0, 3.0, 0.0, forward_linear=1.0)
        problem = WorkloadProblem(
            ChunkConstraints(4, 2, 1, 1, 3),
            (stage,),
            recompute=RecomputePolicy(keep_activations_chunks=1),
        )
        result = GridThresholdSolver().solve(problem, {})
        verification = verify_result(problem, result)
        self.assertTrue(verification["constraints_valid"])
        self.assertEqual(verification["chunks"][0]["recompute"], True)
        self.assertEqual(verification["chunks"][1]["recompute"], False)

    def test_verify_result_catches_misplaced_recompute(self) -> None:
        stage = StageCost("p0", 0.0, 3.0, 0.0, forward_linear=1.0)
        problem = WorkloadProblem(
            ChunkConstraints(4, 2, 1, 1, 3),
            (stage,),
            recompute=RecomputePolicy(keep_activations_chunks=1),
        )
        result = GridThresholdSolver().solve(problem, {})
        # Objective computed without the recompute charge: F* = 2, B* = 4 -> 6
        # instead of F* = 2, B* = 6 -> 8.
        wrong = type(result)(
            boundaries=result.boundaries,
            objective=6.0,
            solver=result.solver,
            exact_on_domain=result.exact_on_domain,
            metadata=result.metadata,
        )
        with self.assertRaisesRegex(SolverError, "objective"):
            verify_result(problem, wrong)


class RecomputePolicyParsingTest(unittest.TestCase):
    def test_absent_or_equal_to_chunk_count_means_no_recompute(self) -> None:
        self.assertIsNone(_recompute_policy({}, 4))
        self.assertIsNone(_recompute_policy({"keep_activations_chunks": 4}, 4))

    def test_valid_values_produce_policy(self) -> None:
        self.assertEqual(_recompute_policy({"keep_activations_chunks": 0}, 4), RecomputePolicy(0))
        self.assertEqual(_recompute_policy({"keep_activations_chunks": 2}, 4), RecomputePolicy(2))

    def test_range_and_type_are_validated(self) -> None:
        with self.assertRaisesRegex(ConfigError, "exceeds"):
            _recompute_policy({"keep_activations_chunks": 5}, 4)
        for bad in (-1, True, 2.5, "2"):
            with self.assertRaisesRegex(ConfigError, "nonnegative integer"):
                _recompute_policy({"keep_activations_chunks": bad}, 4)


def _minimal_raw(**training: object) -> dict:
    raw = {
        "schema_version": "panpipe-boundary-input/v1",
        "training": {"phase": "pretrain", "sequence_length": 4},
        "parallel": {"pipeline_parallel": 1},
        "workload_model": {
            "objective_unit": "flops",
            "accounting": {"coefficient_source": "predeclared"},
            "coefficient_overrides": {
                "stages": [
                    {"name": "stage_0", "linear": 3.0, "pair": 0, "forward_linear": 1.0},
                ]
            },
        },
        "chunking": {
            "chunk_count": {"mode": "fixed", "value": 2},
            "constraints": {
                "alignment": 1,
                "min_chunk_tokens": {"mode": "explicit", "value": 1},
                "max_chunk_tokens": {"mode": "disabled"},
            },
        },
        "solver": {"algorithm": "auto"},
        "artifacts": {"output_path": "out.yaml"},
    }
    raw["training"].update(training)
    return raw


class RecomputeEndToEndTest(unittest.TestCase):
    def test_predeclared_recompute_solves_with_forward_charge(self) -> None:
        raw = _minimal_raw(keep_activations_chunks=1)
        problem = build_static_problem(InputConfig(Path("in_memory.yaml"), raw))
        self.assertEqual(problem.recompute, RecomputePolicy(keep_activations_chunks=1))
        self.assertEqual(problem.stages[0].forward_linear, 1.0)
        result = GridThresholdSolver().solve(problem, {})
        self.assertEqual(result.objective, 8.0)
        self.assertEqual(result.boundaries, (0, 2, 4))

    def test_no_keep_activations_chunks_has_no_recompute(self) -> None:
        problem = build_static_problem(InputConfig(Path("in_memory.yaml"), _minimal_raw()))
        self.assertIsNone(problem.recompute)
        # without recompute the backward pass is the total minus the forward
        self.assertEqual(problem.stages[0].forward_linear, 1.0)
        self.assertEqual(problem.stages[0].cost(0.0, 1.0), 3.0)
        self.assertEqual(problem.pass_costs(0.0, 1.0, 0), (1.0, 2.0))

    def test_load_config_validates_keep_activations_chunks_type(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
            import yaml

            yaml.safe_dump(_minimal_raw(keep_activations_chunks="1"), handle)
            path = handle.name
        try:
            with self.assertRaisesRegex(ConfigError, "nonnegative integer"):
                load_config(path)
        finally:
            Path(path).unlink()


class RecomputeSerializationTest(unittest.TestCase):
    def test_snapshot_and_document_carry_recompute_and_forward(self) -> None:
        stage = StageCost("p0", 0.0, 3.0, 0.0, forward_linear=1.0)
        problem = WorkloadProblem(
            ChunkConstraints(4, 2, 1, 1, 3),
            (stage,),
            recompute=RecomputePolicy(keep_activations_chunks=1),
        )
        snapshot = problem_snapshot(problem)
        self.assertEqual(snapshot["recompute"], {"keep_activations_chunks": 1, "recompute_chunk_count": 1})
        self.assertEqual(snapshot["stages"][0]["forward_linear"], 1.0)

        result = GridThresholdSolver().solve(problem, {})
        verification = verify_result(problem, result)
        document = solution_document(problem, result, verification)
        self.assertEqual(document["recompute"], {"keep_activations_chunks": 1, "recompute_chunk_count": 1})
        self.assertEqual(document["chunks"][0]["recompute"], True)
        self.assertEqual(document["chunks"][1]["recompute"], False)
        self.assertEqual(document["objective"]["type"], "forward_backward_minimax")
        self.assertEqual(document["objective"]["value"], 8.0)
        self.assertEqual(document["objective"]["forward_max"], 2.0)
        self.assertEqual(document["objective"]["backward_max"], 6.0)
        self.assertEqual(document["chunks"][0]["backward"]["stage_costs"], {"p0": 6.0})

    def test_snapshot_omits_recompute_when_absent(self) -> None:
        stage = StageCost("p0", 0.0, 1.0, 0.0)
        problem = WorkloadProblem(ChunkConstraints(4, 2, 1, 1, 3), (stage,))
        self.assertNotIn("recompute", problem_snapshot(problem))


if __name__ == "__main__":
    unittest.main()
