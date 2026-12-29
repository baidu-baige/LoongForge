# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import math
import random
import unittest
from pathlib import Path

from panpipe_solver.builder import build_static_problem
from panpipe_solver.config import InputConfig
from panpipe_solver.domain import (
    ChunkConstraints,
    RecomputePolicy,
    StageCost,
    WorkloadProblem,
)
from panpipe_solver.errors import ConfigError
from panpipe_solver.providers.attention import resolve_attention_terms
from panpipe_solver.solvers.dp import MinimaxDPSolver
from panpipe_solver.solvers.grid import GridThresholdSolver
from panpipe_solver.verification import verify_result


def _splits(problem: WorkloadProblem):
    c = problem.constraints
    for inner in itertools.combinations(
        range(c.alignment, c.sequence_length, c.alignment), c.chunk_count - 1
    ):
        boundaries = (0, *inner, c.sequence_length)
        lengths = [y - x for x, y in zip(boundaries, boundaries[1:])]
        if all(c.min_chunk_tokens <= length <= c.max_chunk_tokens for length in lengths):
            yield boundaries


def _brute_force(problem: WorkloadProblem) -> float:
    return min(problem.objective(boundaries) for boundaries in _splits(problem))


def _random_stage(rng: random.Random, name: str) -> StageCost:
    """Stage whose forward share differs per term, like a forward-only Indexer pair."""
    linear = rng.uniform(0.5, 6.0)
    pair = rng.choice([0.0, rng.uniform(0.01, 0.4)])
    routing = rng.choice([0.0, rng.uniform(0.0, 2.0)])
    fixed = rng.choice([0.0, rng.uniform(0.0, 1.0)])
    square = rng.choice([0.0, rng.uniform(0.0, 0.3)])
    return StageCost(
        name, fixed, linear, pair, routing,
        forward_fixed=fixed * rng.uniform(0.0, 1.0),
        forward_linear=linear * rng.uniform(0.2, 0.5),
        forward_pair=pair * rng.uniform(0.3, 1.0),
        forward_routing=routing * rng.uniform(0.2, 0.5),
        length_square=square,
        forward_length_square=square * rng.uniform(0.3, 1.0),
    )


class ForwardBackwardObjectiveTest(unittest.TestCase):
    def test_grid_and_dp_match_bruteforce_on_non_proportional_split(self) -> None:
        rng = random.Random(20260923)
        for case in range(60):
            alignment = rng.choice([1, 2])
            count = rng.randint(2, 4)
            length = alignment * rng.randint(count + 2, 16)
            max_tokens = rng.choice([length, alignment * rng.randint(length // (alignment * count) + 1, length // alignment)])
            stages = tuple(_random_stage(rng, f"p{index}") for index in range(rng.randint(1, 3)))
            recompute = rng.choice([None, RecomputePolicy(rng.randint(0, count - 1))])
            problem = WorkloadProblem(
                ChunkConstraints(length, count, alignment, alignment, max_tokens),
                stages,
                recompute=recompute,
            )
            with self.subTest(case=case):
                brute = _brute_force(problem)
                grid = GridThresholdSolver().solve(problem, {})
                dp = MinimaxDPSolver().solve(problem, {"max_grid_states": 10**6})
                self.assertTrue(math.isclose(grid.objective, brute, rel_tol=1e-12, abs_tol=1e-12))
                self.assertTrue(math.isclose(dp.objective, brute, rel_tol=1e-12, abs_tol=1e-12))
                self.assertTrue(grid.exact_on_domain)
                self.assertLessEqual(grid.metadata["lower_bound"], brute * (1 + 1e-12) + 1e-12)
                verification = verify_result(problem, grid)
                self.assertAlmostEqual(verification["objective_recomputed"], grid.objective)

    def test_grid_reports_pass_maxima_of_its_split(self) -> None:
        # stage "a" is forward-heavy per token; stage "b" carries a forward-only
        # pair term, so the F and B bottlenecks sit on different stages.
        problem = WorkloadProblem(
            ChunkConstraints(12, 3, 1, 1, 12),
            (
                StageCost("a", 0.0, 4.0, 0.0, forward_linear=3.0),
                StageCost("b", 0.0, 1.0, 0.5, forward_linear=0.2, forward_pair=0.5),
            ),
        )
        grid = GridThresholdSolver().solve(problem, {})
        self.assertEqual(grid.objective, _brute_force(problem))
        maxima = dict(zip((group.name for group in problem.groups), problem.group_pass_maxima(grid.boundaries)))
        forward, backward = maxima[grid.metadata["bottleneck_group"]]
        self.assertEqual(grid.metadata["forward_max"], forward)
        self.assertEqual(grid.metadata["backward_max"], backward)
        self.assertEqual(grid.objective, max(f + b for f, b in maxima.values()))

    def test_length_square_cost_and_max_end(self) -> None:
        stage = StageCost("p0", 0.5, 2.0, 0.25, length_square=0.75, forward_length_square=0.75)
        forward = stage.forward_pass()
        self.assertAlmostEqual(forward.cost(3.0, 7.0), 0.75 * 16)
        self.assertAlmostEqual(stage.cost(3.0, 7.0), 0.5 + 2.0 * 4 + 0.25 * 4 * 11 / 2 + 0.75 * 16)
        self.assertTrue(stage.backward_pass().length_square == 0.0)
        for start, end in ((0.0, 5.0), (3.0, 7.0), (100.0, 131.0)):
            threshold = stage.cost(start, end)
            self.assertAlmostEqual(stage.total_pass().max_end(start, threshold, 1e6), end)

    def test_lower_bound_holds_with_length_square(self) -> None:
        rng = random.Random(7)
        for case in range(40):
            stages = tuple(_random_stage(rng, f"p{index}") for index in range(rng.randint(1, 3)))
            problem = WorkloadProblem(ChunkConstraints(12, 3, 1, 1, 12), stages)
            bound = max(forward + backward for forward, backward in problem.pass_lower_bounds())
            with self.subTest(case=case):
                self.assertLessEqual(bound, _brute_force(problem) * (1 + 1e-12) + 1e-12)

    def test_forward_part_cannot_exceed_total(self) -> None:
        for field in ("forward_fixed", "forward_linear", "forward_pair", "forward_routing", "forward_length_square"):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ConfigError, field):
                    StageCost("p0", 1.0, 1.0, 1.0, 1.0, **{field: 2.0})

    def test_backward_is_total_minus_forward(self) -> None:
        stage = StageCost("p0", 1.0, 6.0, 2.0, 0.0, forward_fixed=0.5, forward_linear=2.0, forward_pair=2.0)
        forward, backward = stage.pass_costs(2.0, 4.0)
        self.assertEqual(forward + backward, stage.cost(2.0, 4.0))
        # forward = 0.5 + (2+1)*2 + 2*2*6/2 = 18.5; backward = 0.5 + 4*2 = 8.5
        self.assertEqual((forward, backward), (18.5, 8.5))
        recomputed = stage.pass_costs(2.0, 4.0, recompute=True)
        self.assertEqual(recomputed, (18.5, stage.cost(2.0, 4.0)))

    def test_proportional_split_reduces_to_total_minimax(self) -> None:
        # Every term has forward share 1/3 on both stages, so the optimum of
        # max F + max B equals the optimum of max_{p,i} T_{p,i}.
        problem = WorkloadProblem(
            ChunkConstraints(64, 4, 1, 1, 64),
            (
                StageCost("p0", 0.0, 3.0, 0.2, forward_linear=1.0, forward_pair=0.2 / 3),
                StageCost("p1", 0.0, 6.0, 0.1, forward_linear=2.0, forward_pair=0.1 / 3),
            ),
        )
        grid = GridThresholdSolver().solve(problem, {})
        total_minimax = min(
            max(stage.cost(x, y) for stage in problem.stages for x, y in zip(b, b[1:]))
            for b in _splits(problem)
        )
        self.assertTrue(math.isclose(grid.objective, total_minimax, rel_tol=1e-12))

    def test_indexer_projection_forward_is_half_of_total(self) -> None:
        model = {
            "model_type": "generic",
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_query_groups": 8,
            "q_lora_rank": 1024,
            "kv_lora_rank": 512,
            "qk_head_dim": 128,
            "qk_pos_emb_head_dim": 64,
            "v_head_dim": 128,
            "dsa_indexer_n_heads": 16,
            "dsa_indexer_head_dim": 64,
            "dsa_indexer_topk": 256,
        }
        terms, _ = resolve_attention_terms(
            model, {}, {}, {"moe_routing": {}},
            {"attention": {"projection": "mla", "core": "sparse_topk", "indexer": "dsa_indexer"}},
        )
        expected = 2 * 1024 * 16 * 64 + 2 * 4096 * 64 + 2 * 4096 * 16
        self.assertEqual(terms.index_projection_forward, expected)
        self.assertEqual(terms.index_projection, 2 * expected)

    def test_builder_rejects_other_objectives(self) -> None:
        raw = {
            "training": {"phase": "pretrain", "sequence_length": 16},
            "parallel": {"pipeline_parallel": 1},
            "workload_model": {
                "objective_unit": "flops",
                "objective": "chunk_minimax",
                "accounting": {"coefficient_source": "predeclared"},
                "coefficient_overrides": {"stages": [{"name": "stage_0", "linear": 3, "pair": 1}]},
            },
            "chunking": {
                "chunk_count": {"mode": "fixed", "value": 2},
                "constraints": {
                    "alignment": 1,
                    "min_chunk_tokens": {"mode": "explicit", "value": 1},
                    "max_chunk_tokens": {"mode": "disabled"},
                },
            },
        }
        with self.assertRaisesRegex(ConfigError, "forward_backward_minimax"):
            build_static_problem(InputConfig(Path("in_memory.yaml"), raw))
        raw["workload_model"]["objective"] = "forward_backward_minimax"
        raw["workload_model"]["coefficient_overrides"]["stages"][0]["forward_fixed"] = 0.0
        problem = build_static_problem(InputConfig(Path("in_memory.yaml"), raw))
        self.assertEqual(problem.stages[0].forward_fixed, 0.0)


if __name__ == "__main__":
    unittest.main()
