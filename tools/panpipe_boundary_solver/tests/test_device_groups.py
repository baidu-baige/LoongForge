# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import math
import random
import unittest
from dataclasses import replace

from panpipe_solver.domain import ChunkConstraints, RecomputePolicy, StageCost, WorkloadProblem
from panpipe_solver.solvers.dp import MinimaxDPSolver
from panpipe_solver.solvers.grid import GridThresholdSolver
from panpipe_solver.verification import verify_result

from test_forward_backward import _brute_force, _random_stage, _splits


def _cross_stage_objective(problem: WorkloadProblem, boundaries) -> float:
    """Old objective ``max_{p,i} F + max_{p,j} B``, which adds peaks of different stages."""
    forward = backward = -math.inf
    for index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        f, b = problem.pass_costs(start, end, index)
        forward, backward = max(forward, f), max(backward, b)
    return forward + backward


def _one_f_one_b_makespan(problem: WorkloadProblem, boundaries, sequences: int) -> float:
    """Zero-communication 1F1B on one stage per device; chunks are micro-batches."""
    stages = problem.stages
    count = len(stages)
    chunks = problem.constraints.chunk_count
    total = sequences * chunks
    forward = [[0.0] * total for _ in stages]
    backward = [[0.0] * total for _ in stages]
    for unit in range(total):
        index = unit % chunks
        start, end = boundaries[index], boundaries[index + 1]
        recompute = problem.is_recomputed(index)
        for p, stage in enumerate(stages):
            forward[p][unit], backward[p][unit] = stage.pass_costs(start, end, recompute)
    orders = []
    for p in range(count):
        warmup = min(count - 1 - p, total)
        order = [("F", unit) for unit in range(warmup)]
        for unit in range(total - warmup):
            order += [("F", unit + warmup), ("B", unit)]
        order += [("B", unit) for unit in range(total - warmup, total)]
        orders.append(order)
    done: dict[tuple[str, int, int], float] = {}
    clock = [0.0] * count
    cursor = [0] * count
    while any(cursor[p] < len(orders[p]) for p in range(count)):
        progressed = False
        for p in range(count):
            while cursor[p] < len(orders[p]):
                kind, unit = orders[p][cursor[p]]
                if kind == "F":
                    deps = [("F", p - 1, unit)] if p > 0 else []
                else:
                    deps = [("F", p, unit)] + ([("B", p + 1, unit)] if p < count - 1 else [])
                if any(dep not in done for dep in deps):
                    break
                begin = max([clock[p]] + [done[dep] for dep in deps])
                duration = forward[p][unit] if kind == "F" else backward[p][unit]
                clock[p] = done[(kind, p, unit)] = begin + duration
                cursor[p] += 1
                progressed = True
        if not progressed:
            raise AssertionError("1F1B order deadlocked")
    return max(clock)


def _random_problem(rng: random.Random, grouped: bool) -> WorkloadProblem:
    alignment = rng.choice([1, 2])
    count = rng.randint(2, 4)
    length = alignment * rng.randint(count + 2, 14)
    max_tokens = rng.choice([length, alignment * rng.randint(length // (alignment * count) + 1, length // alignment)])
    stages = [_random_stage(rng, f"p{index}") for index in range(rng.randint(2, 4))]
    if grouped:
        stages = [replace(stage, metadata={"pp_rank": rng.randint(0, 1)}) for stage in stages]
    recompute = rng.choice([None, RecomputePolicy(rng.randint(0, count - 1))])
    return WorkloadProblem(
        ChunkConstraints(length, count, alignment, alignment, max_tokens), tuple(stages), recompute=recompute
    )


class DeviceGroupObjectiveTest(unittest.TestCase):
    def test_grid_and_dp_match_bruteforce_with_several_groups(self) -> None:
        rng = random.Random(20261009)
        for case in range(60):
            problem = _random_problem(rng, grouped=case % 3 == 0)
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
                self.assertEqual(verification["bottleneck_group"], grid.metadata["bottleneck_group"])

    def test_peaks_on_different_stages_are_not_added(self) -> None:
        # "a" peaks in forward, "b" in backward; no slot runs both peaks.
        problem = WorkloadProblem(
            ChunkConstraints(6, 2, 1, 1, 6),
            (
                StageCost("a", 0.0, 4.0, 0.0, forward_linear=3.0),
                StageCost("b", 0.0, 4.0, 0.0, forward_linear=1.0),
            ),
        )
        boundaries = (0, 3, 6)
        self.assertEqual(problem.objective(boundaries), 12.0)
        self.assertEqual(_cross_stage_objective(problem, boundaries), 18.0)
        self.assertEqual(GridThresholdSolver().solve(problem, {}).objective, 12.0)

    def test_objective_never_exceeds_cross_stage_sum(self) -> None:
        rng = random.Random(5)
        for case in range(20):
            problem = _random_problem(rng, grouped=False)
            for boundaries in itertools.islice(_splits(problem), 30):
                with self.subTest(case=case, boundaries=boundaries):
                    self.assertLessEqual(
                        problem.objective(boundaries), _cross_stage_objective(problem, boundaries)
                    )

    def test_one_f_one_b_makespan_is_bounded_by_objective(self) -> None:
        # C_max <= (M N + P - 1) max_p (max F_p + max B_p).
        rng = random.Random(11)
        for case in range(40):
            problem = _random_problem(rng, grouped=False)
            sequences = rng.randint(1, 3)
            slots = sequences * problem.constraints.chunk_count + len(problem.stages) - 1
            for boundaries in itertools.islice(_splits(problem), 10):
                with self.subTest(case=case, boundaries=boundaries):
                    makespan = _one_f_one_b_makespan(problem, boundaries, sequences)
                    self.assertLessEqual(makespan, slots * problem.objective(boundaries) * (1 + 1e-12))

    def test_dominated_group_is_not_searched(self) -> None:
        heavy = StageCost("heavy", 1.0, 6.0, 0.4, 1.0, forward_linear=2.0, forward_pair=0.2)
        light = StageCost("light", 0.5, 5.0, 0.3, 1.0, forward_linear=2.0, forward_pair=0.1)
        # Forward-only pair makes "skewed" incomparable with "heavy".
        skewed = StageCost("skewed", 0.0, 3.0, 0.6, forward_linear=1.0, forward_pair=0.6)
        problem = WorkloadProblem(ChunkConstraints(12, 3, 1, 1, 12), (light, heavy, skewed))
        self.assertEqual(problem.search_groups, (1, 2))
        twins = WorkloadProblem(ChunkConstraints(12, 3, 1, 1, 12), (heavy, replace(heavy, name="twin")))
        self.assertEqual(twins.search_groups, (0,))
        grid = GridThresholdSolver().solve(problem, {})
        self.assertTrue(math.isclose(grid.objective, _brute_force(problem), rel_tol=1e-12))
        self.assertEqual(grid.metadata["search_groups"], ["heavy", "skewed"])

    def test_stages_on_one_device_share_a_group(self) -> None:
        stages = tuple(
            StageCost(f"stage_p{rank}_v{chunk}", 0.0, 1.0 + rank, 0.0, forward_linear=0.5,
                      metadata={"pp_rank": rank, "vpp_rank": chunk})
            for chunk in range(2) for rank in range(2)
        )
        problem = WorkloadProblem(ChunkConstraints(8, 2, 1, 1, 8), stages)
        self.assertEqual(
            [(group.name, group.stages) for group in problem.groups],
            [("device_0", (0, 2)), ("device_1", (1, 3))],
        )
        boundaries = (0, 4, 8)
        maxima = problem.group_pass_maxima(boundaries)
        self.assertEqual(maxima[1], (2.0, 6.0))
        self.assertEqual(problem.objective(boundaries), 8.0)


if __name__ == "__main__":
    unittest.main()
