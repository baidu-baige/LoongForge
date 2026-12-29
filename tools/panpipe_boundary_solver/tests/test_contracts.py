# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import unittest
from pathlib import Path

from panpipe_solver.builder import build_static_problem
from panpipe_solver.config import InputConfig, load_config
from panpipe_solver.domain import ChunkConstraints, SolveResult, StageCost, WorkloadProblem
from panpipe_solver.errors import ConfigError, InfeasibleError
from panpipe_solver.serialization import problem_snapshot, solution_document


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/glm5_2_pp8_n8.yaml"


class ContractTest(unittest.TestCase):
    def test_invalid_indexshare_stage_start_is_rejected(self) -> None:
        loaded = load_config(EXAMPLE)
        raw = copy.deepcopy(loaded.raw)
        raw["parallel"]["pipeline_partition"]["decoder_layer_boundaries"] = [
            0, 11, 18, 26, 34, 46, 58, 70, 78
        ]
        with self.assertRaisesRegex(ConfigError, "IndexShare"):
            build_static_problem(InputConfig(loaded.path, raw))

    def test_override_stage_count_must_match_pipeline_parallel(self) -> None:
        raw = {
            "training": {"phase": "pretrain", "sequence_length": 1024},
            "parallel": {"pipeline_parallel": 2},
            "workload_model": {
                "accounting": {
                    "coefficient_source": "predeclared",
                    "coefficient_overrides": {},
                },
                "coefficient_overrides": {"stages": [
                    {"name": "stage_0", "linear": 1000, "pair": 1},
                    {"name": "stage_1", "linear": 1000, "pair": 1},
                ]},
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
        raw["workload_model"]["coefficient_overrides"]["stages"].pop()
        with self.assertRaisesRegex(ConfigError, "stage count"):
            build_static_problem(InputConfig(ROOT / "in_memory.yaml", raw))

    def test_infeasible_alignment_is_rejected(self) -> None:
        constraints = ChunkConstraints(
            sequence_length=10,
            chunk_count=2,
            alignment=4,
            min_chunk_tokens=1,
            max_chunk_tokens=9,
        )
        with self.assertRaisesRegex(InfeasibleError, "divisible"):
            constraints.validate()

    def test_objective_unit_round_trips_to_outputs(self) -> None:
        problem = WorkloadProblem(
            constraints=ChunkConstraints(8, 2, 1, 1, 7),
            stages=(StageCost("p0", 0.0, 2.0, 1.0),),
            metadata={"objective_unit": "equivalent_flops"},
        )
        result = SolveResult((0, 5, 8), 25.0, "test", False)
        verification = {
            "constraints_valid": True,
            "forward_max": 0.0,
            "backward_max": 25.0,
            "max_objective_residual": 0.0,
            "chunks": [],
        }
        self.assertEqual(
            solution_document(problem, result, verification)["objective"]["unit"],
            "equivalent_flops",
        )
        self.assertEqual(problem_snapshot(problem)["objective_unit"], "equivalent_flops")


if __name__ == "__main__":
    unittest.main()
