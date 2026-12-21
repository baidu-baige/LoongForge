# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import unittest
from pathlib import Path

from panpipe_solver.builder import build_static_problem
from panpipe_solver.config import InputConfig, load_config
from panpipe_solver.errors import ConfigError
from panpipe_solver.layout import (
    build_virtual_stages_from_layout,
    expand_layout,
    parse_layout_segments,
)
from panpipe_solver.pipeline import build_problem


ROOT = Path(__file__).resolve().parents[1]
DEEPSEEK = ROOT / "examples/deepseek_v3_pp8_n8.yaml"


class LayoutParsingTest(unittest.TestCase):
    def test_expand_repetition_groups(self) -> None:
        spec = "Etttt|ttt|(tttt|)*5tttt|(tttt|)*7ttmL"
        segments = parse_layout_segments(spec)
        self.assertEqual(len(segments), 16)
        self.assertEqual(segments[0], "Etttt")
        self.assertEqual(segments[-1], "ttmL")
        self.assertTrue(all(seg == "tttt" for seg in segments[2:7]))

    def test_trailing_pipe_is_ignored(self) -> None:
        self.assertEqual(parse_layout_segments("tt|tt|"), ["tt", "tt"])

    def test_decoder_layers_and_module_placement(self) -> None:
        stages = build_virtual_stages_from_layout(
            "Etttt|ttt|(tttt|)*5tttt|(tttt|)*7ttmL", pipeline_parallel=8,
            virtual_pipeline_parallel=2,
        )
        self.assertEqual(len(stages), 16)
        self.assertEqual(sum(s.num_decoder_layers for s in stages), 61)
        # Schedule order is vpp-major: index i -> pp_rank i % PP, vpp_rank i // PP.
        self.assertEqual((stages[0].pp_rank, stages[0].vpp_rank), (0, 0))
        self.assertEqual((stages[15].pp_rank, stages[15].vpp_rank), (7, 1))
        self.assertTrue(stages[0].embedding)
        self.assertTrue(stages[15].loss)
        self.assertEqual(stages[15].mtp_layers, 1)
        self.assertEqual([stages[0].decoder_start, stages[0].decoder_end], [0, 4])
        self.assertEqual([stages[15].decoder_start, stages[15].decoder_end], [59, 61])

    def test_unknown_item_is_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "unsupported layout item"):
            parse_layout_segments("ttXt")

    def test_stage_count_must_match_pp_times_vpp(self) -> None:
        with self.assertRaisesRegex(ConfigError, "pipeline_parallel"):
            build_virtual_stages_from_layout("t|t|t", 8, 2)

    def test_empty_segment_is_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "empty stage segment"):
            parse_layout_segments("tt||tt")

    def test_expand_handles_whitespace(self) -> None:
        self.assertEqual(expand_layout("(tt|)*2 tt"), "tt|tt|tt")


class VppBuilderTest(unittest.TestCase):
    def test_layout_builds_sixteen_virtual_stages(self) -> None:
        problem = build_problem(DEEPSEEK)
        self.assertEqual(len(problem.stages), 16)
        names = [stage.name for stage in problem.stages]
        self.assertEqual(names[0], "stage_p0_v0")
        self.assertEqual(names[-1], "stage_p7_v1")
        pipeline = problem.metadata["pipeline"]
        self.assertEqual(pipeline["virtual_pipeline_parallel"], 2)
        self.assertEqual(pipeline["pipeline_parallel"], 8)
        # Output logits + MTP land on the last virtual stage (pp7, vpp1).
        self.assertIn("stage_module_linear", problem.stages[-1].metadata)

    def test_layout_layer_sum_mismatch_is_rejected(self) -> None:
        loaded = load_config(DEEPSEEK)
        raw = copy.deepcopy(loaded.raw)
        raw["parallel"]["pipeline_partition"]["layout"] = "Ett|tt|(tt|)*13tmL"
        with self.assertRaisesRegex(ConfigError, "decoder layers"):
            build_static_problem(InputConfig(loaded.path, raw))

    def test_vpp_without_layout_needs_fine_boundaries(self) -> None:
        loaded = load_config(DEEPSEEK)
        raw = copy.deepcopy(loaded.raw)
        raw["parallel"]["pipeline_partition"] = {
            "mode": "explicit",
            "decoder_layer_boundaries": [0, 8, 15, 23, 31, 39, 47, 55, 61],
        }
        with self.assertRaisesRegex(ConfigError, "virtual_pipeline_parallel"):
            build_static_problem(InputConfig(loaded.path, raw))

    def test_default_uniform_vpp_split(self) -> None:
        loaded = load_config(DEEPSEEK)
        raw = copy.deepcopy(loaded.raw)
        raw["parallel"]["virtual_pipeline_parallel"] = 1
        raw["parallel"]["pipeline_parallel"] = 61
        raw["parallel"]["pipeline_partition"] = {"mode": "uniform"}
        problem = build_static_problem(InputConfig(loaded.path, raw))
        self.assertEqual(len(problem.stages), 61)


if __name__ == "__main__":
    unittest.main()
