# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest
from pathlib import Path

import copy

from panpipe_solver.builder import _add_stage_modules, _moe_pattern, build_static_problem
from panpipe_solver.coefficients import LayerCoefficients
from panpipe_solver.config import InputConfig, load_yaml
from panpipe_solver.domain import StageCost
from panpipe_solver.errors import ConfigError
from panpipe_solver.layout import VirtualStage
from panpipe_solver.pipeline import build_problem


ROOT = Path(__file__).resolve().parents[1]


def _coefficients() -> LayerCoefficients:
    return LayerCoefficients(
        dense_linear=10.0, dense_owner_linear=11.0, moe_owner_linear=21.0,
        moe_skip_linear=20.0, owner_pair=3.0, core_pair=1.0, moe_routing_delta=7.0,
        terms={}, attention_capabilities={},
    )


class BuilderTest(unittest.TestCase):
    def test_static_glm_coefficients(self) -> None:
        problem = build_problem(ROOT / "examples/glm5_2_pp8_n8.yaml")
        self.assertEqual(len(problem.stages), 8)
        self.assertEqual(
            [stage.metadata["indexer_layers"] for stage in problem.stages],
            [4, 2, 2, 2, 3, 3, 3, 2],
        )
        self.assertEqual(
            [stage.pair for stage in problem.stages],
            # The last stage adds the MTP block's beta on top of its two indexer layers.
            [32768, 16384, 16384, 16384, 24576, 24576, 24576, 24576],
        )
        self.assertEqual(problem.constraints.min_chunk_tokens, 4096)

    def test_tp_indexer_skew_follows_last_rank(self) -> None:
        path = ROOT / "examples/glm5_2_pp8_n8.yaml"
        raw = load_yaml(path)
        self.assertEqual(raw["parallel"]["tensor_parallel"], 8)
        problem = build_static_problem(InputConfig(path, raw))
        for stage in problem.stages:
            # Indexer pairs (MTP included) are the whole pair term here; skew is (1 - 1/8) / 2.
            self.assertEqual(stage.length_square, stage.pair * 7 / 16)
            self.assertEqual(stage.forward_length_square, stage.forward_pair * 7 / 16)
        single = copy.deepcopy(raw)
        single["parallel"]["tensor_parallel"] = 1
        flat = build_static_problem(InputConfig(path, single))
        self.assertTrue(all(stage.length_square == 0.0 for stage in flat.stages))
        self.assertEqual([s.pair for s in flat.stages], [s.pair for s in problem.stages])
        self.assertEqual([s.linear for s in flat.stages], [s.linear for s in problem.stages])

    def test_mtp_block_carries_a_position_dependent_pair_term(self) -> None:
        problem = build_problem(ROOT / "examples/glm5_2_pp8_n8.yaml")
        stage = problem.stages[-1]
        # Two indexer decoder layers plus the MTP block, each contributing beta = 8192.
        self.assertEqual(stage.metadata["indexer_layers"], 2)
        self.assertEqual(stage.metadata["stage_mtp_pair"], 8192.0)
        self.assertEqual(stage.pair, 3 * 8192)
        for other in problem.stages[:-1]:
            self.assertNotIn("stage_mtp_pair", other.metadata)
            self.assertEqual(other.pair, 8192 * other.metadata["indexer_layers"])

    def test_stages_without_mtp_layers_are_left_untouched(self) -> None:
        model = {"hidden_size": 4, "num_layers": 2, "vocab_size_in_config_file": 8}
        workload = {"accounting": {"include_output_logits": True, "include_mtp": True}}
        stages = [
            StageCost(name="stage_0", fixed=0.0, linear=100.0, pair=5.0, routing=0.0),
            StageCost(name="stage_1", fixed=0.0, linear=100.0, pair=5.0, routing=0.0),
        ]
        virtual = [
            VirtualStage(index=0, pp_rank=0, vpp_rank=0, decoder_start=0, decoder_end=1),
            VirtualStage(index=1, pp_rank=1, vpp_rank=0, decoder_start=1, decoder_end=2, loss=True),
        ]
        _add_stage_modules(stages, virtual, model, workload, _coefficients(), [True, True], True)
        # No MTP anywhere, so pair and routing stay put even with include_mtp enabled.
        self.assertEqual([stage.pair for stage in stages], [5.0, 5.0])
        self.assertEqual([stage.routing for stage in stages], [0.0, 0.0])
        self.assertEqual(stages[0].linear, 100.0)
        self.assertGreater(stages[1].linear, 100.0)
        self.assertNotIn("stage_mtp_pair", stages[1].metadata)

    def test_mtp_block_is_ignored_when_accounting_excludes_it(self) -> None:
        model = {"hidden_size": 4, "num_layers": 1, "vocab_size_in_config_file": 8}
        workload = {"accounting": {"include_output_logits": False, "include_mtp": False}}
        stages = [StageCost(name="stage_0", fixed=0.0, linear=100.0, pair=5.0, routing=0.0)]
        virtual = [VirtualStage(
            index=0, pp_rank=0, vpp_rank=0, decoder_start=0, decoder_end=1,
            loss=True, mtp_layers=2,
        )]
        _add_stage_modules(stages, virtual, model, workload, _coefficients(), [True], True)
        self.assertEqual((stages[0].linear, stages[0].pair, stages[0].routing), (100.0, 5.0, 0.0))

    def test_mtp_block_follows_the_last_decoder_layer_type(self) -> None:
        model = {"hidden_size": 1, "num_layers": 1, "vocab_size_in_config_file": 8}
        workload = {"accounting": {"include_mtp": True}}
        coefficients = _coefficients()
        for pattern, expected_linear in (([True], 21.0), ([False], 11.0)):
            stages = [StageCost(name="stage_0", fixed=0.0, linear=0.0, pair=0.0, routing=0.0)]
            virtual = [VirtualStage(
                index=0, pp_rank=0, vpp_rank=0, decoder_start=0, decoder_end=1, mtp_layers=1,
            )]
            _add_stage_modules(stages, virtual, model, workload, coefficients, pattern, True)
            self.assertEqual(stages[0].linear, expected_linear + 12.0)
            self.assertEqual(stages[0].pair, coefficients.core_pair + coefficients.owner_pair)
            self.assertEqual(stages[0].routing, 7.0 if pattern[0] else 0.0)

    def test_moe_layer_freq_pattern_is_read_from_the_model_config(self) -> None:
        # The authoritative pattern lives inside the OmegaConf interpolation.
        pattern = _moe_pattern({
            "num_layers": 60, "num_experts": 160,
            "moe_layer_freq": '${moe_freq:"[0]*1+[1]*59"}',
        })
        self.assertEqual(pattern.index(True), 1)
        self.assertEqual(sum(pattern), 59)
        # An integer frequency means every f-th layer, not every layer.
        self.assertEqual(
            _moe_pattern({"num_layers": 6, "num_experts": 8, "moe_layer_freq": 3}),
            [True, False, False, True, False, False],
        )
        self.assertEqual(
            _moe_pattern({
                "num_layers": 4, "num_experts": 8, "moe_layer_freq": 1,
                "first_k_dense_replace": 2,
            }),
            [False, False, True, True],
        )
        self.assertEqual(_moe_pattern({"num_layers": 3, "num_experts": 0}), [False] * 3)

    def test_unreadable_moe_layer_freq_is_rejected(self) -> None:
        for model, message in (
            ({"num_layers": 4, "num_experts": 8}, "first_k_dense_replace"),
            ({"num_layers": 4, "num_experts": 8, "moe_layer_freq": "every other"}, "cannot read"),
            ({"num_layers": 4, "num_experts": 8, "moe_layer_freq": 0}, "positive integer"),
            ({"num_layers": 4, "num_experts": 8, "moe_layer_freq": [1, 1]}, "describes 2 layers"),
        ):
            with self.assertRaisesRegex(ConfigError, message):
                _moe_pattern(model)

    def test_framework_independent_predeclared_input(self) -> None:
        raw = {
            "training": {"phase": "pretrain", "sequence_length": 4096},
            "parallel": {"pipeline_parallel": 2},
            "workload_model": {
                "objective_unit": "flops",
                "accounting": {"coefficient_source": "predeclared"},
                "coefficient_overrides": {"stages": [
                    {"name": "stage_0", "linear": 1000, "pair": 1},
                    {"name": "stage_1", "linear": 1200, "pair": 1},
                ]},
            },
            "chunking": {
                "chunk_count": {"mode": "fixed", "value": 4},
                "constraints": {
                    "alignment": 1,
                    "min_chunk_tokens": {"mode": "explicit", "value": 1},
                    "max_chunk_tokens": {"mode": "disabled"},
                },
            },
        }
        from panpipe_solver.config import InputConfig
        problem = build_problem(InputConfig(ROOT / "in_memory.yaml", raw))
        self.assertEqual(len(problem.stages), 2)
        self.assertEqual(problem.metadata["coefficient_source"], "predeclared")
        self.assertEqual(problem.metadata["model_source"], None)
        self.assertNotIn("pipeline_decoder_boundaries", problem.metadata)


if __name__ == "__main__":
    unittest.main()
