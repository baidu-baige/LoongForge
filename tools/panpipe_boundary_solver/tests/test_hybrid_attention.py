# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest
from pathlib import Path

from panpipe_solver.adapters.layer_types import derive_layer_types, derive_mtp_layer_type
from panpipe_solver.builder import build_static_problem
from panpipe_solver.config import InputConfig
from panpipe_solver.errors import ConfigError
from panpipe_solver.pipeline import build_problem
from panpipe_solver.providers.attention import resolve_attention_terms

ROOT = Path(__file__).resolve().parents[1]


def _resolve(model, spec, execution=None):
    terms, _ = resolve_attention_terms(model, {}, execution or {}, {}, {"attention": spec})
    return terms


class NewAttentionProviderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = {
            "hidden_size": 64, "num_attention_heads": 4, "num_query_groups": 2,
            "qk_head_dim": 8, "v_head_dim": 8, "q_lora_rank": 16, "kv_lora_rank": 8,
            "qk_pos_emb_head_dim": 0,
            "dsa_indexer_n_heads": 2, "dsa_indexer_head_dim": 4, "dsa_indexer_topk": 256,
            "o_groups": 2, "o_lora_rank": 8, "csa_window_size": 128,
            "linear_num_key_heads": 2, "linear_key_head_dim": 4,
            "linear_num_value_heads": 4, "linear_value_head_dim": 4, "linear_conv_kernel_dim": 4,
        }

    def test_gqa_includes_output_projection_and_optional_gate(self) -> None:
        plain = _resolve(self.model, {"projection": "gqa", "core": "dense", "indexer": "none"})
        # q 4*8 + k 2*8 + v 2*8 + o 4*8 = 96 per hidden unit.
        self.assertEqual(plain.projection_linear_forward, 2 * 64 * 96)
        gated = _resolve(
            self.model, {"projection": "gqa", "core": "dense", "indexer": "none", "output_gate": True}
        )
        self.assertEqual(gated.projection_linear_forward - plain.projection_linear_forward, 2 * 64 * 32)

    def test_mla_accepts_explicit_nope_but_not_a_missing_rope_key(self) -> None:
        spec = {"projection": "mla", "core": "dense", "indexer": "none"}
        self.assertGreater(_resolve(self.model, spec).projection_linear, 0)
        missing = {k: v for k, v in self.model.items() if k != "qk_pos_emb_head_dim"}
        with self.assertRaisesRegex(ConfigError, "qk_pos_emb_head_dim"):
            _resolve(missing, spec)

    def test_unknown_attention_option_is_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "unknown attention option"):
            _resolve(self.model, {"projection": "gqa", "core": "dense", "indexer": "none", "ratio": 4})

    def test_key_pool_divides_the_indexer_pair_term(self) -> None:
        spec = {"projection": "mla", "core": "sparse_topk", "indexer": "dsa_indexer"}
        plain = _resolve(self.model, spec)
        pooled = _resolve(self.model, {**spec, "key_pool": 4})
        self.assertEqual(plain.owner_pair, 2 * 2 * 4)
        self.assertEqual(pooled.owner_pair, plain.owner_pair / 4)
        self.assertEqual(pooled.index_backward, plain.index_backward / 4)
        self.assertGreater(pooled.index_projection, plain.index_projection)

    def test_csa_and_hca_scale_the_prefix_terms_by_the_compression_ratio(self) -> None:
        csa = _resolve(self.model, {
            "projection": "shared_kv_mqa", "core": "csa", "indexer": "csa_indexer", "compress_ratio": 4,
        })
        self.assertEqual(csa.owner_pair, 2 * 2 * 4 / 4)
        self.assertEqual(csa.core_pair, 0)
        # 128 padded heads, score + context over an 8-wide shared K=V entry.
        self.assertEqual(csa.sparse_linear_forward, 2 * 128 * 16 * (256 + 128))
        hca = _resolve(self.model, {
            "projection": "shared_kv_mqa", "core": "hca", "indexer": "none", "compress_ratio": 128,
        })
        self.assertEqual(hca.core_pair_forward, 2 * 128 * 16 / 128)
        self.assertEqual(hca.sparse_linear_forward, 2 * 128 * 16 * 128)
        self.assertEqual(hca.owner_pair, 0)
        with self.assertRaisesRegex(ConfigError, "compress_ratio"):
            _resolve(self.model, {"projection": "shared_kv_mqa", "core": "hca", "indexer": "none"})

    def test_sliding_window_and_linear_cores_have_no_prefix_term(self) -> None:
        swa = _resolve(self.model, {"projection": "shared_kv_mqa", "core": "swa", "indexer": "none"})
        self.assertEqual((swa.core_pair, swa.owner_pair), (0, 0))
        self.assertEqual(swa.sparse_linear_forward, 2 * 128 * 16 * 128)
        for projection in ("gated_deltanet", "kda"):
            terms = _resolve(
                self.model, {"projection": projection, "core": "linear_recurrent", "indexer": "none"},
                {"linear_attention": {"chunk_size": 64}},
            )
            self.assertEqual((terms.core_pair, terms.owner_pair), (0, 0))
            self.assertGreater(terms.projection_linear, 0)
            # 4 value heads * (3*4*4 + 64*(3*4 + 2*4)) * 2.
            self.assertEqual(terms.sparse_linear_forward, 2 * 4 * (48 + 64 * 20))

    def test_kda_low_rank_gate_is_cheaper_than_the_full_rank_gate(self) -> None:
        spec = {"projection": "kda", "core": "linear_recurrent", "indexer": "none"}
        full = _resolve(self.model, spec)
        low = _resolve(self.model, {**spec, "gate_rank": 2})
        self.assertLess(low.projection_linear, full.projection_linear)


class LayerTypeDerivationTest(unittest.TestCase):
    def test_deepseek_v4_compress_ratios(self) -> None:
        model = {"num_layers": 4, "csa_compress_ratios": [0, 4, 128, 4, 0]}
        self.assertEqual(derive_layer_types(model), ["swa", "csa", "hca", "csa"])
        self.assertEqual(derive_mtp_layer_type(model), "swa")
        with self.assertRaisesRegex(ConfigError, "csa_compress_ratios"):
            derive_layer_types({"num_layers": 4, "csa_compress_ratios": [0, 4]})

    def test_kimi_qwen_and_glm_patterns(self) -> None:
        self.assertEqual(
            derive_layer_types({"num_layers": 4, "kimi_kda_layers": [1, 2, 3]}),
            ["linear", "linear", "linear", "full"],
        )
        self.assertEqual(
            derive_layer_types({"num_layers": 8, "full_attention_interval": 4}),
            ["linear"] * 3 + ["full"] + ["linear"] * 3 + ["full"],
        )
        glm = {"num_layers": 8, "model_type": "glm5_next"}
        self.assertEqual(derive_layer_types(glm), (["linear"] * 3 + ["dsa"]) * 2)
        self.assertEqual(derive_mtp_layer_type(glm), "dsa")
        self.assertEqual(
            derive_layer_types({"num_layers": 2, "layer_types": ["linear_attention", "full_attention"]}),
            ["linear", "full"],
        )

    def test_homogeneous_models_have_no_layer_types(self) -> None:
        self.assertIsNone(derive_layer_types({"num_layers": 61, "model_type": "deepseek_v3"}))
        self.assertIsNone(derive_mtp_layer_type({"num_layers": 61}))


def _inline_config(architecture, **model_overrides) -> InputConfig:
    parameters = {
        "num_layers": 4, "hidden_size": 64, "ffn_hidden_size": 128,
        "num_attention_heads": 4, "num_query_groups": 2, "qk_head_dim": 8, "v_head_dim": 8,
        "linear_num_key_heads": 2, "linear_key_head_dim": 4, "linear_conv_kernel_dim": 4,
        "vocab_size_in_config_file": 256, "tensor_parallel_for_vocab": 1,
        "full_attention_interval": 2,
        **model_overrides,
    }
    raw = {
        "schema_version": "panpipe-boundary-input/v1",
        "model": {"loader": "inline", "parameters": parameters},
        "architecture": architecture,
        "training": {"phase": "pretrain", "sequence_length": 4096},
        "parallel": {
            "pipeline_parallel": 2,
            "pipeline_partition": {"mode": "explicit", "decoder_layer_boundaries": [0, 2, 4]},
        },
        "workload_model": {"accounting": {"coefficient_source": "static_graph"}},
        "chunking": {
            "chunk_count": {"mode": "fixed", "value": 4},
            "constraints": {
                "alignment": 1,
                "min_chunk_tokens": {"mode": "explicit", "value": 1},
                "max_chunk_tokens": {"mode": "disabled"},
            },
        },
        "solver": {}, "artifacts": {},
    }
    return InputConfig(ROOT / "in_memory.yaml", raw)


_HYBRID = {
    "layer_types": {
        "linear": {"projection": "gated_deltanet", "core": "linear_recurrent", "indexer": "none"},
        "full": {"projection": "gqa", "core": "dense", "indexer": "none", "output_gate": True},
    },
}


class HybridBuilderTest(unittest.TestCase):
    def test_layer_types_are_charged_per_layer(self) -> None:
        problem = build_static_problem(_inline_config(_HYBRID))
        # full_attention_interval 2: layers 1 and 3 are full, one per stage.
        for stage in problem.stages:
            self.assertEqual(stage.metadata["layer_types"], {"linear": 1, "full": 1})
        full = build_static_problem(_inline_config({"attention": _HYBRID["layer_types"]["full"]}, full_attention_interval=1))
        # Only the full layer carries a pair term, so each stage holds one layer's worth.
        self.assertEqual(problem.stages[0].pair, full.stages[0].pair / 2)
        self.assertEqual(set(problem.metadata["attention_capabilities"]), {"linear", "full"})
        self.assertEqual(set(problem.metadata["layer_terms"]), {"linear", "full"})

    def test_explicit_layer_pattern_overrides_the_adapter(self) -> None:
        architecture = {**_HYBRID, "layer_pattern": ["full", "full", "linear", "linear"]}
        problem = build_static_problem(_inline_config(architecture))
        self.assertEqual(problem.stages[0].metadata["layer_types"], {"full": 2})
        self.assertEqual(problem.stages[1].pair, 0)

    def test_mixed_model_without_layer_types_is_rejected(self) -> None:
        architecture = {"attention": _HYBRID["layer_types"]["full"]}
        with self.assertRaisesRegex(ConfigError, "declare architecture.layer_types"):
            build_static_problem(_inline_config(architecture))

    def test_inconsistent_hybrid_declarations_are_rejected(self) -> None:
        for architecture, message in (
            ({**_HYBRID, "layer_pattern": ["full", "linear", "swa", "full"]}, "'swa' has no entry"),
            ({**_HYBRID, "layer_pattern": ["full"]}, "has 1 entries"),
            ({**_HYBRID, "attention": {"projection": "gqa"}}, "not both"),
            ({"layer_pattern": ["full"] * 4}, "require architecture.layer_types"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ConfigError, message):
                build_static_problem(_inline_config(architecture))

    def test_compress_ratio_must_match_the_model(self) -> None:
        swa = {"projection": "gqa", "core": "dense", "indexer": "none"}
        architecture = {"layer_types": {
            "swa": swa, "csa": {**swa, "compress_ratio": 4}, "hca": {**swa, "compress_ratio": 64},
        }}
        with self.assertRaisesRegex(ConfigError, "csa_compress_ratio 128"):
            build_static_problem(_inline_config(architecture, csa_compress_ratios=[0, 4, 128, 4, 0]))

    def test_example_configs_build(self) -> None:
        for name, kinds in (
            ("deepseek_v4_flash_tp8pp4_n8_1m.yaml", {"swa", "csa", "hca"}),
            ("qwen3_6_35b_a3b_tp2pp4_n8_256k.yaml", {"linear", "full"}),
            ("kimi_k3_tp8pp8_n8_512k.yaml", {"linear", "full"}),
            ("glm5_3_flash_tp8pp5_n8_1m.yaml", {"linear", "dsa"}),
        ):
            with self.subTest(name=name):
                problem = build_problem(ROOT / "examples" / name)
                seen = set().union(*(stage.metadata["layer_types"] for stage in problem.stages))
                self.assertEqual(seen, kinds)
                # Only indexer layers feed the TP skew term.
                for stage in problem.stages:
                    self.assertEqual(stage.length_square > 0, stage.metadata["indexer_layers"] > 0)


if __name__ == "__main__":
    unittest.main()
