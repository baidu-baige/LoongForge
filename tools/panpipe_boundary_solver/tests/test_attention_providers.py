# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from panpipe_solver.errors import ConfigError
from panpipe_solver.providers.attention import (
    AttentionTerms,
    register_attention_core,
    resolve_attention_terms,
)


class AttentionProviderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = {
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

    def test_mla_dense_without_indexer(self) -> None:
        terms, capabilities = resolve_attention_terms(
            self.model, {}, {}, {},
            {"attention": {"projection": "mla", "core": "dense", "indexer": "none"}},
        )
        self.assertGreater(terms.projection_linear, 0)
        self.assertGreater(terms.core_pair, 0)
        self.assertEqual(terms.index_projection, 0)
        self.assertEqual(capabilities, {"projection": "mla", "core": "dense", "indexer": "none"})

    def test_mla_sparse_with_indexer(self) -> None:
        terms, capabilities = resolve_attention_terms(
            self.model, {}, {}, {"moe_routing": {}},
            {"attention": {"projection": "mla", "core": "sparse_topk", "indexer": "dsa_indexer"}},
        )
        self.assertGreater(terms.sparse_linear, 0)
        self.assertGreater(terms.index_projection, 0)
        self.assertGreater(terms.owner_pair, 0)
        self.assertEqual(capabilities["core"], "sparse_topk")

    def test_head_based_sparse_core_does_not_require_latent_kv_rank(self) -> None:
        model = {key: value for key, value in self.model.items() if key not in {"q_lora_rank", "kv_lora_rank"}}
        terms, _ = resolve_attention_terms(
            model, {}, {}, {},
            {"attention": {"projection": "gqa", "core": "sparse_topk", "indexer": "none"}},
        )
        self.assertGreater(terms.sparse_linear, 0)

    def test_mha_and_gqa_are_selectable(self) -> None:
        mha, _ = resolve_attention_terms(
            self.model, {}, {}, {},
            {"attention": {"projection": "mha", "core": "dense", "indexer": "none"}},
        )
        gqa, _ = resolve_attention_terms(
            self.model, {}, {}, {},
            {"attention": {"projection": "gqa", "core": "dense", "indexer": "none"}},
        )
        self.assertGreater(mha.projection_linear, gqa.projection_linear)

    def test_unknown_provider_has_actionable_error(self) -> None:
        with self.assertRaisesRegex(ConfigError, "no core attention provider"):
            resolve_attention_terms(
                self.model, {}, {}, {},
                {"attention": {"projection": "mha", "core": "new_core", "indexer": "none"}},
            )

    def test_custom_core_provider_can_be_registered(self) -> None:
        register_attention_core("test_core", lambda _ctx: AttentionTerms(core_pair=7.0))
        terms, capabilities = resolve_attention_terms(
            self.model, {}, {}, {},
            {"attention": {"projection": "mha", "core": "test_core", "indexer": "none"}},
        )
        self.assertEqual(terms.core_pair, 7.0)
        self.assertEqual(capabilities["core"], "test_core")


if __name__ == "__main__":
    unittest.main()
