# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise native Sys2 on CPU, with no pretrained assets or network calls."""

import json
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import torch

from examples.embodied.hier_distill.native import sys2


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(12, 4)
        self.proj = torch.nn.Linear(4, 12)

    def forward(self, input_ids, logits_to_keep, use_cache):
        return SimpleNamespace(logits=self.proj(self.emb(input_ids)[:, logits_to_keep]))


class NativeSys2Test(TestCase):
    def test_training_and_frozen_use_the_same_turn_average(self):
        ds = [
            dict(input_ids=torch.tensor([[1, 2, 3]]), labels=torch.tensor([[-100, -100, 3]])),
            dict(input_ids=torch.tensor([[5, 4, 2, 1, 0]]), labels=torch.tensor([[-100, 4, 2, 1, -100]])),
        ]
        model = Tiny()
        ref = deepcopy(model)
        args = (model, [(ds, 0), (ds, 1)], dict, torch.device("cpu"), 0.5)
        frozen = sys2.turn_loss(*args, train=False)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        measured = sys2.turn_loss(*args, train=True)
        self.assertEqual(frozen, measured)
        self.assertEqual(measured[1], 4)
        losses = [
            torch.nn.functional.cross_entropy(ref.proj(ref.emb(row["input_ids"]))[0, :-1], row["labels"][0, 1:])
            for row in ds
        ]
        objective = torch.stack(losses).mean()
        self.assertAlmostEqual(measured[0], objective.item(), places=6)
        (objective * 0.5).backward()
        for p, q in zip(model.parameters(), ref.parameters()):
            torch.testing.assert_close(p.grad, q.grad)

    def test_offloaded_moments_match_adamw_across_buckets(self):
        model = Tiny()
        ref = deepcopy(model)
        staged = sys2.StagedAdamW(list(model.parameters()), 1e-4, max_elements=60)
        standard = torch.optim.AdamW(ref.parameters(), lr=1e-4, fused=False)
        for step in range(4):
            for i, (p, q) in enumerate(zip(model.parameters(), ref.parameters())):
                p.grad = q.grad = torch.randn_like(p) if i != step else None
            staged.step()
            standard.step()
            for p, q in zip(model.parameters(), ref.parameters()):
                torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_index_split_is_independent_of_paired_plan(self):
        with TemporaryDirectory() as d:
            index, split = Path(d) / "index.json", Path(d) / "split.json"
            index.write_text(json.dumps([{"output": "direct"}, {"output": "held_out"}]))
            ds = SimpleNamespace(supervised_indices=lambda: [0, 2, 3])

            def load(path):
                self.assertEqual(path, index.parent.resolve() / "direct/fast_rua/decisions.jsonl")
                return ds

            split.write_text(json.dumps({"train": [0], "val": [1]}))
            batches = list(sys2.stage1_batches(index, split, load, 2, 42, 0))
            self.assertEqual([len(p) for _, p in batches], [2, 1])
            self.assertEqual(sorted(j for _, pairs in batches for _, j in pairs), [0, 2, 3])
            split.write_text(json.dumps({"train": [0], "val": [0]}))
            with self.assertRaisesRegex(ValueError, "overlapping"):
                list(sys2.stage1_batches(index, split, load, 2, 42, 0))

    def test_paired_plan_checks_decision_mask(self):
        row = dict(episode=13, decisions="decisions.jsonl", supervised=[0, 2])
        ds = SimpleNamespace(supervised_indices=lambda: [0, 2])
        self.assertEqual(list(sys2.paired_batches([row], lambda _: ds)), [(13, [(ds, 0), (ds, 2)])])
        with self.assertRaisesRegex(ValueError, "Supervised"):
            list(sys2.paired_batches([dict(row, supervised=[0])], lambda _: ds))

    @skipUnless(find_spec("peft"), "PEFT required for adapter round-trip")
    def test_qwen_full_export_and_adapter_continuation(self):
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

        cfg = Qwen2_5_VLConfig(
            text_config=dict(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=64,
                rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[2, 1, 1]),
            ),
            vision_config=dict(
                hidden_size=32,
                out_hidden_size=32,
                intermediate_size=64,
                depth=1,
                num_heads=2,
                fullatt_block_indexes=[0],
            ),
        )
        with TemporaryDirectory() as d:
            root = Path(d)
            model = Qwen2_5_VLForConditionalGeneration(cfg)
            sys2.save_model(root, model, SimpleNamespace(save_pretrained=lambda _: None), False)
            args = SimpleNamespace(mode="joint", model=root / "model", adapter=None, lora_rank=None)
            cpu = torch.device("cpu")
            full = sys2.load_model(args, cpu)
            self.assertTrue(all(p.requires_grad and p.dtype == torch.float32 for p in full.parameters()))
            for original, restored in zip(model.parameters(), full.parameters(), strict=True):
                self.assertTrue(torch.equal(original.float(), restored))
            args.lora_rank = 4
            lora = sys2.load_model(args, cpu)
            row = dict(input_ids=torch.tensor([[1, 2, 3]]), labels=torch.tensor([[-100, -100, 3]]))
            base = [(p, p.detach().clone()) for p in lora.parameters() if not p.requires_grad]
            opt = torch.optim.AdamW([p for p in lora.parameters() if p.requires_grad], lr=1e-4)
            sys2.turn_loss(lora, [([row], 0)], dict, cpu, 0.5, True)
            opt.step()
            self.assertTrue(all(torch.equal(p, v) and p.grad is None for p, v in base))
            sys2.save_model(root, lora, None, True)
            args.adapter, args.lora_rank = root / "adapter", None
            loaded = sys2.load_model(args, cpu)
            trained = [k for k, p in loaded.named_parameters() if p.requires_grad]
            self.assertTrue(trained and all("lora_" in k for k in trained))
            args.mode = "frozen"
            frozen = sys2.load_model(args, cpu)
            self.assertFalse(any(p.requires_grad for p in frozen.parameters()))
