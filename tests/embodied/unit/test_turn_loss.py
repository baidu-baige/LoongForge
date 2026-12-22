# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch
import torch.nn.functional as F

from examples.embodied.hier_distill.prepare_pi05_replay_manifest import quantiles
from examples.embodied.hier_distill.train_joint_episode import Episode, JointEpisodeTrainer, JointEpisodes
from examples.embodied.hier_distill.turn_loss import TurnPlan, read_credits
from loongforge.embodied.data.datasets.robodojo_replay import MANIFEST_FORMAT


class Qwen(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor(0.2))

    def forward(self, input_ids, logits_to_keep, use_cache):
        score = self.theta * input_ids[:, logits_to_keep].float()
        return SimpleNamespace(logits=torch.stack((score, torch.zeros_like(score)), dim=-1))


class Pi(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor(0.3))

    def forward(self, batch):
        return (batch - self.theta).square().mean(), {}


class TurnGradientTest(TestCase):
    def run_case(self, size, plan, mode="separate"):
        decisions = [([-100, 0], [1, 2]), ([-100, 1, 0, 1], [2, 3, 4, 5])]
        episode = Episode("episode", decisions, (0, 1, 2, 3), plan)
        q, pi = Qwen(), Pi()
        replay = torch.tensor([0.2, 0.35, 0.4, 0.55])[:, None, None].expand(-1, 10, 14)
        opt = torch.optim.SGD([{"params": q.parameters()}, {"params": pi.parameters()}], lr=0.01)
        steps = []
        opt.register_step_post_hook(lambda *_: steps.append(1))
        trainer = JointEpisodeTrainer(
            SimpleNamespace(replay=replay), q, pi,
            lambda x: {"labels": torch.tensor([x[0]]), "input_ids": torch.tensor([x[1]])},
            torch.stack, opt, 0.3, 0.7, size, torch.device("cpu"), backward_mode=mode,
        )
        # Reference expression materializes every token and action element at once.
        logits = q.theta * torch.arange(1, 5)
        ce = F.cross_entropy(torch.stack((logits, torch.zeros_like(logits)), -1),
                             torch.tensor([0, 1, 0, 1]), reduction="none")
        fm = (replay - pi.theta).square()
        l2 = plan.decisions[0] * ce[0] + plan.decisions[1] * ce[1:].mean()
        l1 = sum(w * fm[list(group)].mean() for group, w in plan.actions)
        total = 0.3 * l2 + 0.7 * l1
        grads = torch.autograd.grad(total, [q.theta, pi.theta])
        result = trainer.train_episode(episode)
        self.assertEqual(steps, [1])
        for key, ref in (("sys1_loss", l1), ("sys2_loss", l2), ("episode_loss", total)):
            self.assertAlmostEqual(result[key], ref.item(), places=6)
        for actual, ref in zip((q.theta.grad, pi.theta.grad), grads):
            torch.testing.assert_close(actual, ref)
        return result, grads

    def test_unequal_turns_and_tail_microbatch(self):
        plan = TurnPlan((0.5, 0.5), (((0,), 0.5), ((1, 2, 3), 0.5)))
        for mode in ("separate", "joint"):
            for size in (1, 2, 4):
                with self.subTest(mode=mode, size=size):
                    result, _ = self.run_case(size, plan, mode)
                    self.assertEqual(result["sys1_action_elements"], 560)
                    self.assertEqual(result["sys1_turns"], 2)

    def test_credit_changes_only_the_selected_branch(self):
        actions = (((0,), 0.25), ((1, 2, 3), 0.75))
        _, g = self.run_case(2, TurnPlan((0.5, 0.5), actions))
        result, h = self.run_case(2, TurnPlan((1.0, 0.0), actions))
        self.assertEqual(result["sys2_tokens"], 1)
        self.assertFalse(torch.allclose(g[0], h[0]))
        torch.testing.assert_close(g[1], h[1])

    def test_action_supervision_does_not_leak_into_qwen(self):
        weights = (0.5, 0.5)
        _, g = self.run_case(2, TurnPlan(weights, (((0,), 0.5), ((1, 2, 3), 0.5))))
        result, h = self.run_case(2, TurnPlan(weights, (((0,), 1.0),)))
        self.assertEqual(result["sys1_action_elements"], 140)
        torch.testing.assert_close(g[0], h[0])
        self.assertFalse(torch.allclose(g[1], h[1]))

    def test_quantile_collapse_falls_back_to_train_range(self):
        x = np.zeros((1000, 14), np.float32)
        x[-5:, 6] = 1.0
        x[:, 2] = np.arange(1000)
        q = quantiles([x])
        self.assertEqual(q["q99"][6], 1)
        self.assertEqual(q["q99"][0], 0)
        self.assertAlmostEqual(q["q99"][2], 989.01)


class TurnMappingTest(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        root = Path(d.name)
        ep = root / "episode_00001"
        rp = ep / "loopengine_replay"
        fr = ep / "fast_rua"
        rp.mkdir(parents=True)
        fr.mkdir()
        np.savez(rp / "replay.npz", executed=np.array([10, 4, 5, 10, 10]))
        self.report = ep / "conversion_report.json"
        self.links = [
            {"turn_idx": 1, "replay_span": [0, 2], "step_span": [0, 14]},
            {"turn_idx": 3, "replay_span": [2, 3], "step_span": [19, 24]},
            {"turn_idx": 4, "replay_span": [3, 5], "step_span": [24, 44], "decision_index": 3},
        ]
        self.write_report()
        rows = []
        for i, tool in enumerate(("vla_act", "move_eef", "vla_act", "vla_act")):
            rows.append(json.dumps({"id": f"t{i}", "meta": {"turn_index": i},
                                    "messages": [{"tool_calls": [{"function": {"name": tool}}]}]}))
        (fr / "decisions.jsonl").write_text("\n".join(rows))
        entry = {"episode": ep.name, "path": str((rp / "replay.npz").relative_to(root)), "split": "train"}
        stats = {k: {"q01": [0] * 14, "q99": [1] * 14} for k in ("action", "observation.state")}
        self.manifest = root / "manifest.json"
        self.manifest.write_text(json.dumps({"format": MANIFEST_FORMAT, "stats": stats, "episodes": [entry]}))
        self.weights = root / "weights.json"

    def write_report(self):
        self.report.write_text(json.dumps({"sys2_rows": 4, "sys1_rows": 5, "handoffs": self.links}))

    def test_raw_rows_not_compacted_positions(self):
        plan = JointEpisodes(self.manifest, reduction="turn")[0].plan
        self.assertEqual(plan.decisions, (0.25,) * 4)
        self.assertEqual(plan.actions, (((0,), 0.5), ((1, 2), 0.5)))

    def test_sparse_credits(self):
        self.weights.write_text(json.dumps({"t0": {"sys1": 0}, "t1": {"sys2": 0.5}}))
        plan = JointEpisodes(self.manifest, reduction="turn", credits_path=self.weights)[0].plan
        self.assertEqual(plan.actions, (((1, 2), 1.0),))
        self.assertAlmostEqual(plan.decisions[1], 1 / 7)

    def test_reject_foreign_id_invalid_branch_and_empty_branch(self):
        for row in ({"other": {"sys1": 0.5}}, {"t1": {"sys1": 0}}, {"t2": {"sys1": 0.5}},
                    {"t0": {"sys1": 0}, "t3": {"sys1": 0}}):
            self.weights.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                JointEpisodes(self.manifest, reduction="turn", credits_path=self.weights)

    def test_reject_overlapping_spans(self):
        self.links[1]["replay_span"] = [1, 3]
        self.write_report()
        with self.assertRaisesRegex(ValueError, "Invalid handoff"):
            JointEpisodes(self.manifest, reduction="turn")

    def test_reject_invalid_weights(self):
        for w in (-1, 2, True, float("nan"), "0.2"):
            self.weights.write_text(json.dumps({"t0": {"sys2": w}}))
            with self.assertRaises(ValueError):
                read_credits(self.weights)
