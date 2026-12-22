# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import json
import math
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from examples.embodied.hier_distill.preference import dpo_loss, paired_samples, read_preferences, state_sha256
from examples.embodied.hier_distill.prepare_recovery import candidates
from examples.embodied.hier_distill.source_loss import DEFAULT_MIX, add_sources, mix_groups
from examples.embodied.hier_distill.train_joint_episode import Episode, JointEpisodeTrainer
from examples.embodied.hier_distill.turn_loss import TurnPlan


def trajectory():
    trace, steps, links = [], [], []
    parts = [("vla_act", 10, "chunk_budget"), ("move_eef", 8, "reached"), ("locate", 0, "ok"),
             ("move_eef", 15, "reached"), ("vla_act", 20, "success")]
    for i, (tool, n, outcome) in enumerate(parts):
        a = len(steps)
        for j in range(n):
            steps.append(dict(source=tool, step_idx=len(steps), turn_idx=i, rpc_chunk_id=j//10,
                              instruction="task" if tool == "vla_act" else "privileged note"))
        span = [a, a+n]
        trace.append(dict(tool=tool, turn_idx=i, sys1_span=span, score_before=0, score_after=int(i == 4),
                          result=dict(outcome=outcome, executed_steps=n)))
        if tool == "vla_act":
            links.append(dict(turn_idx=i, step_span=span, replay_span=[0, 1] if i == 0 else [1, 3]))
    return trace, steps, dict(handoffs=links)


class SourceTest(TestCase):
    def test_evidence_and_anchors(self):
        events, audit = candidates(*trajectory())
        self.assertEqual(audit["short_prefix_steps"], 3)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["anchors"], [13, 23])
        self.assertEqual(events[0]["prompt"], "task")
        self.assertEqual(events[0]["handoff"], 1)
        self.assertEqual(events[0]["evidence"], "continuation_progress")

    def test_invalid_takeovers(self):
        for change in ("partial", "regression", "changed_prompt", "short_rpc", "no_progress"):
            t, s, r = trajectory()
            if change == "partial":
                t[1]["result"]["outcome"] = "partial_arrival"
            if change == "regression":
                t[3]["score_before"] = 1
            if change == "changed_prompt":
                s[33]["instruction"] = "new"
            if change == "short_rpc":
                s[42]["rpc_chunk_id"] = 1
            if change == "no_progress":
                t[-1]["result"]["outcome"] = "chunk_budget"
                t[-1]["score_after"] = 0
            with self.subTest(change=change):
                self.assertFalse(candidates(t, s, r)[0])

    def test_unknown_predecessor_or_intervening_tool(self):
        t, s, r = trajectory()
        t[0]["result"]["outcome"] = "policy_error"
        self.assertFalse(candidates(t, s, r)[0])
        t, s, r = trajectory()
        t[2]["tool"] = "give_up"
        self.assertFalse(candidates(t, s, r)[0])

    def test_misaligned_steps_rejected(self):
        t, s, r = trajectory()
        s[15]["source"] = "vla_act"
        with self.assertRaises(ValueError):
            candidates(t, s, r)

    def test_direct_recovery(self):
        t, s, r = trajectory()
        t[3]["score_after"] = 0.5
        events, _ = candidates(t[:-1], s[:33], dict(handoffs=r["handoffs"][:1]))
        self.assertEqual(events[0]["anchors"], [13, 23])
        self.assertIsNone(events[0]["handoff"])

    def test_buckets_and_masses(self):
        b = {"normal": [((0,), 0.4), ((1, 2), 0.6)], "recovery": [((3, 4), 1.)]}
        groups, kinds = mix_groups(b, DEFAULT_MIX)
        self.assertEqual(kinds, ("normal", "normal", "recovery"))
        self.assertAlmostEqual(sum(w for _, w in groups), 1)
        self.assertAlmostEqual(groups[0][1], 0.4*7/9)
        self.assertAlmostEqual(groups[-1][1], 2/9)
        self.assertEqual(mix_groups(b, (1., 0., 0.))[1], ("normal", "normal"))
        for mix in ((1, 2), (0, 1, 0), (1, -1, 0), (1, float("inf"), 0), (1, 0, math.nan)):
            with self.assertRaises(ValueError):
                mix_groups(b, mix)

    def test_no_double_count(self):
        events, _ = candidates(*trajectory())
        with TemporaryDirectory() as d:
            shard = Path(d) / "loopengine_replay/replay.npz"
            shard.parent.mkdir()
            np.savez(shard, prompt=["task"]*3)
            (Path(d) / "conversion_report.json").write_text(json.dumps(trajectory()[2]))
            meta = dict(format="joint14-recovery-v1", events=events, recovery=2, handoff=1)
            path = shard.with_name("recovery.json")
            path.write_text(json.dumps(meta))
            np.savez(shard.with_name("recovery.npz"), anchor=[13, 23], prompt=["task"]*2, executed=[10, 10])
            plan = TurnPlan((1.,), (((0,), 0.5), ((1, 2), 0.5)))
            replay = [(shard, i) for i in range(3)]
            p = add_sources(plan, replay, (0, 1, 2), shard, DEFAULT_MIX)
            self.assertEqual(p.kinds, ("normal", "normal", "recovery", "handoff"))
            self.assertEqual([g for g, _ in p.actions], [(0,), (2,), (3, 4), (1,)])
            self.assertEqual(len(replay), 5)
            np.testing.assert_allclose([w for _, w in p.actions], [0.35, 0.35, 0.2, 0.1])
            # A valid row from the same call can still be the wrong RPC.
            events[0]["handoff"] = 2
            path.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                add_sources(plan, replay, (0, 1, 2), shard, DEFAULT_MIX)
            events[0]["handoff"] = 5
            path.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                add_sources(plan, replay, (0, 1, 2), shard, DEFAULT_MIX)


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor(0.2))
        self.enabled = True

    @contextmanager
    def disable_adapter(self):
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = True

    def forward(self, input_ids, logits_to_keep, use_cache):
        x = input_ids[:, logits_to_keep].float() * (self.theta if self.enabled else 0.)
        return SimpleNamespace(logits=torch.stack([x, torch.zeros_like(x)], dim=-1))


class Flow(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor(0.3))

    def forward(self, batch):
        return (self.theta - batch).square().mean(), {}


class PreferenceTest(TestCase):
    def setUp(self):
        self.good = dict(name="act", arguments={"k": 0})
        self.bad = dict(name="act", arguments={"k": 1})
        self.row = dict(id="d", tools=[dict(function=dict(name="act"))], images=[],
                        messages=[dict(role="user", content="go"),
                                  dict(role="assistant", content="", tool_calls=[dict(function=self.good)])])

    def test_pair_validation(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "pairs.jsonl"
            ep = Episode("train", SimpleNamespace(rows=[self.row], root=root), (0,))
            item = dict(id="d", state_sha256=state_sha256(self.row, root), chosen=self.good, rejected=self.bad)
            path.write_text(json.dumps(item))
            self.assertEqual(read_preferences(path, [ep]), {"train": [(0, self.bad)]})
            for changes in ({"id": "val"}, {"state_sha256": "stale"}, {"chosen": self.bad},
                            {"rejected": self.good}, {"rejected": dict(name="other", arguments={})}):
                path.write_text(json.dumps(dict(item, **changes)))
                with self.assertRaises(ValueError):
                    read_preferences(path, [ep])
            path.write_text((json.dumps(item) + "\n")*2)
            with self.assertRaises(ValueError):
                read_preferences(path, [ep])

    def test_exact_shared_context(self):
        a, b = paired_samples((self.row, [object()]), self.bad)
        self.assertIs(a[1], b[1])
        self.assertEqual(a[0]["messages"][:-1], b[0]["messages"][:-1])
        self.assertEqual(self.row["messages"][-1]["tool_calls"][0]["function"], self.good)
        self.assertEqual(b[0]["messages"][-1]["tool_calls"][0]["function"], self.bad)

    def test_dpo_reference_and_sign(self):
        policy = torch.tensor(0., requires_grad=True)
        ref = torch.tensor(0., requires_grad=True)
        loss = dpo_loss(policy, ref, 0.2)
        loss.backward()
        self.assertAlmostEqual(loss.item(), math.log(2))
        self.assertAlmostEqual(policy.grad.item(), -0.1)
        self.assertIsNone(ref.grad)

    def run_step(self, enabled, mix=DEFAULT_MIX, mode="separate"):
        q, pi = Policy(), Flow()
        replay = torch.tensor([0.2, 0.3, 0.4, 0.55, 0.65])
        plan = TurnPlan((1.,), tuple(zip(((0, 1, 2), (3,), (4,)), mix)), ("normal", "recovery", "handoff"))
        episode = Episode("train", [(self.row, [])], (0, 1, 2, 4), plan)
        opt = torch.optim.SGD([{"params": q.parameters()}, {"params": pi.parameters()}], lr=0.01)

        def make(sample):
            label = sample[0]["messages"][-1]["tool_calls"][0]["function"]["arguments"]["k"]
            return {"input_ids": torch.tensor([[1, label]]), "labels": torch.tensor([[-100, label]])}

        trainer = JointEpisodeTrainer(SimpleNamespace(replay=replay), q, pi, make, torch.stack, opt,
                                      0.5, 0.5, 2, torch.device("cpu"),
                                      {"train": [(0, self.bad)]} if enabled else {}, 0.3, 0.2, backward_mode=mode)
        result = trainer.train_episode(episode)
        self.assertTrue(q.training and q.enabled)
        self.assertEqual(result["preference_pairs"], int(enabled))
        self.assertEqual([result[k + "_rows"] for k in plan.kinds], [3, 1, 1])
        self.assertAlmostEqual(result["sys1_loss"], mix[0]*0.02/3 + mix[1]*0.25**2 + mix[2]*0.35**2)
        self.assertAlmostEqual(pi.theta.grad.item(), -0.25*mix[1] - 0.35*mix[2])
        return result, q.theta.grad.item(), pi.theta.grad.item()

    def test_only_target_branch_receives_gradient(self):
        base, q, p = self.run_step(False)
        pair, qp, pp = self.run_step(True)
        self.assertAlmostEqual(pair["preference_loss"], math.log1p(math.exp(-0.04)))
        self.assertAlmostEqual(pair["sys2_loss"] - base["sys2_loss"], 0.3*pair["preference_loss"])
        self.assertAlmostEqual(qp - q, -0.5*0.3*0.2/(1+math.exp(0.04)))
        self.assertEqual(p, pp)
        _, q2, p2 = self.run_step(False, (0.5, 0.3, 0.2))
        self.assertEqual(q, q2)
        self.assertNotAlmostEqual(p, p2)

    def test_joint_includes_preferences_and_all_action_sources(self):
        separate, q, p = self.run_step(True)
        joint, jq, jp = self.run_step(True, mode="joint")
        for key in ("episode_loss", "sys2_ce", "preference_loss", "sys1_loss", "handoff_loss", "recovery_loss"):
            self.assertAlmostEqual(separate[key], joint[key], places=6)
        self.assertAlmostEqual(q, jq, places=6)
        self.assertAlmostEqual(p, jp, places=6)
