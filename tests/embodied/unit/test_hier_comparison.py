# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from examples.embodied.hier_distill import compare_joint_episode as comparison
from examples.embodied.hier_distill.compare_joint_episode import evaluate, reset_arm, summarize
from examples.embodied.hier_distill.train_joint_episode import Episode, JointEpisodeTrainer
from examples.embodied.hier_distill.turn_loss import TurnPlan


class Planner(torch.nn.Module):
    def forward(self, input_ids, logits_to_keep, use_cache):
        x = input_ids[:, logits_to_keep].float()
        return SimpleNamespace(logits=torch.stack([x, -x], dim=-1))


class Actions(torch.nn.Module):
    def forward(self, batch):
        return batch.mean(), {}


class Decisions:
    def __getitem__(self, index):
        if index != 1:
            raise AssertionError("Masked decision must not be evaluated")
        return {"input_ids": torch.tensor([[0, 0]]), "labels": torch.tensor([[-100, 0]])}

    def supervised_indices(self):
        return [1]


class Validation(list):
    replay = torch.tensor([1., 2., 6., 4.])


class TestComparison(TestCase):
    def test_compare_restarts_each_mode_and_records_its_own_settings(self):
        pi, q = Actions(), Planner()
        pi.action_out_proj = torch.nn.Linear(1, 1, bias=False)
        q.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(1, 1, bias=False)})
        params = [pi.action_out_proj.weight, q.lora_B["default"].weight]
        trainer = SimpleNamespace(sys1=pi, sys2=q, optimizer=torch.optim.AdamW(params), get_batch=lambda i: i)
        episodes = [SimpleNamespace(episode_id=k) for k in ("a", "b")]
        steps, saved = [], []

        def train(index):
            steps.append((index, torch.initial_seed(), [p.item() for p in params]))
            with torch.no_grad():
                for param in params:
                    param.add_(1)
            return {"backward_mode": trainer.backward_mode, "grad_norm": [1., 1.]}

        def save(path, model, args, step):
            self.assertTrue(path.is_dir())
            self.assertEqual(model.backward_mode, args.backward_mode)
            saved.append((path.relative_to(out).as_posix(), args.sys1_mix, args.sys2_lr, step))

        trainer.train_episode = train
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            out = Path(tmp) / "run"
            cli = ["compare", "--manifest", "manifest.json", "--output-dir", str(out),
                   "--sys1-checkpoint", "pi", "--sys1-tokenizer", "tok", "--sys2-model", "q",
                   "--backward-mode", "separate", "joint", "--arms", "turn", "recovery",
                   "--epochs", "2", "--max-steps", "3", "--sys2-lr", "1e-5", "--sys1-mix", ".5", ".3", ".2"]
            with patch("sys.argv", cli), patch.object(comparison, "JointEpisodes", return_value=episodes), \
                    patch.object(comparison, "build_trainer", return_value=trainer), \
                    patch.object(comparison, "evaluate", return_value={"val": {"ce": 1.}}), \
                    patch.object(comparison, "save_weights", side_effect=save):
                comparison.main()
            rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
        self.assertEqual(len(steps), 12)
        self.assertEqual(steps, steps[:3] * 4)
        self.assertEqual(saved, [(f"{mode}/{arm}", mix, 1e-5, 3)
                                 for arm, mix in (("turn", None), ("recovery", (0.5, 0.3, 0.2)))
                                 for mode in ("separate", "joint")])
        self.assertEqual(rows[0]["tag"], "init")
        self.assertEqual([(r["tag"], r["backward_mode"], r.get("step")) for r in rows[1:]],
                         [(arm, mode, step) for arm in ("turn", "recovery")
                          for mode in ("separate", "joint") for step in (1, 2, 3, None)])

    def test_duplicate_mode_rejected_before_loading_data(self):
        cli = ["compare", "--manifest", "manifest.json", "--output-dir", "unused",
               "--sys1-checkpoint", "pi", "--sys1-tokenizer", "tok", "--sys2-model", "q",
               "--backward-mode", "joint", "joint"]
        with patch("sys.argv", cli), patch.object(comparison, "JointEpisodes") as dataset:
            with self.assertRaises(SystemExit) as exc:
                comparison.main()
            self.assertEqual(exc.exception.code, 2)
            dataset.assert_not_called()

    def test_handoff_only_episode_fails_before_training_any_arm(self):
        def episodes(*args, **kwargs):
            if kwargs.get("mix") == (0.7, 0.2, 0.0):
                raise ValueError("No positively weighted action group")
            return []

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            cli = ["compare", "--manifest", "manifest.json", "--output-dir", str(out),
                   "--sys1-checkpoint", "pi", "--sys1-tokenizer", "tok", "--sys2-model", "q"]
            with patch("sys.argv", cli), patch.object(comparison, "JointEpisodes", side_effect=episodes), \
                    patch.object(comparison, "build_trainer") as build:
                with self.assertRaisesRegex(ValueError, "No positively weighted"):
                    comparison.main()
                build.assert_not_called()
            self.assertFalse(out.exists())

    def test_validation_uses_each_row_once_and_does_not_average_in_missing_groups(self):
        plan = TurnPlan((0., 1.), (((0, 1), .4), ((2,), .4), ((3,), .2)), ("normal", "normal", "recovery"))
        val = Validation([Episode("long", Decisions(), (0, 1, 2), plan)])
        val.append(Episode("short", Decisions(), (0,), TurnPlan((0., 1.), (((0,), 1.),), ("normal",))))
        trainer = JointEpisodeTrainer(None, Planner(), Actions().eval(), lambda x: x, torch.stack, None,
                                      0.5, 0.5, 2, torch.device("cpu"))
        result = evaluate(trainer, val)
        self.assertFalse(trainer.sys1.training)
        self.assertTrue(trainer.sys2.training)
        self.assertAlmostEqual(result["long"]["ce"], 0.69314718)
        self.assertEqual(result["long"]["normal"]["per_seed"], [3.] * 4)
        self.assertEqual(result["long"]["decisions"], 1)
        means = summarize(result)
        self.assertEqual(means["normal"], dict(fm=2., episodes=2))
        self.assertEqual(means["recovery"], dict(fm=4., episodes=1))
        self.assertEqual(means["handoff"], dict(fm=None, episodes=0))

    def test_reset_restores_weights_and_clears_adam_state(self):
        param = torch.nn.Parameter(torch.tensor([1.]))
        opt = torch.optim.AdamW([param])
        initial = [param.detach().clone()]
        values = []
        for _ in range(2):
            param.square().sum().backward()
            opt.step()
            values.append(param.item())
            self.assertTrue(opt.state)
            reset_arm(opt, [param], initial)
            self.assertIsNone(param.grad)
            self.assertFalse(opt.state)
            self.assertEqual(param.item(), 1.)
        self.assertEqual(values[0], values[1])
