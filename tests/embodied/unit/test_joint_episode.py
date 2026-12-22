# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
import torch.nn.functional as F

from examples.embodied.hier_distill.train_joint_episode import Episode, JointEpisodeTrainer, load_sys2_adapter


class Sys2(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.2))

    def forward(self, input_ids, logits_to_keep, use_cache):
        scores = input_ids[:, logits_to_keep].float() * self.weight
        return SimpleNamespace(logits=torch.stack([scores, torch.zeros_like(scores)], dim=-1))


class Sys1(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.3))

    def forward(self, batch):
        return (batch - self.weight).square().mean(), {}


class JointLossTest(TestCase):
    def test_adapter_cannot_overwrite_the_frozen_reference(self):
        from safetensors.torch import save_file

        qwen = SimpleNamespace(peft_config={"default": SimpleNamespace(r=8, lora_alpha=16)})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "adapter_config.json"
            config.write_text(json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 16}))
            with self.assertRaisesRegex(ValueError, "rank and scaling"):
                load_sys2_adapter(qwen, root)
            config.write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}))
            save_file({"base_model.model.bias": torch.zeros(1)}, root / "adapter_model.safetensors")
            with self.assertRaisesRegex(ValueError, "only LoRA"):
                load_sys2_adapter(qwen, root)

    def test_microbatch_gradients_match_single_episode_objective(self):
        self.check_episode({}, "separate", 4)
        self.check_episode({"backward_mode": "joint"}, "joint", 1)

    def check_episode(self, kwargs, mode, calls):
        qwen, pi = Sys2(), Sys1()
        # The two decisions have 1 and 3 effective labels; the action tail microbatch has size 1.
        episode = Episode("episode", [([-100, -100, 0], [1, 2, 3]), ([-100, 1, 0, 1], [2, 3, 4, 5])], (0, 1, 2))
        replay = torch.tensor([0.1, 0.3, 0.4])
        dataset = SimpleNamespace(replay=replay)
        optimizer = torch.optim.SGD([{"params": qwen.parameters()}, {"params": pi.parameters()}], lr=0.1)
        steps = []
        optimizer.register_step_post_hook(lambda *_: steps.append(1))

        inputs = torch.tensor([2, 2, 3, 4]) * qwen.weight
        token_loss = F.cross_entropy(torch.stack([inputs, torch.zeros_like(inputs)], dim=-1), torch.tensor([0, 1, 0, 1]))
        action_loss = (replay - pi.weight).square().mean()
        expected = 0.3 * token_loss + 0.7 * action_loss
        gradients = torch.autograd.grad(expected, [qwen.weight, pi.weight])

        trainer = JointEpisodeTrainer(
            dataset, qwen, pi,
            lambda sample: {"labels": torch.tensor([sample[0]]), "input_ids": torch.tensor([sample[1]])},
            torch.stack, optimizer, 0.3, 0.7, 2, torch.device("cpu"), **kwargs,
        )
        with patch.object(torch.autograd, "backward", wraps=torch.autograd.backward) as backward:
            result = trainer.train_episode(episode)
        self.assertEqual(result["backward_mode"], mode)
        self.assertEqual(backward.call_count, calls)
        self.assertEqual(steps, [1])
        self.assertEqual(result["sys2_tokens"], 4)
        self.assertEqual(result["sys1_action_elements"], 420)
        self.assertAlmostEqual(result["episode_loss"], expected.item(), places=6)
        for model, grad in zip((qwen, pi), gradients):
            torch.testing.assert_close(model.weight.grad, grad)

    def test_joint_recomputation_preserves_flow_noise_and_next_random_draw(self):
        class NoisyPolicy(Sys1):
            def forward(self, batch):
                noise = torch.randn_like(batch.actions)
                self.draws.append(noise)
                return super().forward(batch.actions + noise)

        def run(mode):
            torch.manual_seed(23)
            qwen, pi = Sys2(), NoisyPolicy()
            pi.draws = []
            episode = Episode("test", [([-100, 0], [1, 2])], (0, 1, 2))
            opt = torch.optim.SGD([{"params": qwen.parameters()}, {"params": pi.parameters()}], lr=0.1)

            class Batch:
                def to(self, device):
                    self.actions = self.actions.to(device)
                    return self

            def prepare(rows):
                batch = Batch()
                batch.actions = torch.stack(rows)
                return batch

            trainer = JointEpisodeTrainer(
                SimpleNamespace(replay=torch.arange(3).float()), qwen, pi,
                lambda x: {"labels": torch.tensor([x[0]]), "input_ids": torch.tensor([x[1]])},
                prepare, opt, 0.5, 0.5, 2, torch.device("cpu"), backward_mode=mode,
            )
            metrics = trainer.train_episode(episode)
            return pi.draws, (pi.weight, qwen.weight, metrics["sys1_loss"], torch.rand(1))

        with torch.random.fork_rng(devices=[]):
            draws, expected = run("separate")
            replay, actual = run("joint")
        self.assertEqual(len(draws), 2)
        torch.testing.assert_close(replay, draws + draws[::-1])
        torch.testing.assert_close(actual, expected)
