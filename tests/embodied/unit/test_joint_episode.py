# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest import TestCase

import torch
import torch.nn.functional as F

from examples.embodied.hier_distill.train_joint_episode import Episode, JointEpisodeTrainer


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
    def test_microbatch_gradients_match_single_episode_objective(self):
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
            torch.stack, optimizer, 0.3, 0.7, 2, torch.device("cpu"),
        )
        result = trainer.train_episode(episode)
        self.assertEqual(steps, [1])
        self.assertEqual(result["sys2_tokens"], 4)
        self.assertEqual(result["sys1_action_elements"], 420)
        self.assertAlmostEqual(result["episode_loss"], expected.item(), places=6)
        for model, grad in zip((qwen, pi), gradients):
            torch.testing.assert_close(model.weight.grad, grad)
