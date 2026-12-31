# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for default loss accounting and DP+CP reporting."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


def load_loss_module(args):
    """Load the loss functions without the trainer's accelerator dependencies."""
    path = Path(__file__).resolve().parents[1] / "loongforge/engines/megatron/get_loss_func.py"
    spec = importlib.util.spec_from_file_location("loss_under_test", path)
    module = importlib.util.module_from_spec(spec)
    mpu = SimpleNamespace(
        get_data_parallel_group=lambda **kwargs: None,
        get_data_parallel_world_size=lambda **kwargs: 2,
    )
    imports = {
        "loongforge.engines.megatron": SimpleNamespace(get_args=lambda: args),
        "megatron.core": SimpleNamespace(mpu=mpu),
    }
    with patch.dict(sys.modules, imports):
        spec.loader.exec_module(module)
    return module


class TestMaskedLoss(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            context_parallel_size=2,
            legacy_reporting_loss_reduction=False,
            loss_reduction_all_gather=False,
            check_for_nan_in_loss_and_grad=False,
            variable_seq_lengths=False,
        )
        self.module = load_loss_module(self.args)
        reduce = patch.object(self.module.dist, "all_reduce", return_value=None)
        size = patch.object(self.module.dist, "get_world_size", return_value=1)
        self.reduce = reduce.start()
        self.addCleanup(reduce.stop)
        size.start()
        self.addCleanup(size.stop)

    def report(self, pairs, *, average=False, skip_empty=False):
        return self.module.reduce_loss_for_logging(
            torch.stack(pairs), group=None, average_per_microbatch=average, skip_empty=skip_empty
        )

    def test_empty_slice_has_zero_count_and_gradient(self):
        for legacy in (False, True):
            self.args.legacy_reporting_loss_reduction = legacy
            for mask, weight in (
                (torch.zeros(2), None),
                (torch.zeros(2), torch.ones(2)),
                (torch.ones(2), torch.zeros(2)),
            ):
                with self.subTest(legacy=legacy, mask=mask, weight=weight):
                    values = torch.tensor([2.0, 4.0], requires_grad=True)
                    loss, count, log = self.module.default_loss_func(mask, values, weight)
                    self.assertEqual(count.dtype, torch.int)
                    self.assertEqual(count.item(), 0)
                    self.assertEqual(log["lm loss"].tolist(), [0, 0])
                    loss.backward()
                    torch.testing.assert_close(values.grad, torch.zeros_like(values))

    def test_mixed_and_empty_reporting(self):
        values = torch.tensor([2.0, 4.0])
        active = self.module.default_loss_func(torch.ones(2), values)[2]["lm loss"]
        empty = self.module.default_loss_func(torch.zeros(2), values)[2]["lm loss"]
        self.assertEqual(self.report([active, empty]).item(), 3)
        self.assertEqual(self.report([active, empty], average=True).item(), 1.5)
        self.assertEqual(self.report([active, empty], average=True, skip_empty=True).item(), 3)
        for average in (False, True):
            for skip in (False, True):
                self.assertEqual(self.report([empty, empty], average=average, skip_empty=skip).item(), 0)
                self.assertEqual(self.report([active, active], average=average, skip_empty=skip).item(), 3)

    def test_empty_chunk_rank_still_reduces_with_peer(self):
        def add_peer(tensor, group):
            torch.testing.assert_close(tensor, torch.zeros(2))
            tensor.add_(torch.tensor([6.0, 2.0]))

        self.reduce.side_effect = add_peer
        self.assertEqual(self.report([torch.zeros(2)], skip_empty=True).item(), 3)
        self.reduce.assert_called_once()

    def test_fractional_weight_for_reporting(self):
        weights = torch.tensor([0.0, 0.25])
        for mask, weight in ((weights, None), (torch.ones_like(weights), weights)):
            values = torch.tensor([2.0, 4.0], requires_grad=True)
            loss, count, log = self.module.default_loss_func(mask, values, weight)
            self.assertEqual(count.dtype, torch.int)
            self.assertEqual(log["lm loss"].tolist(), [1.0, 0.25])
            for average in (False, True):
                self.assertEqual(self.report([log["lm loss"]], average=average).item(), 4)
            loss.backward()
            torch.testing.assert_close(values.grad, weights)

    def test_empty_slice_contributes_zero_before_weight_reduction(self):
        self.args.loss_reduction_all_gather = True

        def add_peer(count, group):
            self.assertEqual(count.item(), 0)
            count.add_(4)

        self.reduce.side_effect = add_peer
        loss, count, log = self.module.default_loss_func(torch.zeros(2), torch.ones(2), torch.ones(2))
        self.assertEqual(loss.item(), 0)
        self.assertEqual(count.item(), 2)
        self.assertEqual(log["lm loss"].tolist(), [0, 2])


if __name__ == "__main__":
    unittest.main()
