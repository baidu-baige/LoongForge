# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for shard scheduling."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_TOOL_DIR = Path(__file__).resolve().parent.parent
if str(_TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOL_DIR))

from steps.scheduling import allocate, estimate_dense_windows, shard_indices


class SchedulingTests(unittest.TestCase):
    def test_lpt_balances_deterministically(self):
        buckets = shard_indices([5, 4, 3, 2], 2, strategy="lpt")
        self.assertEqual(buckets, [[0, 3], [1, 2]])

    def test_roundrobin_keeps_order(self):
        self.assertEqual(shard_indices([1, 2, 3, 4], 2, strategy="roundrobin"), [[0, 2], [1, 3]])

    def test_contiguous_handles_remainder(self):
        self.assertEqual(shard_indices([1, 1, 1, 1, 1], 2, strategy="contiguous"), [[0, 1, 2], [3, 4]])

    def test_allocate_uses_cost_of_item(self):
        items = [{"cost": 2}, {"cost": 8}, {"cost": 5}]
        buckets = allocate(items, 2, lambda row: row["cost"])
        costs = [sum(row["cost"] for row in bucket) for bucket in buckets]
        self.assertEqual(max(costs) - min(costs), 1)

    def test_more_shards_than_jobs_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "--shards 3 exceeds the 2 jobs"):
            shard_indices([1, 1], 3)

    def test_dense_window_estimate(self):
        self.assertEqual(estimate_dense_windows(9.0, 4.0), 1.0)
        self.assertEqual(estimate_dense_windows(16.0, 4.0), 2.0)
        self.assertEqual(estimate_dense_windows(None, None), 1.0)
        self.assertEqual(estimate_dense_windows(30.0, 0.04), 1.0)


if __name__ == "__main__":
    unittest.main()
