# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

import numpy as np

from .solver_performance import frame_blocks, reuse_physical_check, with_frame_workers


class SharpaSolverPerformanceTest(unittest.TestCase):
    def test_ordered_blocks_cover_all_frames_and_midpoints(self):
        def collect(q, midpoint, start, end):
            frames = q.ravel()
            if midpoint:
                frames = np.column_stack((frames, frames)).ravel()[:-1]
            return frames[start:end]

        @with_frame_workers
        def evaluate(q):
            return [np.concatenate(frame_blocks(collect, q, mid)) for mid in (False, True)]

        q = np.arange(87)[:, None]
        with patch.dict("os.environ", {"EGO2ROBOT_SHARPA_FRAME_WORKERS": "1"}):
            serial = evaluate(q)
        with patch.dict("os.environ", {"EGO2ROBOT_SHARPA_FRAME_WORKERS": "2"}):
            parallel = evaluate(q)
        self.assertEqual([len(x) for x in parallel], [87, 173])
        for a, b in zip(serial, parallel):
            np.testing.assert_array_equal(a, b)

    def test_physical_result_reused_only_for_identical_parameters(self):
        calls = []

        @reuse_physical_check
        def check(values, label):
            calls.append(label)
            return values[0] == 1

        values = np.array([0])
        self.assertFalse(check(values, "initial"))
        self.assertFalse(check(values, "repeat"))
        values[0] = 1
        self.assertTrue(check(values, "changed"))
        self.assertEqual(calls, ["initial", "changed"])
