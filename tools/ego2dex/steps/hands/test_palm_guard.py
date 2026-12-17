# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from .palm_guard import needs_reseed, improves, summarize


class PalmGuardTests(unittest.TestCase):
    def setUp(self):
        self.ref = np.tile(np.eye(3), (6, 2, 1, 1))
        self.pose = self.ref.copy()
        self.observed = np.ones((6, 2), dtype=bool)
        self.flip = Rotation.from_euler("x", 140, degrees=True).as_matrix()

    def stats(self):
        return summarize(self.pose, self.ref, self.observed)

    def test_majority_and_recovery(self):
        good = self.stats()
        self.pose[:3, 1] = self.flip
        self.assertFalse(needs_reseed(self.stats()))
        self.pose[3, 1] = self.flip
        bad = self.stats()
        self.assertTrue(needs_reseed(bad))
        self.assertTrue(improves(bad, good))
        self.assertFalse(improves(good, bad))
        self.assertAlmostEqual(bad["right"]["max_deg"], 140)

    def test_mask_and_missing_side(self):
        self.pose[:, 0] = self.flip
        self.observed[:, 1] = False
        self.assertFalse(needs_reseed(self.stats()))
        self.observed[:, 1] = True
        self.assertTrue(needs_reseed(self.stats()))
        self.observed[:4, 0] = False
        self.assertFalse(needs_reseed(self.stats()))

    def test_twist_around_normal_is_not_reversal(self):
        self.pose[:, 1] = Rotation.from_euler("y", 170, degrees=True).as_matrix()
        self.assertFalse(needs_reseed(self.stats()))

    def test_no_trade_between_hands(self):
        self.pose[:, 1] = self.flip
        bad = self.stats()
        self.pose[:, 1] = np.eye(3)
        self.pose[0, 0] = self.flip
        self.assertFalse(improves(bad, self.stats()))
