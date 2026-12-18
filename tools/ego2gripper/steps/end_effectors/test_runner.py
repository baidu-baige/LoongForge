# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np

from .runner import _nearest_source_indices, _resample_keypoints_2d


class PreparedFrameMappingTests(unittest.TestCase):
    def test_resamples_28fps_keypoints_to_prepared_target_timestamps(self):
        source = np.linspace(0, int(round(28 / 28 * 1e9)), 29, dtype=np.int64)
        target = np.linspace(source[0], source[-1], 31, dtype=np.int64)
        points = np.arange(29 * 21 * 2, dtype=float).reshape(29, 21, 2)
        mapped = _resample_keypoints_2d(points, source, target)

        self.assertEqual(mapped.shape, (31, 21, 2))
        np.testing.assert_allclose(mapped[0], points[0])
        np.testing.assert_allclose(mapped[-1], points[-1])
        indices = _nearest_source_indices(source, target)
        self.assertEqual(indices.shape, (31,))
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 28)


if __name__ == "__main__":
    unittest.main()
