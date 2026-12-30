# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise native action data, masking and checkpoint checks without JAX."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from examples.embodied.hier_distill.native import sys1


class FakePolicy:
    @staticmethod
    def _input_transform(obs):
        actions = obs["actions"] - obs["state"]
        return dict(obs, actions=np.pad(actions, ((0, 0), (0, 18))))

    @staticmethod
    def _output_transform(obs):
        return {"actions": obs["actions"][:, :14] + obs["state"]}


class NativeSys1Test(TestCase):
    def test_stage2_restores_sampling_order_and_skips_recovery(self):
        entries = [
            dict(episode=8, normal=[{"stage2_order": 2}], recovery=[{}]),
            dict(episode=7, normal=[{"stage2_order": 0}, {"stage2_order": 1}], recovery=[]),
        ]
        batches = list(sys1.stage2_batches(entries, 2))
        self.assertEqual([b["episode"] for b in batches], [(7, 7), (8,)])
        self.assertFalse(any(b["recovery"] for b in batches))
        entries[0]["normal"][0]["stage2_order"] = 1
        with self.assertRaises(ValueError):
            list(sys1.stage2_batches(entries, 2))

    def test_short_correction_masks_padding_without_borrowing_next_call(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "recovery.npz"
            actions = np.full((4, 10, 14), 999, dtype=np.float32)
            actions[1] = 1
            actions[2, :3] = 7
            np.savez(
                path,
                actions=actions,
                state=np.full((4, 14), 0.25, np.float32),
                prompt=np.repeat("pick up", 4),
                anchor=[0, 10, 20, 23],
                executed=[10, 10, 3, 10],
                **{cam: np.full((4, 2, 3, 3), i, dtype=np.uint8) for i, cam in enumerate(sys1.IMAGE_KEYS)},
            )
            row = dict(path=str(path), k=1, n=13, start=10, chunks=2, prompt="pick up")
            entry = dict(episode=22, normal=[], recovery=[row])
            samples = sys1.load_episode(entry, FakePolicy(), lambda obs, *_: obs)
            ((src, n, data),) = samples
            self.assertEqual((src, n, data["instruction"]), (1, 13, "pick up"))
            self.assertEqual([data["images"][c][0, 0, 0] for c in sys1.CAMERAS], [0, 1, 2])
            y = FakePolicy._output_transform(data)["actions"]
            self.assertTrue(np.all(y[:10] == 1) and np.all(y[10:] == 7))
            mask, scale = sys1.masks(samples, sys1.weights([0, 1], [0.7, 0.2]), 8)
            self.assertAlmostEqual(float(mask.sum()), 1.0)
            self.assertFalse(mask[0, 13:].any() or mask[1:].any())
            np.testing.assert_array_equal(scale, [1] + [0] * 7)
            for change in ({"n": 14}, {"start": 11}, {"prompt": "other"}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    sys1.load_episode(dict(entry, recovery=[dict(row, **change)]), FakePolicy(), lambda obs, *_: obs)

    def test_source_weights_across_batches(self):
        rows = [(0, 50, None), (0, 50, None), (0, 50, None), (1, 3, None)]
        coeffs = sys1.weights([3, 1], [0.7, 0.2])
        total = 0
        for i in (0, 2):
            mask, scale = sys1.masks(rows[i : i + 2], coeffs, 2)
            losses = np.zeros_like(mask)
            losses[:] = np.array([i + 1, i + 2])[:, None]
            losses[mask == 0] = 1e9
            total += float(np.sum((mask * losses).sum(axis=1) * scale))
        self.assertAlmostEqual(total, (0.7 * 2 + 0.2 * 4) / 0.9, places=6)
        self.assertEqual(sys1.weights([3, 0], [0.7, 0.2]), [1 / 3, 0])
        with self.assertRaises(ValueError):
            sys1.weights([0, 1], [1, 0])

    def test_head_requires_matching_frozen_channels(self):
        original = (np.zeros((16, 32), np.float32), np.ones(32, np.float32))
        kernel, bias = (v.copy() for v in original)
        kernel[0, 13] = 3
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "native.npz"
            np.savez(path, kernel=kernel, bias=bias)
            self.assertEqual(sys1.read_head(path, original)[0][0, 13], 3)
            for j, value in [(14, 4), (0, np.nan)]:
                changed = bias.copy()
                changed[j] = value
                np.savez(path, kernel=kernel, bias=changed)
                with self.assertRaises(ValueError):
                    sys1.read_head(path, original)
