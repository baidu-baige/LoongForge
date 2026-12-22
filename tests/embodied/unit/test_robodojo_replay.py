# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from examples.embodied.hier_distill.prepare_pi05_replay_manifest import build_manifest
from loongforge.embodied.data.datasets.robodojo_replay import CAMERAS, RoboDojoReplayDataset


def export_episode(root: Path, name: str, value: float):
    episode = root / name
    replay = episode / "loopengine_replay"
    replay.mkdir(parents=True)
    (episode / "conversion_report.json").write_text(json.dumps({
        "action_encoding": "robodojo_abs_joint14", "target_kind": "executed_only",
    }))
    np.savez(
        replay / "replay.npz",
        executed=np.array([10, 5]),
        state=np.full((2, 14), value, dtype=np.float32),
        actions=np.stack([np.full((10, 14), value, dtype=np.float32), np.zeros((10, 14), np.float32)]),
        prompt=np.array(["pick up the item", "unused partial chunk"]),
        **{f"{cam}_image": np.zeros((2, 2, 3, 3), np.uint8) for cam in CAMERAS},
    )
    return {"output": name, "source": str(root / "source" / name), "success": True}


class TestRoboDojoReplay(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.index = self.root / "index.json"
        self.output = self.root / "manifest.json"

    def test_manifest_uses_whole_episodes_and_only_complete_training_rows(self):
        self.index.write_text(json.dumps([export_episode(self.root, "a", 10), export_episode(self.root, "b", 100)]))
        build_manifest(self.index, self.output, val_fraction=0.5, seed=42)
        train, val = (RoboDojoReplayDataset(self.output, split) for split in ("train", "val"))
        self.assertEqual((len(train), len(val)), (1, 1))
        self.assertNotEqual(train.rows[0][0], val.rows[0][0])
        sample = train[0]
        self.assertEqual(sample["task"], "pick up the item")
        self.assertEqual(sample["action"].shape, (10, 14))
        self.assertTrue(all(sample[f"observation.images.{cam}"].shape == (2, 3, 3) for cam in CAMERAS))
        self.assertFalse(np.array_equal(sample["action"], val[0]["action"]))
        for dataset in (train, val):
            for q in ("q01", "q99"):
                np.testing.assert_array_equal(dataset.meta.stats["action"][q], sample["action"][0])
                np.testing.assert_array_equal(dataset.meta.stats["observation.state"][q], sample["observation.state"])
        sample["action"][:] = 0
        self.assertTrue(train[0]["action"].all())

    def test_manifest_rejects_duplicate_episode(self):
        episode = export_episode(self.root, "a", 10)
        self.index.write_text(json.dumps([episode, episode]))
        with self.assertRaisesRegex(ValueError, "Duplicate exported episode"):
            build_manifest(self.index, self.output, val_fraction=0.5, seed=42)

    def test_external_validation_is_held_out_even_with_matching_directory_names(self):
        a = export_episode(self.root, "a", 10)
        b = export_episode(self.root / "heldout", "a", 100)
        self.index.write_text(json.dumps([a]))
        validation = self.root / "heldout/index.json"
        validation.write_text(json.dumps([b]))
        build_manifest(self.index, self.output, 0.2, 42, val_index=validation)
        for split, value in (("train", 10), ("val", 100)):
            data = RoboDojoReplayDataset(self.output, split)
            self.assertEqual(len(data), 1)
            np.testing.assert_array_equal(data[0]["action"], value)
            np.testing.assert_array_equal(data.meta.stats["action"]["q99"], 10)
        validation.write_text(json.dumps([dict(b, source=a["source"])]))
        with self.assertRaisesRegex(ValueError, "Duplicate exported episode"):
            build_manifest(self.index, self.output, 0.2, 42, val_index=validation)
