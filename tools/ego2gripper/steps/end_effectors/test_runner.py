# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from steps import loader
from steps.retarget.targets import INDEX_TIP_IDX, MIDDLE_TIP_IDX, THUMB_TIP_IDX

from . import runner
from .render import _background_frames


class PreparedFrameMappingTests(unittest.TestCase):
    def test_moving_camera_does_not_move_static_world_tcp(self):
        for source_fps, frames, expected_frames in [(30, 31, 31), (28, 29, 31)]:
            with self.subTest(source_fps=source_fps), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                poses = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (frames, 1))
                head = poses.copy()
                head[:, 0] = np.linspace(0.0, 0.1, frames)
                hand = np.zeros((21, 3))
                hand[:, 2] = 0.6
                hand[THUMB_TIP_IDX, :2] = [0.03, 0.1]
                hand[INDEX_TIP_IDX, :2] = [-0.03, 0.1]
                hand[MIDDLE_TIP_IDX, :2] = [-0.02, 0.12]
                points = np.tile(hand.ravel(), (frames, 1))
                raw = dict(
                    left_obs_ee_pose=poses,
                    right_obs_ee_pose=poses,
                    left_obs_wrist_pose=poses,
                    right_obs_wrist_pose=poses,
                    obs_head_pose=head,
                    left_obs_keypoints=points,
                    right_obs_keypoints=points,
                    total_frames=frames,
                    timestamps_ns=np.rint(np.arange(frames) * 1e9 / source_fps).astype(np.int64),
                    attributes={},
                )
                with patch.object(loader, "load_episode", return_value=raw):
                    prepared = loader.process_episode(str(root / "episode"), target_fps=30)
                    self.assertEqual(prepared["total_frames"], expected_frames)
                    np.testing.assert_allclose(prepared["obs_head_pose"][:, 0], 0)
                    (root / "aligned").mkdir()
                    aligned = root / "aligned/episode.npz"
                    state = np.zeros((expected_frames, 16))
                    np.savez(aligned, state=state, timestamps_ns=prepared["timestamps_ns"])
                    video = np.zeros((8, 8, 3), dtype=np.uint8)
                    capture = SimpleNamespace(
                        read=lambda: (True, video),
                        release=lambda: None,
                        get=lambda prop: frames if prop == cv2.CAP_PROP_FRAME_COUNT else 0,
                    )
                    args = SimpleNamespace(
                        output_dir=root / "output",
                        state_dir=root / "aligned",
                        zarr_dir=root,
                        bg_dir=root / "background",
                        robot_type="panda",
                        episodes=None,
                        fps=30,
                    )
                    with (
                        patch.object(runner.cv2, "VideoCapture", return_value=capture),
                        patch("steps.config.dataset_intrinsics_k", return_value=np.eye(3)),
                        patch("steps.retarget.episode.load_episode_keypoints_2d", return_value=(None, None)),
                        patch.object(runner, "run_cached", return_value={"passed": True}),
                        patch.object(runner, "stage_episode", return_value={"failed_checks": []}),
                    ):
                        runner.run_prepared(args)
                        np.savez(aligned, state=state, timestamps_ns=prepared["timestamps_ns"] + 1)
                        with self.assertRaisesRegex(ValueError, "timeline disagree"):
                            runner.run_prepared(args)
                outputs = root / "output/_prepared/episode"
                with np.load(outputs / "reference/hand_reference.npz") as ref:
                    self.assertAlmostEqual(ref["obs_head_pose"][-1, 0] - ref["obs_head_pose"][0, 0], 0.1)
                    np.testing.assert_array_equal(ref["timestamps_ns"], prepared["timestamps_ns"])
                    indices = ref["source_frame_indices"]
                    self.assertEqual(len(indices), expected_frames)
                    self.assertEqual(len(np.unique(indices)), frames)
                with np.load(outputs / "cache/06_retarget/episode_joint_pose_seed.npz") as seed:
                    np.testing.assert_allclose(seed["p"], np.broadcast_to(seed["p"][0], seed["p"].shape), atol=1e-12)

    def test_background_frame_mapping_repeats_skips_and_validates_length(self):
        shape = (2, 2, 3)

        def capture(count):
            frames = iter(np.full(shape, i) for i in range(count))
            return SimpleNamespace(
                read=lambda: read(frames),
                grab=lambda: next(frames, None) is not None,
            )

        def read(frames):
            frame = next(frames, None)
            return frame is not None, frame

        mapped = _background_frames(capture(5), [0, 1, 1, 3], 5, shape)
        self.assertEqual([frame[0, 0, 0] for frame in mapped], [0, 1, 1, 3])
        for count in (4, 6):
            with self.assertRaises(ValueError):
                list(_background_frames(capture(count), [0, 1, 1, 3], 5, shape))


if __name__ == "__main__":
    unittest.main()
