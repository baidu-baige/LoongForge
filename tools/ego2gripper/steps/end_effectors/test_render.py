# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from . import render


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is required for MP4 rendering")
class ResampledRenderTests(unittest.TestCase):
    def test_29_source_frames_render_to_31_frames_in_both_modes(self):
        width, height = 48, 32
        source_times = np.linspace(0, 1e9, 29, dtype=np.int64)
        target_times = np.linspace(0, 1e9, 31, dtype=np.int64)
        indices = np.abs(target_times[:, None] - source_times[None, :]).argmin(axis=1)
        colors = np.arange(29, dtype=np.uint8) * 7 + 20
        source_frames = np.broadcast_to(colors[:, None, None, None], (29, height, width, 3))
        backend = SimpleNamespace(
            standalone=lambda _: ET.fromstring(
                '<mujoco><worldbody><body pos="0 0 -1"><joint name="joint"/>'
                '<geom size="0.1" mass="1" group="3"/></body></worldbody></mujoco>'
            ),
            visible=lambda *_: None,
            SIDES=("left", "right"),
            name="test",
            orientation_axes="test",
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_dir = root / "04_inpaint" / "episode"
            source_dir.mkdir(parents=True)
            reference = root / "reference"
            reference.mkdir()
            bg_path = source_dir / "bg.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{width}x{height}",
                    "-r",
                    "28",
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(bg_path),
                ],
                input=source_frames.tobytes(),
                check=True,
            )
            head = np.tile([0, 0, 0, 1, 0, 0, 0], (31, 1))
            np.savez(
                reference / "hand_reference.npz",
                intrinsics=np.array([[40, 0, width / 2], [0, 40, height / 2], [0, 0, 1]]),
                obs_head_pose=head,
                timestamps_ns=target_times,
                source_frame_indices=indices,
            )
            depth_path = root / "depth.npz"
            np.savez(depth_path, depth=np.broadcast_to(np.arange(1, 30)[:, None, None], (29, height, width)))
            for mode in ("alpha", "depth-aware"):
                with self.subTest(mode=mode):
                    (reference / "manifest.json").write_text(
                        json.dumps(
                            dict(
                                episode="episode",
                                height=height,
                                width=width,
                                fps=30,
                                depth_mode=mode,
                                background_frame_indices=indices.tolist(),
                                background_frame_count=len(source_times),
                                scene_depth_path=str(depth_path),
                                depth_temporal_window=1,
                            )
                        )
                    )
                    out = root / mode
                    out.mkdir()
                    depths = []

                    def record_depth(mask, robot_depth, scene_depth, **kwargs):
                        depths.append(float(scene_depth[0, 0]))
                        return np.zeros_like(mask, dtype=float)

                    with (
                        patch.object(render, "get_backend", return_value=backend),
                        patch.object(render, "depth_visibility_alpha", side_effect=record_depth),
                    ):
                        render.render(None, np.zeros((31, 1)), root, reference, out, np.ones((31, 2), dtype=bool))

                    capture = cv2.VideoCapture(str(out / "robot_on_bg.mp4"))
                    means = []
                    try:
                        while True:
                            ok, frame = capture.read()
                            if not ok:
                                break
                            means.append(frame.mean())
                    finally:
                        capture.release()
                    self.assertEqual(len(means), 31)
                    np.testing.assert_allclose(means, colors[indices], atol=4)
                    np.testing.assert_array_equal(depths, indices + 1 if mode == "depth-aware" else [])
                    with np.load(out / "trajectory.npz") as trajectory:
                        np.testing.assert_array_equal(trajectory["source_frame_indices"], indices)
