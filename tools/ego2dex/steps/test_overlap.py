# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import unittest
import tempfile
from unittest.mock import Mock, patch
from pathlib import Path
from types import SimpleNamespace
import json
from contextlib import nullcontext
import numpy as np
from steps import front_barrier as gate, parallel_front


class Overlap(unittest.TestCase):
    def test_wait_only_once(self):
        join = Mock()
        with gate.hand_scope((360, 640), join):
            self.assertEqual(gate.input_shape(), (360, 640))
            gate.wait_for_front()
            gate.wait_for_front()
            self.assertIsNone(gate.input_shape())
        join.assert_called_once()

    def test_failure_propagates(self):
        with self.assertRaises(ValueError):
            with gate.hand_scope((360, 640), Mock(side_effect=ValueError)):
                gate.wait_for_front()
        self.assertIsNone(gate.input_shape())

    def scenario(self, deferred, fail=False, hand="ability"):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            args = SimpleNamespace(
                parallel_front=True,
                robot_type="panda",
                end_effector=hand,
                joint_pose=True,
                hand_depth_mode="alpha",
                input_dir="in",
                episodes=["ep"],
            )
            shared = SimpleNamespace(
                root=root, args=args, mode="off", stage=lambda n: nullcontext(), save=Mock(), metrics={"stages": {}}
            )
            order = []

            def align(_):
                (root / "02_align").mkdir()
                (root / "02_align/ep.npz").touch()

            def run(opts):
                order.append("panda")
                if not deferred:
                    opts.before_render()
                (root / "06_retarget").mkdir()
                row = (
                    {"episode": "ep", "status": "recovery_deferred"}
                    if deferred
                    else {"episode": "ep", "output": "video"}
                )
                (root / "06_retarget/summary.json").write_text(json.dumps([row]))

            def early():
                order.append("hand")
                self.assertEqual(gate.input_shape(), (360, 640))
                for folder in ("03_mask", "04_inpaint"):
                    self.assertTrue((root / folder).is_dir())
                gate.wait_for_front()
                order.append("pixels")

            def wait():
                order.append("join")
                for stage in ("03_mask", "04_inpaint"):
                    (root / (stage + ".time.json")).write_text("{}")
                return 1 if fail else 0

            mods = [(str(i), SimpleNamespace(run=align if i == 1 else Mock()), SimpleNamespace()) for i in range(4)]
            params = SimpleNamespace()
            with (
                patch("steps.loader.discover_episodes", return_value=["in/ep"]),
                patch("zarr.open_group", return_value={"images.front_1": [b"x"]}),
                patch("simplejpeg.decode_jpeg", return_value=np.zeros((360, 640, 3))),
                patch("steps.shared_cache.validate_front"),
                patch("cv2.VideoCapture") as cap,
                patch("subprocess.Popen") as pop,
            ):
                pop.return_value.wait.side_effect = wait
                pop.return_value.poll.return_value = 0
                cap.return_value.read.return_value = True, np.zeros((360, 640, 3))
                if fail:
                    import subprocess

                    with self.assertRaises(subprocess.CalledProcessError):
                        parallel_front.run(shared, mods, ("panda", SimpleNamespace(run=run), params), early)
                    self.assertNotIn("pixels", order)
                else:
                    self.assertTrue(
                        parallel_front.run(shared, mods, ("panda", SimpleNamespace(run=run), params), early)
                    )
                    self.assertEqual(order, ["panda", "hand", "join", "pixels"] if deferred else ["panda", "join"])
                self.assertFalse(hasattr(params, "before_render"))
                self.assertIsNone(gate.input_shape())

    def test_overlap(self):
        self.scenario(True)

    def test_successful_panda(self):
        self.scenario(False)

    def test_failed_front(self):
        self.scenario(True, True)

    def test_frontend_accepts_all_registered_hands(self):
        for hand in ("allegro", "leap", "wuji", "inspire", "shadow", "svh", "ability", "dexhand021", "sharpa"):
            with self.subTest(hand=hand):
                self.scenario(False, hand=hand)
