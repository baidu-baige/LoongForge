# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from contextlib import contextmanager
from unittest.mock import patch
from steps import rejected_trial, seed_first
from steps.retarget import joint_pose
import numpy as np


class TestSeedFirst(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(
            seed_first=True,
            robot_type="panda",
            end_effector="ability",
            joint_pose=True,
            motion_continuity=True,
            hand_depth_mode="alpha",
            shared_cache="off",
            episodes=["ep"],
        )
        self.metrics = {"stages": {}}

    @contextmanager
    def stage(self, name):
        self.metrics["stages"][name] = True
        yield

    def test_scope(self):
        for k, v in [
            ("episodes", ["a", "b"]),
            ("end_effector", "parallel_gripper"),
            ("seed_first", False),
            ("shared_cache", "all"),
            ("joint_pose", False),
        ]:
            with patch.object(self.args, k, v):
                self.assertFalse(seed_first.eligible(self.args, self.root, False))
        self.assertFalse(seed_first.eligible(self.args, self.root, True))
        self.assertTrue(seed_first.eligible(self.args, self.root, False))
        for hand in ("allegro", "leap", "wuji", "inspire", "shadow", "svh", "dexhand021"):
            with patch.object(self.args, "end_effector", hand):
                self.assertTrue(seed_first.eligible(self.args, self.root, False), hand)
        with patch.object(self.args, "end_effector", "sharpa"):
            self.assertTrue(seed_first.eligible(self.args, self.root, False))
        (self.root / "old").touch()
        self.assertFalse(seed_first.eligible(self.args, self.root, False))

    def test_deferred_seed_not_exhausted(self):
        with (
            patch.object(joint_pose, "ContinuousProblem") as cp,
            patch.object(joint_pose, "pose_metrics", return_value={"metric": 2}),
            patch.object(joint_pose, "jaw_rotation"),
            patch.object(joint_pose, "_alternate_search") as search,
        ):
            cp.return_value.measure.return_value = ({"accepted": False}, None, None)
            result, report = joint_pose.joint_pose_search(
                None, np.zeros((3, 2)), [], [], None, None, None, 30, None, None, None, defer_recovery=True
            )
            self.assertIsNone(result)
            self.assertFalse(report["search_exhausted"])
            self.assertTrue(report["recovery_deferred"])
            self.assertEqual(report["before"]["metric"], 2)
            search.assert_not_called()

    def scenario(self, state, hand="ability", *, reuse=False):
        root = self.root / hand / state
        root.mkdir(parents=True)
        panda = root / "06_retarget"
        panda.mkdir()
        (panda / "summary.json").write_text(json.dumps([dict(episode="ep", status="recovery_deferred")]))
        calls = []
        params = SimpleNamespace(defer_recovery=True)
        opts = SimpleNamespace(**vars(self.args))
        opts.end_effector = hand
        opts.reuse_rejected_hand = reuse

        def full(p):
            self.assertFalse(p.defer_recovery)
            self.assertFalse(panda.exists())
            panda.mkdir()
            calls.append("full")

        def solve(args, root, folder):
            out = root / ("06_retarget_" + args.end_effector)
            out.mkdir()
            calls.append("solve")
            if len(calls) > 1:
                return out
            self.assertEqual(rejected_trial.receipt_requested(), reuse)
            if state == "error":
                raise ValueError("bad candidate")
            d = out / "_render/ep"
            d.mkdir(parents=True)
            (out / "ep_ik.npz").touch()
            (d / "independent_validation.json").write_text(
                json.dumps(
                    dict(
                        passed=state == "pass",
                        checks=dict(base_sides=True, native_arm_contacts_zero=True),
                        frames=3,
                        decoded_video_frames=3,
                    )
                )
            )
            (d / "original_reference_validation.json").write_text('{"passed":false}')
            return out

        seed_first.run_hand(opts, root, ("panda", SimpleNamespace(run=full), params), self, solve)
        self.assertEqual(calls, ["solve"] if state == "pass" else ["solve", "full", "solve"])
        self.assertEqual((root / "seed_first_trial").exists(), state != "pass")

    def test_success(self):
        self.scenario("pass")

    def test_reject(self):
        self.scenario("reject")

    def test_error(self):
        self.scenario("error")

    def test_registered_hands_use_seed_first_and_full_recovery(self):
        from steps.hands.registry import NAMES

        for hand in NAMES + ("sharpa",):
            with self.subTest(hand=hand):
                self.scenario("pass", hand)
            with self.subTest(hand=hand, rejected=True):
                self.scenario("reject", hand)

    def test_retry_flag_writes_trial_receipt_without_environment_setting(self):
        self.scenario("pass", "sharpa", reuse=True)
        self.assertFalse(rejected_trial.receipt_requested())
