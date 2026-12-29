# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the guarded path without rendering or running the optimizer."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from steps import rejected_trial as retry


class RejectedTrialTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "seed_first_trial"
        self.old = self.archive / retry.hand_stage("ability") / "_render/ep"
        self.render = self.root / retry.hand_stage("ability") / "_render/ep"
        for path in (self.old, self.render):
            path.mkdir(parents=True)
            (path / "fixed_mounts.json").write_text("{}")

        for folder, report, summary in (
            (self.archive / "06_retarget", {"recovery_deferred": True}, {"status": "recovery_deferred"}),
            (
                self.root / "06_retarget",
                {"search_exhausted": True, "after": None},
                {
                    "output": None,
                    "error": "ep: joint-pose recovery exhausted all candidates without "
                    "a valid continuous trajectory; see joint_pose report",
                },
            ),
        ):
            folder.mkdir()
            (folder / "summary.json").write_text(json.dumps([dict(episode="ep", **summary)]))
            (folder / "ep_joint_pose.json").write_text(json.dumps(dict(before={"position_m": 0.04}, **report)))
            (folder / "ep_joint_pose_seed.npz").write_bytes(b"same seed")
        self.receipt = {"fingerprint": "matching identity"}
        self.decision = {}

    def probe(self, key):
        retry.check_retry("ability", key, self.render, "hand_reference.npz", Path("seed.npz"))

    def test_identical_rejection_is_revalidated_and_restored(self):
        with (
            retry.retry_scope(self.root, "ep", "ability", self.receipt, self.decision),
            patch.object(retry, "snapshot", return_value=self.receipt),
            patch.object(retry, "revalidate") as validation,
            self.assertRaises(retry.VerifiedRejection),
        ):
            self.probe(self.receipt["fingerprint"])
        validation.assert_called_once()
        (self.old / "trajectory.npz").write_bytes(b"original result")
        retry.restore(self.root, "ability", self.receipt)
        self.assertEqual((self.render / "trajectory.npz").read_bytes(), b"original result")
        self.assertTrue((self.old / "trajectory.npz").exists())
        self.assertTrue((self.root / "06_retarget/summary.json").exists())

    def test_new_ik_or_seed_forces_recompute(self):
        panda = self.root / "06_retarget"
        for filename in ("ep_ik.npz", "ep_joint_pose_seed.npz"):
            (panda / filename).write_bytes(b"new result")
            with (
                retry.retry_scope(self.root, "ep", "ability", self.receipt, self.decision),
                patch.object(retry, "snapshot") as snapshot,
            ):
                self.probe(self.receipt["fingerprint"])
            snapshot.assert_not_called()
            self.assertIn("reuse_miss", self.decision)
            (panda / "ep_ik.npz").unlink(missing_ok=True)

    def test_changed_identity_or_failed_revalidation_forces_recompute(self):
        with (
            retry.retry_scope(self.root, "ep", "ability", self.receipt, self.decision),
            patch.object(retry, "snapshot", return_value=self.receipt),
            patch.object(retry, "revalidate", side_effect=ValueError("video changed")) as validation,
        ):
            self.probe("changed identity")
            validation.assert_not_called()
            self.assertIn("solver identity changed", self.decision["reuse_miss"])
            self.probe(self.receipt["fingerprint"])
            validation.assert_called_once()
            self.assertIn("video changed", self.decision["reuse_miss"])

    def test_hand_stage_names_cover_every_registered_hand(self):
        from steps.hands.registry import NAMES

        for hand in NAMES + ("sharpa",):
            self.assertEqual(retry.hand_stage(hand), "06_retarget_" + hand)

    def test_acceptance_summary_keeps_all_episodes_in_standard_export(self):
        from steps.hands.registry import NAMES

        for hand_name in NAMES + ("sharpa",):
            with self.subTest(hand=hand_name):
                hand_dir = self.root / retry.hand_stage(hand_name)
                episodes = (("pass", True, True), ("review", True, False), ("reject", False, False))
                for episode, active, raw in episodes:
                    render = hand_dir / "_render" / episode
                    render.mkdir(parents=True)
                    for passed, name in (
                        (active, "independent_validation.json"),
                        (active, "stable_reference_validation.json"),
                        (raw, "original_reference_validation.json"),
                    ):
                        (render / name).write_text(
                            json.dumps(
                                dict(
                                    hand=hand_name,
                                    case=episode,
                                    frames=3,
                                    decoded_video_frames=3,
                                    checks={"task": passed},
                                    passed=passed,
                                )
                            )
                        )
                retry.write_acceptance_summary(self.root, hand_dir, [ep[0] for ep in episodes])
                summary = retry.read(self.root / "acceptance.json")
                self.assertEqual(summary["export_dir"], "07_lerobot")
                self.assertEqual(
                    [record["status"] for record in summary["episodes"]], ["accepted", "review", "rejected"]
                )
                retry.write_acceptance_summary(self.root, hand_dir, ["reject"])
                summary = retry.read(self.root / "acceptance.json")
                self.assertEqual(summary["status"], "rejected")
                self.assertEqual(summary["export_dir"], "07_lerobot")


if __name__ == "__main__":
    unittest.main()
