# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
"""These tests use private temporary cache roots."""

import concurrent.futures
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from steps.shared_cache import PANDA, Store, SharedRun, fingerprint, key, validate_front, validate_panda


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cache = self.root / "cache"
        self.store = Store(self.cache)
        self.calls = []

    def run_job(self, label, fail=False, invalid=False):
        target = self.root / label
        target.mkdir()

        def build():
            self.calls.append(label)
            (target / "a").mkdir()
            (target / "a/frame").write_bytes(b"complete")
            if fail:
                raise RuntimeError("builder failed")
            time.sleep(0.025)

        def validate():
            if invalid:
                raise ValueError("failed checks")

        return self.store.materialize("front", {"n": 1}, ("a",), target, build, validate, lambda: None)

    def test_single_producer_and_independent_jobs(self):
        barrier = threading.Barrier(5)

        def worker(j):
            barrier.wait()
            return self.run_job(str(j))

        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            statuses = [x["status"] for x in pool.map(worker, range(5))]
        self.assertEqual(statuses.count("miss"), 1)
        self.assertEqual(statuses.count("hit"), 4)
        self.assertEqual(len(self.calls), 1)
        (self.root / "0/a/frame").write_bytes(b"changed")
        self.assertEqual(self.run_job("next")["status"], "hit")
        self.assertEqual((self.root / "next/a/frame").read_bytes(), b"complete")
        self.assertEqual(len({(self.root / str(i) / "a/frame").stat().st_ino for i in range(5)}), 5)

    def test_failed_build_validation_and_retry(self):
        with self.assertRaises(RuntimeError):
            self.run_job("first", fail=True)
        with self.assertRaises(ValueError):
            self.run_job("second", invalid=True)
        self.assertEqual(list(self.cache.rglob("manifest.json")), [])
        self.assertEqual(self.run_job("retry")["status"], "miss")
        self.assertEqual(self.run_job("reuse")["status"], "hit")

    def test_corrupt_and_missing_do_not_escape(self):
        token = self.run_job("base")["key"]
        entry = self.cache / "front" / token
        (entry / "a/frame").write_bytes(b"corrupt!")
        self.assertEqual(self.run_job("corrupt")["status"], "rebuild")
        (entry / "manifest.json").write_text("{")
        self.assertEqual(self.run_job("bad_json")["status"], "rebuild")
        (entry / "a/frame").unlink()
        self.assertEqual(self.run_job("missing")["status"], "rebuild")
        self.assertFalse(any(x.name.startswith(".") for x in entry.parent.iterdir()))

    def test_inputs_change_with_same_size_and_same_timestamp(self):
        sample = self.root / "camera.json"
        sample.write_bytes(b"1234")
        stamp = sample.stat().st_mtime_ns
        old = fingerprint(self.root)
        sample.write_bytes(b"1235")
        os.utime(sample, ns=(stamp, stamp))
        self.assertNotEqual(fingerprint(self.root), old)

    def test_input_cycle(self):
        (self.root / "cycle").symlink_to(self.root)
        with self.assertRaises(ValueError):
            fingerprint(self.root)

    def test_summary_is_job_local(self):
        for label in ["one", "two", "three"]:
            target = self.root / label
            target.mkdir()
            dest = target / PANDA[0]

            def build():
                dest.mkdir()
                rows = [
                    dict(episode="a", output=str(dest / "a_robot_on_bg.mp4")),
                    dict(episode="b", output=None, error="kept"),
                ]
                (dest / "summary.json").write_text(json.dumps(rows))

            self.store.materialize("panda", {}, PANDA, target, build, lambda: None, lambda: None)
            rows = json.loads((dest / "summary.json").read_text())
            self.assertEqual(rows[0]["output"], str(dest / "a_robot_on_bg.mp4"))
            self.assertIsNone(rows[1]["output"])
            self.assertEqual(rows[1]["error"], "kept")

    def test_expected_panda_rejection_only(self):
        p = self.root / PANDA[0]
        p.mkdir()
        (self.root / "04_inpaint/ep").mkdir(parents=True)
        (self.root / "04_inpaint/ep/meta.json").write_text('{"n_frames": 3}')
        (p / "ep_joint_pose.json").write_text('{"before":{},"search_exhausted":true}')
        data = dict(
            qpos=np.zeros((3, 18)),
            qadr=np.arange(14),
            p=np.zeros((3, 2, 3)),
            R=np.zeros((3, 2, 3, 3)),
            masks=np.ones((3, 2)),
            positions=np.zeros((2, 3)),
            quaternions=np.zeros((2, 4)),
            fps=30,
            config="{}",
        )
        np.savez(p / "ep_joint_pose_seed.npz", **data)

        def run(error):
            (p / "summary.json").write_text(json.dumps([dict(episode="ep", output=None, error=error)]))
            return validate_panda(self.root, ["ep"])

        with self.assertRaises(ValueError):
            run("CUDA failure")
        self.assertEqual(run("ep: joint-pose recovery exhausted all candidates"), {"ep": "rejected_seed"})
        with self.assertRaises(ValueError):
            validate_panda(self.root, ["ep", "missing"])
        (p / "ep_joint_pose_seed.npz").unlink()
        with self.assertRaises(FileNotFoundError):
            run("ep: joint-pose recovery exhausted all candidates")

    def test_skip_incompatible_modes(self):
        a = SimpleNamespace(
            shared_cache="all", robot_type="panda", end_effector="ability", hand_depth_mode="alpha", joint_pose=True
        )
        self.assertEqual(SharedRun(a, self.root, True).mode, "off")
        a.end_effector = "parallel_gripper"
        self.assertEqual(SharedRun(a, self.root, False).mode, "off")
        a.end_effector = "ability"
        (self.root / "prior").touch()
        self.assertEqual(SharedRun(a, self.root, False).mode, "off")

    def test_front_not_reused_if_partial(self):
        with self.assertRaises(FileNotFoundError):
            validate_front(self.root, ["missing"])

    def test_parameter_scope(self):
        inputs = self.root / "input"
        (inputs / "ep").mkdir(parents=True)
        zarr = inputs / "ep/zarr.json"
        zarr.write_text("{}")
        a = SimpleNamespace(
            shared_cache="all",
            robot_type="panda",
            end_effector="ability",
            hand_depth_mode="alpha",
            joint_pose=True,
            episodes=["ep"],
            input_dir=str(inputs),
            sam3_checkpoint=str(zarr),
        )
        template = SimpleNamespace(mask_mode="both", output_dir="one")
        panda = SimpleNamespace(base_pullback=0, output_dir="one")

        def keys():
            job = SharedRun(a, self.root / "empty", False)
            job.prepare([template], panda)
            return key(job.front_id), key(job.panda_id)

        (self.root / "empty").mkdir()
        with (
            patch.dict(
                os.environ,
                EGO2ROBOT_RUNTIME_ID="A",
                EGO2ROBOT_FRONTEND_OVERLAY="mock",
                EGO2ROBOT_SHARED_CACHE_DIR=str(self.cache),
            ),
            patch("steps.shared_cache.fingerprint", return_value="foo"),
            patch("steps.shared_cache.sam3_source", return_value=["sam3"]),
        ):
            front, arm = keys()
            a.end_effector = "sharpa"
            panda.output_dir = "two"
            self.assertEqual(keys(), (front, arm))
            panda.base_pullback = 0.05
            self.assertEqual(keys()[0], front)
            self.assertNotEqual(keys()[1], arm)
            template.mask_mode = "arms"
            self.assertNotEqual(keys()[0], front)
            template.mask_mode = "both"
            os.environ["EGO2ROBOT_RUNTIME_ID"] = "B"
            self.assertNotEqual(keys()[0], front)


if __name__ == "__main__":
    unittest.main()
