# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from examples.embodied.hier_distill.native import plan, sync


class NativePlanTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_no_window_crosses_calls_partial_commands_or_failed_decisions(self):
        replay = self.root / "replay.npz"
        steps = [
            dict(source="vla_act", instruction="pick", action_q14=[i] * 14, state_q14=[0] * 14) for i in range(200)
        ]
        np.savez(
            replay,
            executed=[10] * 19 + [9],
            prompt=["pick"] * 20,
            state=np.zeros((20, 14)),
            actions=np.repeat(np.arange(200), 14).reshape(20, 10, 14),
        )
        report = dict(
            anchors=list(range(0, 200, 10)),
            handoffs=[
                dict(replay_span=[lo, hi], step_span=[10 * lo, 10 * hi], decision_index=i)
                for i, (lo, hi) in enumerate([(0, 4), (4, 9), (9, 15), (15, 20)])
            ],
        )
        rows = plan.normal_windows(replay, report, [0, 1, 3], steps, random.Random(42), 3)
        self.assertEqual([(r["k"], r["decision_index"]) for r in rows], [(4, 1)])
        steps[42]["action_q14"][0] += 1
        with self.assertRaisesRegex(ValueError, "disagree"):
            plan.normal_windows(replay, report, [1], steps, random.Random(42), 3)

    def test_recovery_restarts_at_move_boundary_and_masks_short_tails(self):
        steps = [dict(action_q14=[i] * 14, state_q14=[0] * 14) for i in range(57)]
        trace = [dict(sys1_span=span) for span in [[0, 3], [3, 57]]]
        events = [dict(evidence="move_progress", move_decisions=[0, 1], prompt="pick")]
        dest = self.root / "recovery.npz"
        with patch.object(plan, "camera_frames", return_value={}) as capture:
            rows = plan.recovery_windows(self.root, dest, trace, steps, events)
        self.assertEqual([(r["call"], r["start"], r["n"]) for r in rows], [(0, 0, 3), (1, 3, 50), (1, 53, 4)])
        with np.load(dest) as data:
            self.assertEqual(data["executed"].tolist(), [3, 10, 10, 10, 10, 10, 4])
            self.assertEqual(data["actions"][0, :, 0].tolist(), [0, 1] + [2] * 8)
            self.assertEqual(data["actions"][-1, :, 0].tolist(), [53, 54, 55] + [56] * 7)
        capture.assert_called_once_with(self.root, [0, 3, 13, 23, 33, 43, 53], 57)

    def worker(self, side, *options):
        parser = argparse.ArgumentParser()
        sync.add_run_args(parser)
        path = self.root / f"{side}.json"
        path.write_text(json.dumps([{"episode": 42}, {"episode": 43}]))
        args = parser.parse_args(
            ["--plan", str(path), "--output-dir", str(self.root / "out"), "--timeout", "3", *options]
        )
        return sync.EpisodeRun(args, side)

    def test_both_frozen_and_joint_sync_before_update(self):
        def execute(run):
            with run:
                for i, row in enumerate(run.entries, 1):
                    loss = 0.1 if run.side == "sys1" else 0.5
                    run.barrier(i, row["episode"], loss, 0 if run.mode == "frozen" else 0.3)
                    run.record(i, row["episode"], loss)

        for mode in ["joint", "frozen"]:
            previous = self.root
            self.root = previous / mode
            self.root.mkdir()
            workers = [
                self.worker(s, "--mode", mode, "--sys1-weight", "0.25", "--sys2-weight", "0.75")
                for s in ("sys1", "sys2")
            ]
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(execute, workers))
            result = [json.loads(line) for line in (self.root / "out/joint.jsonl").read_text().splitlines()]
            self.assertEqual([(e["episode"], e["joint_loss"]) for e in result], [(42, 0.4), (43, 0.4)])
            for worker in workers:
                self.assertEqual(
                    json.loads((worker.out / "complete.json").read_text())["updates"], 2 if mode == "joint" else 0
                )
            with self.assertRaises(FileExistsError):
                execute(workers[0])
            self.root = previous

    def test_mismatched_limits_abort_both_workers(self):
        def start(run):
            with run:
                self.fail("An inconsistent plan must be rejected before training")

        runs = [self.worker("sys1", "--limit", "1"), self.worker("sys2")]
        with ThreadPoolExecutor(2) as pool:
            results = [pool.submit(start, r) for r in runs]
            for job in results:
                with self.assertRaises((ValueError, RuntimeError)):
                    job.result()
        self.assertTrue((self.root / "out/ABORT").exists())
        self.assertFalse((self.root / "out/joint.jsonl").exists())

    def test_frozen_worker_cannot_publish_gradients(self):
        run = self.worker("sys1", "--mode", "frozen")
        with self.assertRaisesRegex(ValueError, "gradient"):
            run.barrier(1, 42, 0.2, 0.1)
