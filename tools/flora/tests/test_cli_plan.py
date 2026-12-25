# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the planning CLI; no media decoding or model calls."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_TOOL_DIR = Path(__file__).resolve().parent.parent
_CLI = _TOOL_DIR / "cli.py"


def _only(items: list) -> object:
    """Return the single element of ``items``; fail the test otherwise."""
    if len(items) != 1:
        raise AssertionError(f"expected exactly one item, got {len(items)}")
    (item,) = items
    return item


class PlanningCliTests(unittest.TestCase):
    def run_cli(self, *args):
        # Host FLORA_* variables (README) must not change what these tests assert.
        env = {key: value for key, value in os.environ.items() if not key.startswith("FLORA_")}
        return subprocess.run(
            [sys.executable, "-B", str(_CLI), *args],
            capture_output=True,
            text=True,
            check=False,
            env=env,
            timeout=60,
        )

    def test_plan_annotation_writes_shards_without_touching_original(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest = root / "egoverse.jsonl"
            rows = [
                {"id": "ep_a", "task": "do a", "duration_s": 60, "fps": 30},
                {"id": "ep_b", "task": "do b", "duration_s": 20, "fps": 30},
                {"id": "ep_c", "task": "do c", "duration_s": 40, "fps": 30},
            ]
            manifest.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            original = manifest.read_bytes()
            out = root / "plan"
            result = self.run_cli(
                "plan", "--kind", "annotation", "--dataset", "egoverse",
                "--manifest", str(manifest), "--video-root", str(root / "videos"),
                "--output-dir", str(out), "--shards", "2",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
            self.assertEqual(sum(row.get("jobs", 0) for row in plan.get("shards", [])), 3)
            self.assertEqual(manifest.read_bytes(), original)
            files = sorted((out / "jobs").glob("gpu*.jsonl"))
            self.assertEqual(len(files), 2)
            rows = [json.loads(line) for path in files for line in path.read_text().splitlines()]
            self.assertEqual(len(rows), 3)
            upstream_fields = {"id", "video", "profile", "left_wrist", "right_wrist", "yam32", "instruction"}
            for row in rows:
                self.assertLessEqual(set(row), upstream_fields)
                self.assertEqual(
                    (out / "jobs" / row["video"]).resolve(),
                    (root / "videos" / f"{row['id']}.mp4").resolve(),
                )

    def test_plan_dense_writes_upstream_jobs_only(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest = root / "scores.jsonl"
            manifest.write_text(
                json.dumps({
                    "id": "ep_1",
                    "task": "Put the cup on the tray.",
                    "videos": ["media/demo.mp4"],
                    "duration_s": 30,
                    "fps": 4,
                }) + "\n",
                encoding="utf-8",
            )
            out = root / "run"
            result = self.run_cli(
                "plan", "--kind", "dense", "--dataset", "egoverse",
                "--manifest", str(manifest), "--output-dir", str(out),
                "--shards", "1", "--workspace", str(root),
                "--frame-scores",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [
                json.loads(line)
                for line in (out / "jobs" / "gpu0.jsonl").read_text().splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 1)
            row = _only(rows)
            self.assertEqual(set(row), {"id", "task", "videos"})
            self.assertEqual(row.get("id"), "ep_1")
            self.assertEqual(row.get("task"), "Put the cup on the tray.")
            resolved = (out / "jobs" / _only(row.get("videos", []))).resolve()
            self.assertEqual(resolved, (root / "media/demo.mp4").resolve())
            plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
            command = _only(plan.get("shards", [])).get("command", [])
            self.assertEqual(plan.get("model"), "nvidia/Flora-Rewarder")
            self.assertIn("nvidia/Flora-Rewarder", command)
            self.assertIn("--frame-scores", command)

    def test_run_annotation_rejects_another_interpreter_before_any_work(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            other_python = root / "venv-annotation" / "bin" / "python"
            out = root / "out"
            result = self.run_cli(
                "run-annotation", "--dataset", "egoverse", "--manifest", str(root / "missing.jsonl"),
                "--output-dir", str(out), "--workspace", str(root), "--annotation-python", str(other_python),
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn(f"run it with {other_python}", result.stderr)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
