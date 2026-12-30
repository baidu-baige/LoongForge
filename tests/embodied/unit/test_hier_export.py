# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from examples.embodied.hier_distill.export_insert_tubes import batch, export
from examples.embodied.hier_distill.get_distill_batch import Decisions, limit_observations


class TestToolExport(TestCase):
    def test_decisions_only_supports_direct_and_mixed_episodes_without_sys1(self):
        from examples.embodied.hier_distill.native.sys2 import stage1_batches

        with TemporaryDirectory() as directory:
            root, out = Path(directory) / "raw", Path(directory) / "sft"
            for task, calls, success in (
                ("direct", ["move_eef"], True),
                ("mixed", ["locate", "move_eef", "vla_act"], True),
                ("failed", ["move_eef"], False),
            ):
                src = root / task
                (src / "frames").mkdir(parents=True)
                Image.new("RGB", (2, 2)).save(src / "frames/view.png")
                meta = dict(suite="s", task=task, tools=[], init_idx=0)
                result = dict(suite="s", task=task, success=success, score=int(success), llm_turns=len(calls))
                (src / "meta.json").write_text(json.dumps(meta))
                (src / "result.json").write_text(json.dumps(result))
                messages = [dict(role="user", content=[dict(type="image", frame="frames/view.png")])]
                trace = []
                for tool in calls:
                    fn = dict(name=tool, arguments={})
                    messages.append(dict(role="assistant", content="omit", tool_calls=[dict(function=fn)]))
                    outcome = {"outcome": "localization_failed"} if tool == "locate" else {}
                    trace.append(dict(tool=tool, arguments={}, result=outcome))
                for name, rows in (("transcript", messages), ("trace", trace)):
                    (src / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

            # The default paired path still needs the manifest and execution log.
            with self.assertRaises(FileNotFoundError):
                export(root / "direct", Path(directory) / "paired")
            batch(root, out, horizon=10, include_failed=False, tool_only=True, decisions_only=True)
            index = out / "index.json"
            entries = json.loads(index.read_text())
            self.assertEqual([(r["sys2_rows"], r["sys1_rows"]) for r in entries], [(1, 0), (3, 0)])
            for entry in entries:
                episode = out / entry["output"]
                self.assertTrue(json.loads((episode / "conversion_report.json").read_text())["decisions_only"])
                self.assertFalse((episode / "loopengine_replay").exists())
            batches = list(stage1_batches(index, None, Decisions, 8, 42, 0))
            (_, pairs), = batches
            targets = []
            for ds, j in pairs:
                row, images = ds[j]
                self.assertEqual(len(images), 1)
                self.assertEqual(row["messages"][-1]["content"], "")
                targets.append(row["messages"][-1]["tool_calls"][0]["function"]["name"])
            self.assertCountEqual(targets, ["move_eef", "move_eef", "vla_act"])


    def test_history_keeps_matching_images_and_complete_tool_replies(self):
        messages = [dict(role="system", content="task")]
        paths = ["0.png", "1.png", "2.png", "3.png"]
        for path in paths:
            messages.extend([dict(role="user", content=[dict(type="image", image=path)]),
                             dict(role="assistant", content=""), dict(role="tool", content=path)])
        row = dict(id="a", messages=messages[:-1], images=paths)
        kept = limit_observations(row, 3)
        self.assertEqual(kept["images"], ["0.png", "2.png", "3.png"])
        self.assertEqual(kept["messages"], messages[:4] + messages[7:-1])
        with self.assertRaisesRegex(ValueError, "image sequence"):
            limit_observations(dict(row, images=paths[::-1]), 3)

    def test_default_export_masks_failed_calls_and_checks_executed_steps(self):
        with TemporaryDirectory() as directory:
            src = Path(directory) / "in"
            (src / "sys1").mkdir(parents=True)
            (src / "meta.json").write_text(json.dumps(dict(suite="s", task="t", tools=[], init_idx=0)))
            (src / "result.json").write_text(json.dumps(dict(success=True, score=1, llm_turns=2, steps=10)))
            (src / "sys1/manifest.json").write_text(json.dumps(dict(steps_file="steps.gz", num_steps=10)))
            with gzip.open(src / "sys1/steps.gz", "wt") as stream:
                for i in range(10):
                    print(json.dumps(dict(step_idx=i, turn_idx=2, source="vla_act", rpc_chunk_id=0,
                                          state_q14=[0]*14, action_q14=[1]*14, instruction="pick")), file=stream)
            trace = [dict(tool="move_eef", turn_idx=1, arguments={}, sys1_span=[0, 0], result=dict(outcome="refused")),
                     dict(tool="vla_act", turn_idx=2, arguments={}, sys1_span=[0, 10], score_before=0, score_after=1,
                          result=dict(outcome="success", rpc_calls=1, executed_steps=10))]
            transcript = [dict(role="assistant", content="", tool_calls=[
                dict(function=dict(name=t["tool"], arguments={}))]) for t in trace]
            (src / "transcript.jsonl").write_text("".join(json.dumps(r) + "\n" for r in transcript))

            def run(name):
                (src / "trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in trace))
                dest = Path(directory) / name
                with patch("cv2.VideoCapture") as capture:
                    frame = np.zeros((3, 3, 3), np.uint8)
                    capture.return_value.read.side_effect = ([(True, frame)] * 10 + [(False, None)]) * 3
                    export(src, dest)
                return Decisions(dest / "fast_rua/decisions.jsonl")

            decisions = run("good")
            self.assertEqual(decisions.supervised_indices(), [1])
            self.assertEqual(decisions.rows[1]["messages"][0], transcript[0])
            trace[1]["result"]["executed_steps"] = 9
            with self.assertRaisesRegex(ValueError, "Executed steps"):
                run("bad")

    def test_ordered_calls_and_empty_error_before_vla(self):
        with TemporaryDirectory() as directory:
            src, dst = Path(directory) / "in", Path(directory) / "out"
            (src / "sys1").mkdir(parents=True)
            (src / "meta.json").write_text(json.dumps(dict(suite="s", task="t", tools=[], init_idx=0)))
            (src / "result.json").write_text(json.dumps(dict(success=True, score=1, llm_turns=2, steps=10)))
            (src / "sys1/manifest.json").write_text(json.dumps(dict(steps_file="steps.gz", num_steps=10)))
            with gzip.open(src / "sys1/steps.gz", "wt") as stream:
                for i in range(10):
                    print(json.dumps(dict(step_idx=i, turn_idx=3, source="vla_act", rpc_chunk_id=0,
                                          state_q14=[0]*14, action_q14=[1]*14, instruction="pick")), file=stream)
            trace = [dict(tool=name, turn_idx=i, arguments={}, score_before=0, score_after=0,
                          sys1_span=[0, end], result=result)
                     for i, (name, end, result) in enumerate([
                         ("vla_act", 0, {"error": "missing argument"}),
                         ("locate", 0, {}), ("vla_act", 10, {"rpc_calls": 1})], 1)]
            calls = [dict(function=dict(name=t["tool"], arguments="{}")) for t in trace]
            transcript = [dict(role="assistant", content="omit", reasoning_content="private", tool_calls=calls[:1]),
                          dict(role="tool", content="bad argument"),
                          dict(role="assistant", content="omit", reasoning="private", tool_calls=calls[1:])]
            for name, records in (("transcript", transcript), ("trace", trace)):
                (src / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            frame = np.zeros((3, 3, 3), dtype=np.uint8)
            with patch("cv2.VideoCapture") as capture:
                capture.return_value.read.side_effect = ([(True, frame)] * 10 + [(False, None)]) * 3
                export(src, dst, tool_only=True)
            decisions = Decisions(dst / "fast_rua/decisions.jsonl")
            self.assertEqual(decisions.supervised_indices(), [1])
            last = decisions.rows[-1]["messages"]
            self.assertNotIn("private", str(last))
            self.assertNotIn("omit", str(last))
            self.assertEqual(last[1], transcript[1])
            self.assertEqual([c["function"]["name"] for c in last[-1]["tool_calls"]], ["locate", "vla_act"])
            report = json.loads((dst / "conversion_report.json").read_text())
            self.assertEqual((report["sys2_rows"], report["trace_rows"]), (2, 3))
            self.assertEqual([h["decision_index"] for h in report["handoffs"]], [0, 1])
            self.assertEqual(report["handoffs"][0]["replay_span"], [0, 0])
            trace[1]["result"] = {"outcome": "localization_failed"}
            trace[1]["tool"] = calls[1]["function"]["name"] = "move_eef"
            for name, records in (("transcript", transcript), ("trace", trace)):
                (src / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            failed = Path(directory) / "failed"
            with patch("cv2.VideoCapture") as capture:
                capture.return_value.read.side_effect = ([(True, frame)] * 10 + [(False, None)]) * 3
                export(src, failed, tool_only=True)
            self.assertEqual(Decisions(failed / "fast_rua/decisions.jsonl").supervised_indices(), [])
            with self.assertRaisesRegex(ValueError, "non-thinking"):
                export(src, Path(directory) / "legacy")
