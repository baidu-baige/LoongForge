# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
"""Standard-library-only scope/reuse tests; no GPU or production imports."""

import contextlib
import copy
import fcntl
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock


DIRECTORY = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, DIRECTORY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


regression = load("fp8_five_scene_regression")
report = load("fp8_five_scene_report")


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="f8")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.tree = self.base / "tree"
        self.root = self.base / "run"
        self.tree.mkdir()
        self.root.mkdir()
        for model, script in regression.SCRIPTS.items():
            path = self.tree / "examples/embodied" / model / script
            path.parent.mkdir(parents=True)
            path.touch()
        self.args = regression.parser().parse_args([
            "--framework-tree", str(self.tree), "--output-root", str(self.root),
            "--steps", "1", "--models", "fastwam", "pi05", "xvla", "--controls-only"])
        self.args.assets_root = self.base / "assets"

    def checkpoint(self, path, step, packed):
        path.mkdir(parents=True)
        (path / "resume_meta.json").write_text(json.dumps({
            "completed_steps": step, "world_size": 8, "ckpt_format": "safetensors"}))
        header = {}
        for i in range(packed):
            header[f"w{i}.fp8_data"] = {"dtype": "U8"}
            header[f"w{i}.fp8_scale_inv"] = {"dtype": "F32"}
        raw = json.dumps(header).encode()
        (path / "model.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw)
        (path / "training_state.pt").write_bytes(b"offline fixture")

    def case(self, model, scene):
        row, _ = regression.build_case(self.args, model, scene, 0)
        out = Path(row["output"])
        out.mkdir(parents=True)
        source = Path(row["source_checkpoint"]) if row["source_checkpoint"] else None
        if source:
            row["source_evidence"] = regression.checkpoint_evidence(
                source, self.root, 1, regression.COUNTS[model] if row["source_scene"] == regression.SCENES[2] else 0)
        if scene == regression.SCENES[4]:
            shutil.copytree(source, row["resume_checkpoint"])
            row["resume_copy_evidence"] = regression.checkpoint_evidence(
                row["resume_checkpoint"], self.root, 1, regression.COUNTS[model])
        end = row["new_step_end"]
        primary = scene in regression.SCENES[2:]
        self.checkpoint(out / "checkpoints" / f"steps_{end}", end,
                        regression.COUNTS[model] if primary else 0)
        markers = []
        if scene in regression.SCENES[1:]:
            markers.append(f"FP8 Linear replacement summary: backend=te original_linear=999 fp8_linear={regression.COUNTS[model]}")
        if primary:
            markers.append("fp8_weight_master_dtype=native; training_dtype=bfloat16; coverage=FP8-only")
        if source and scene != regression.SCENES[4]:
            command = row["command"]
            markers.append("loading pretrained: " + command[command.index("--pretrained-checkpoint") + 1])
        if scene in (regression.SCENES[3], regression.CONTROLS[1]):
            markers.append(f"FP8 load verified: {regression.COUNTS[model]} packed weights mapped and equal to checkpoint")
        if scene == regression.SCENES[4]:
            markers += ["Resume model load verified:", "optimizer resumed successfully",
                        "scheduler resumed successfully", "optimizer/scheduler/RNG state restored",
                        "RNG state resumed successfully", row["resume_checkpoint"]]
        markers.append(f"iteration {end}/{end} | global batch size: 64 | loss: 1 | grad norm: 2 | elapsed time per iteration (ms): 10 |")
        Path(row["log"]).write_text("\n".join(markers))
        sample = {"gpu": [{"index": i, "used_mib": 100} for i in range(8)],
                  "host": {"training_session_rss_sum_kib": 10}, "foreign_gpu_pids": []}
        Path(row["samples_log"]).write_text(json.dumps(sample) + "\n")
        row["sampling"] = regression.sampler_summary(row["samples_log"])
        row["metrics"], row["evidence"] = regression.validate_run(row, model, scene, 1, self.root)
        row.update(status="PASS", exitcode=0, performance_comparable=True)
        return row

    def state(self, models=None):
        models = models or self.args.models
        state = {"schema_version": 1, "framework_tree": str(self.tree),
                 "output_root": str(self.root), "steps": 1,
                 **regression.scope_fields(models, 1, False),
                 "matrix": {}, "controls": {m: {} for m in models}}
        for model in models:
            state["matrix"][model] = {s: self.case(model, s) for s in regression.SCENES}
        return state

    def jobs(self):
        return [(m, s, *regression.build_case(self.args, m, s, i))
                for i, (m, s) in enumerate((m, s) for m in self.args.models for s in regression.CONTROLS)]

    def write_state(self, state):
        path = self.root / "matrix.json"
        path.write_text(json.dumps(state))
        return path

    def test_cli_defaults_subset_and_no_gpu_dry_run(self):
        default = regression.parser().parse_args([
            "--framework-tree", str(self.tree), "--output-root", str(self.root)])
        self.assertEqual(default.models, list(regression.COUNTS))
        for models, controls, expected in (
                (list(regression.COUNTS), False, 20),
                (["fastwam", "pi05", "xvla"], True, 15),
                (["gr00t_n1_7"], True, 5)):
            argv = ["harness", "--framework-tree", str(self.tree),
                    "--output-root", str(self.base / "fresh"), "--models", *models, "--dry-run"]
            if controls:
                argv.append("--companion-controls")
            output = io.StringIO()
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(output), \
                    mock.patch.object(regression, "smi", side_effect=AssertionError("GPU query")), \
                    mock.patch.object(regression.subprocess, "run", side_effect=AssertionError("import/train")):
                self.assertEqual(regression.main(), 0)
            state = json.loads(output.getvalue())
            self.assertEqual(list(state["matrix"]), models)
            self.assertEqual(list(state["controls"]), models)
            self.assertEqual(state["expected_main_cases"], expected)
            self.assertEqual(state["expected_control_cases"], 2 * len(models) if controls else 0)
            self.assertFalse((self.tree / ".fp8_regression.lock").exists())
            self.assertFalse((self.base / "fresh").exists())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            regression.parser().parse_args([
                "--framework-tree", str(self.tree), "--output-root", str(self.root),
                "--models", "unknown"])
        argv = ["harness", "--framework-tree", str(self.tree),
                "--output-root", str(self.root), "--models", "xvla", "--controls-only", "--dry-run"]
        output = io.StringIO()
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(output), \
                mock.patch.object(regression, "smi", side_effect=AssertionError("GPU query")), \
                mock.patch.object(regression, "prepare_controls_only", side_effect=AssertionError("dry-run audit")):
            self.assertEqual(regression.main(), 0)
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["matrix"], {"xvla": {}})
        self.assertEqual(len(plan["controls"]["xvla"]), 2)
        self.assertFalse(plan["reused_maincases"]["independently_verified"])

    def test_fastwam_logger_contract_and_socket_guard_without_pytest(self):
        log = self.base / "train.log"
        log.write_text(
            "iteration 1/20 | global batch size: 64 | "
            "loss video: 3.605805E-01 | loss action: 1.238908E+00 | "
            "loss scale: 1.0 | grad norm: 2.0 | "
            "elapsed time per iteration (ms): 2300 | number of nan iterations: 0 |\n")
        metrics = regression.parse_metrics(log)
        self.assertEqual(metrics[0]["loss_video"], 0.3605805)
        self.assertEqual(metrics[0]["loss_action"], 1.238908)
        row = {"status": "PASS", "output": str(self.base), "optimizer": "TorchFusedAdamW",
               "metrics": metrics, "performance_comparable": True}
        summary = report.summarize(row, 5)
        self.assertIn("loss_action", summary["curve_statistics"])
        self.assertNotIn("loss_scale", summary["curve_statistics"])
        self.assertEqual(report.comparison(row, row, "logger contract")
                         ["observed_relative_error"]["loss_video"]["max"], 0)
        regression.validate_ipc_tmp_path("/dev/shm/lf125_v6/gr00t_n1_7/s4_loadfp8_nonresume/tmp")
        with self.assertRaisesRegex(ValueError, "TMPDIR too long"):
            regression.validate_ipc_tmp_path("/dev/shm/" + "x" * 80 + "/tmp")

    def test_reuse_preserves_historical_mains_and_report_scope(self):
        state = self.state()
        state["matrix"]["gr00t_n1_7"] = {"s3_loadbf16_fp8": {"status": "FAIL", "error": "historical"}}
        original = copy.deepcopy(state["matrix"])
        path = self.write_state(state)
        raw = path.read_bytes()
        reused = regression.prepare_controls_only(self.args, self.jobs())
        self.assertEqual(reused["matrix"], original)
        self.assertEqual(path.read_bytes(), raw)  # helper never writes results
        self.assertEqual(reused["reused_maincases"]["source_matrix_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(len(reused["reused_maincases"]["cases"]), 15)
        self.assertEqual(reused["expected_main_cases"], 15)
        for model in self.args.models:
            for scene in regression.CONTROLS:
                reused["controls"][model][scene] = self.case(model, scene)
        result = report.make_report(reused, 5)
        self.assertEqual(set(result["models"]), set(self.args.models))
        self.assertEqual(result["completion"]["main_passed"], 15)
        self.assertEqual(result["completion"]["controls_passed"], 6)
        self.assertEqual(result["original_output_root"], str(self.root))
        self.assertTrue(report.audit_local(reused, self.root)["passed"])
        self.assertEqual(reused["matrix"], original)

    def test_legacy_defaults_full20_and_isolated_groot(self):
        state = self.state(list(regression.COUNTS))
        state.pop("selected_models")
        self.assertEqual(report.make_report(state, 5)["completion"]["main_expected"], 20)
        state.update(regression.scope_fields(["gr00t_n1_7"], 1, True))
        state["controls"]["gr00t_n1_7"] = {s: self.case("gr00t_n1_7", s) for s in regression.CONTROLS}
        result = report.make_report(state, 5)
        self.assertEqual(list(result["models"]), ["gr00t_n1_7"])
        self.assertEqual(result["completion"]["main_passed"], 5)
        self.assertEqual(result["completion"]["controls_passed"], 2)
        self.assertTrue(report.audit_local(state, self.root)["passed"])
        row, _ = regression.build_case(self.args, "gr00t_n1_7", regression.SCENES[1], 0)
        self.assertEqual(regression.COUNTS["gr00t_n1_7"], 72)
        self.assertIn(regression.GROOT_FFN_PATTERNS, row["command"])

    def test_reject_metadata_failed_main_command_assets_runtime_and_stored_evidence(self):
        good = self.state()
        for key, value in (("framework_tree", "/wrong"), ("output_root", "/wrong"), ("steps", 20)):
            bad = copy.deepcopy(good)
            bad[key] = value
            self.write_state(bad)
            with self.assertRaises(ValueError):
                regression.prepare_controls_only(self.args, self.jobs())
        for key, value in (
                ("status", "FAIL"), ("exitcode", 1), ("command", ["bash", "old"]),
                ("asset_environment", {}), ("runtime_environment", {}),
                ("metrics", []), ("evidence", {}), ("sampling", {}),
                ("log", str(self.base / "foreign.log"))):
            bad = copy.deepcopy(good)
            bad["matrix"]["fastwam"][regression.SCENES[0]][key] = value
            self.write_state(bad)
            with self.assertRaises((ValueError, KeyError)):
                regression.prepare_controls_only(self.args, self.jobs())
        self.write_state(good)
        self.args.master_port += 500
        self.assertTrue(regression.prepare_controls_only(self.args, self.jobs())["reused_maincases"]["independently_verified"])

    def test_reject_changed_actual_log_checkpoint_sampling_and_missing_main(self):
        good = self.state()
        path = self.write_state(good)
        row = good["matrix"]["fastwam"][regression.SCENES[0]]
        for artifact in (Path(row["log"]), Path(row["samples_log"]),
                         Path(row["evidence"]["checkpoint"]) / "resume_meta.json"):
            raw = artifact.read_bytes()
            artifact.write_text("{}\n")
            with self.assertRaises((ValueError, KeyError)):
                regression.prepare_controls_only(self.args, self.jobs())
            artifact.write_bytes(raw)
        bad = copy.deepcopy(good)
        del bad["matrix"]["pi05"][regression.SCENES[4]]
        self.write_state(bad)
        with self.assertRaises(KeyError):
            regression.prepare_controls_only(self.args, self.jobs())
        self.assertFalse(report.audit_local(bad, self.root)["passed"])
        self.assertTrue(path.exists())

    def test_reject_old_groot_target_and_invalid_source_or_resume_evidence(self):
        good = self.state(["gr00t_n1_7"])
        self.args.models = ["gr00t_n1_7"]
        self.write_state(good)
        row = good["matrix"]["gr00t_n1_7"][regression.SCENES[1]]
        legacy = copy.deepcopy(good)
        command = legacy["matrix"]["gr00t_n1_7"][regression.SCENES[1]]["command"]
        index = command.index("--fp8-module-patterns")
        del command[index:index + 2]
        self.write_state(legacy)
        with self.assertRaisesRegex(ValueError, "command"):
            regression.prepare_controls_only(self.args, self.jobs())
        self.write_state(good)
        log = Path(row["log"])
        original = log.read_text()
        log.write_text(original.replace("fp8_linear=72", "fp8_linear=192"))
        with self.assertRaisesRegex(ValueError, "conversion count"):
            regression.prepare_controls_only(self.args, self.jobs())
        log.write_text(original)
        for scene, key in ((regression.SCENES[2], "source_evidence"),
                           (regression.SCENES[4], "resume_copy_evidence")):
            bad = copy.deepcopy(good)
            bad["matrix"]["gr00t_n1_7"][scene][key] = {}
            self.write_state(bad)
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                regression.prepare_controls_only(self.args, self.jobs())

    def test_reject_any_control_output_or_row(self):
        state = self.state()
        path = self.write_state(state)
        raw = path.read_bytes()
        jobs = self.jobs()
        out = Path(jobs[-1][2]["output"])
        out.mkdir()
        with self.assertRaises(FileExistsError):
            regression.prepare_controls_only(self.args, jobs)
        out.rmdir()
        out.symlink_to(self.base / "missing")
        with self.assertRaises(FileExistsError):
            regression.prepare_controls_only(self.args, jobs)
        out.unlink()
        state["controls"]["fastwam"][regression.CONTROLS[0]] = {"status": "PENDING"}
        self.write_state(state)
        with self.assertRaises(ValueError):
            regression.prepare_controls_only(self.args, jobs)
        self.assertNotEqual(path.read_bytes(), raw)  # only our explicit fixture write
        self.assertFalse(out.exists())

    def test_untouched_control_plans_are_not_executed_reuse(self):
        state = self.state()
        jobs = self.jobs()
        for model, scene, row, _ in jobs:
            state["controls"][model][scene] = copy.deepcopy(row)
        self.write_state(state)
        reused = regression.prepare_controls_only(self.args, jobs)
        self.assertEqual(reused["expected_control_cases"], 6)
        state["controls"]["fastwam"][regression.CONTROLS[0]]["started"] = 1
        self.write_state(state)
        with self.assertRaises(ValueError):
            regression.prepare_controls_only(self.args, jobs)

    def test_controls_only_coordinator_runs_only_controls_and_report_exits_subset(self):
        state = self.state()
        state["matrix"]["gr00t_n1_7"] = {"s3_loadbf16_fp8": {"status": "FAIL"}}
        original = copy.deepcopy(state["matrix"])
        self.write_state(state)
        calls = []

        def run(args, model, scene, row, env, current, save):
            self.assertIn(scene, regression.CONTROLS)
            with (self.tree / ".fp8_regression.lock").open("a+") as challenger:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(challenger, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(current["matrix"], original)
            row.update(self.case(model, scene))
            calls.append((model, scene))
            save()

        argv = ["harness", "--framework-tree", str(self.tree), "--output-root", str(self.root),
                "--steps", "1", "--models", *self.args.models, "--controls-only",
                "--assets-root", str(self.args.assets_root)]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(regression, "run_case", side_effect=run), \
                mock.patch.object(regression, "smi", side_effect=AssertionError("GPU query")), \
                mock.patch.object(regression.subprocess, "run", side_effect=AssertionError("unselected GR00T import")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(regression.main(), 0)
        self.assertEqual(len(calls), 6)
        saved = json.loads((self.root / "matrix.json").read_text())
        self.assertEqual(saved["matrix"], original)
        with mock.patch.object(sys, "argv", ["report", "--output-root", str(self.root), "--audit-artifacts"]), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(report.main(), 0)
        result = json.loads((self.root / "report.json").read_text())
        self.assertEqual(result["completion"]["main_expected"], 15)
        self.assertTrue(result["artifact_audit"]["passed"])
        # A completed controls-only run is never partially/fully reused.
        with self.assertRaises(FileExistsError):
            regression.prepare_controls_only(self.args, self.jobs())

    def test_coordinator_lock_precedes_reuse_and_modification(self):
        state = self.state()
        path = self.write_state(state)
        raw = path.read_bytes()
        argv = ["harness", "--framework-tree", str(self.tree), "--output-root", str(self.root),
                "--steps", "1", "--models", *self.args.models, "--controls-only"]
        with (self.tree / ".fp8_regression.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(regression, "prepare_controls_only") as prepare:
                with self.assertRaisesRegex(RuntimeError, "coordinator"):
                    regression.main()
                prepare.assert_not_called()
        self.assertEqual(path.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()
