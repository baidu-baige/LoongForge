# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for configuration and stage-result validation."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

_TOOL_DIR = Path(__file__).resolve().parent.parent
if str(_TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOL_DIR))

from contracts.jobs import AnnotationJob, ScoreJob
from steps.annotation import (
    PreparedInputs,
    UPSTREAM_SOURCE_CLOCK,
    _check_tempseg_inputs,
    _StageSession,
    _tempseg_record,
    run_annotation,
)
from steps.config import WorkspaceConfig
from steps.rewarder import _completed_output, execute_rewarder_plan, prepare_rewarder_plan
from steps.upstream import REQUIRED_ANNOTATION_SIGNATURES, _annotation_api_problem, check_annotation_gpu
from steps.validate import (
    validate_annotation_record,
    validate_segmentation_consistency,
    validate_tempseg_record,
)


def _only(items: list) -> object:
    """Return the single element of ``items``; fail the test otherwise."""
    if len(items) != 1:
        raise AssertionError(f"expected exactly one item, got {len(items)}")
    (item,) = items
    return item


class WorkspaceConfigTests(unittest.TestCase):
    def test_config_keeps_interpreter_symlink_for_venv_identity(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            interpreter = root / "venv" / "bin" / "python"
            interpreter.parent.mkdir(parents=True)
            interpreter.symlink_to(sys.executable)
            other = root / "other-python"
            other.symlink_to(sys.executable)
            config = WorkspaceConfig(
                workspace=root,
                upstream_repo=root / "repo",
                annotation_python=interpreter,
                rewarder_python=other,
            )
            self.assertEqual(config.annotation_python, interpreter)
            self.assertNotEqual(config.annotation_python, config.rewarder_python)

    def test_environment_uses_official_cache_variable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            cache = root / "model-cache"
            with mock.patch.dict(os.environ, {"FLORA_MODEL_CACHE": str(cache)}):
                config = WorkspaceConfig.from_environment(root)
            self.assertEqual(config.model_cache, cache.resolve())

    def test_upstream_repo_override_moves_default_rewarder_python(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with mock.patch.dict(os.environ, {"FLORA_REPO": "", "FLORA_REWARDER_PYTHON": ""}):
                config = WorkspaceConfig.from_environment(root, upstream_repo=root / "other")
            self.assertEqual(config.upstream_repo, (root / "other").resolve())
            self.assertEqual(config.rewarder_python, (root / "other").resolve() / ".venv-rewarder/bin/python")

    def test_environment_keeps_upstream_cache_default_when_unset(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with mock.patch.dict(os.environ, {"FLORA_MODEL_CACHE": ""}):
                config = WorkspaceConfig.from_environment(temp_dir)
            self.assertIsNone(config.model_cache)


class ResultValidationTests(unittest.TestCase):
    def setUp(self):
        self.tempseg = {
            "schema_version": "flora_tempseg_v1",
            "episode_id": "ep1",
            "dataset": "demo",
            "duration_s": 10.0,
            "profile": "Human",
            "source_clock": UPSTREAM_SOURCE_CLOCK,
            "camera_roles": ["main"],
            "input_sha256": {"main": "a" * 64},
            "segments": [
                {"start_s": 0.0, "end_s": 4.0, "segmentation_provenance": "fine"},
                {"start_s": 3.0, "end_s": 9.0, "segmentation_provenance": "fine"},
            ],
        }
        self.annotation = {
            "schema_version": "flora_demo_annotation_v1",
            "id": "ep1",
            "dataset": "demo",
            "duration_s": 10.0,
            "profile": "Human",
            "segments": [
                {"start_s": 0.0, "end_s": 4.0, "caption": "拿取物体", "status": "complete"},
                {"start_s": 3.0, "end_s": 9.0, "caption": "拿取物体", "status": "complete"},
            ],
        }

    def test_overlapping_identical_segments_are_valid(self):
        validate_tempseg_record(self.tempseg)
        validate_annotation_record(self.annotation)
        validate_segmentation_consistency(self.tempseg, self.annotation)

    def test_captioner_must_keep_tempseg_boundaries(self):
        self.annotation["segments"][0]["end_s"] = 4.5
        with self.assertRaisesRegex(ValueError, "changed after TempSeg"):
            validate_segmentation_consistency(self.tempseg, self.annotation)

    def test_complete_caption_requires_text(self):
        self.annotation["segments"][0]["caption"] = ""
        with self.assertRaisesRegex(ValueError, "complete status but no caption"):
            validate_annotation_record(self.annotation)

    def test_upstream_noncomplete_status_is_preserved(self):
        self.annotation["segments"][0].update(
            caption="",
            status="unsupported_target_frames",
        )
        validate_annotation_record(self.annotation)

    def test_tempseg_record_missing_resume_field_is_rejected(self):
        for key in ("source_clock", "camera_roles", "profile", "input_sha256"):
            record = dict(self.tempseg)
            del record[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"field '{key}'"):
                validate_tempseg_record(record)

    def test_out_of_bounds_segment_is_rejected(self):
        self.tempseg["segments"][0]["end_s"] = 10.5
        with self.assertRaisesRegex(ValueError, "start_s < end_s"):
            validate_tempseg_record(self.tempseg)


class TempSegRecordTests(unittest.TestCase):
    def test_record_keeps_upstream_clock_without_absolute_paths(self):
        video = SimpleNamespace(duration_s=10.0, sha256="a" * 64)
        job = AnnotationJob(
            episode_id="ep1",
            dataset="demo",
            video=Path("/tmp/ep1.mp4"),
            source_start_s=2.5,
        )
        record = _tempseg_record(
            job,
            PreparedInputs({"main": video}, "Human"),
            [{"start_s": 0.0, "end_s": 4.0}],
            [],
            {"tempseg": "rev"},
            False,
        )
        self.assertEqual(record.get("source_clock"), UPSTREAM_SOURCE_CLOCK)
        self.assertEqual(record.get("source_start_s"), 2.5)
        self.assertNotIn("input_paths", record)

    def test_captioner_resume_rejects_changed_input_video(self):
        video = SimpleNamespace(duration_s=10.0, sha256="a" * 64)
        job = AnnotationJob(
            episode_id="ep1",
            dataset="demo",
            video=Path("/tmp/ep1.mp4"),
        )
        record = _tempseg_record(
            job,
            PreparedInputs({"main": video}, "Human"),
            [{"start_s": 0.0, "end_s": 4.0}],
            [],
            {"tempseg": "rev"},
            False,
        )
        changed = PreparedInputs(
            {"main": SimpleNamespace(duration_s=10.0, sha256="b" * 64)},
            "Human",
        )
        with self.assertRaisesRegex(ValueError, "input videos changed"):
            _check_tempseg_inputs(job, changed, record)

    def test_captioner_resume_rejects_changed_yam32(self):
        prepared = PreparedInputs({"main": SimpleNamespace(duration_s=10.0, sha256="a" * 64)}, "YAM")
        job = AnnotationJob(
            episode_id="ep1", dataset="demo", video=Path("/tmp/ep1.mp4"), profile="yam",
            left_wrist=Path("/tmp/l.mp4"), right_wrist=Path("/tmp/r.mp4"),
        )
        record = _tempseg_record(job, prepared, [{"start_s": 0.0, "end_s": 4.0}], [], {}, False)
        self.assertIs(record.get("yam32"), False)
        with self.assertRaisesRegex(ValueError, "yam32 changed"):
            _check_tempseg_inputs(replace(job, yam32=True), prepared, record)


class StageSessionTests(unittest.TestCase):
    def test_switching_models_drops_the_previous_one_before_loading(self):
        held_during_load = []

        class Session:
            def load(self, kind):
                held_during_load.append(stage._loaded)
                return (f"{kind}-model", "processor")

            def close(self):
                pass

        stage = _StageSession(Session())
        self.assertEqual(stage.load("tempseg"), ("tempseg-model", "processor"))
        stage.load("tempseg")
        stage.load("captioner")
        self.assertEqual(held_during_load, [None, None])


def _fake_upstream(loads: list[str], seen: list[dict]) -> SimpleNamespace:
    """Stand-in for the upstream annotation modules with the same call shapes."""

    class Session:
        def load(self, kind):
            loads.append(kind)
            return f"{kind}-model", "processor"

        def close(self):
            pass

    def inputs(video, profile, left_wrist, right_wrist, yam32, instruction):
        seen.append({"video": Path(video).name, "left_wrist": left_wrist, "right_wrist": right_wrist})
        return {"main": SimpleNamespace(duration_s=10.0, sha256=Path(video).stem.ljust(64, "0"))}, "YAM"

    def segment(videos, pool, session, instruction, progress):
        session.load("tempseg")
        return [{"start_s": 0.0, "end_s": 4.0, "metadata": {}}], [{}]

    def caption_single(videos, segments, profile, session, instruction, progress):
        session.load("captioner")
        return [dict(segment, caption="pick up the bowl", status="complete") for segment in segments], []

    return SimpleNamespace(
        api=SimpleNamespace(DataEnginePipeline=SimpleNamespace(_inputs=inputs)),
        models=SimpleNamespace(Session=Session),
        pipeline=SimpleNamespace(segment=segment, caption_single=caption_single),
        config=SimpleNamespace(PROFILE_POOLS={"YAM": "yam"}, MODELS={"tempseg": "rev"}),
    )


class RunAnnotationTests(unittest.TestCase):
    def test_fresh_run_loads_each_model_once_and_resume_skips(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = WorkspaceConfig(
                workspace=root,
                upstream_repo=root / "repo",
                annotation_python=Path(sys.executable),
                rewarder_python=root / "rewarder-python",
            )
            jobs = [
                AnnotationJob(
                    episode_id=f"ep{index}",
                    dataset="libero_long",
                    video=root / f"agentview_{index}.mp4",
                    wrist=root / f"eye_in_hand_{index}.mp4",
                    profile="yam",
                )
                for index in range(2)
            ]
            loads: list[str] = []
            seen: list[dict] = []
            output = root / "out"
            with mock.patch(
                "steps.annotation.load_annotation_modules",
                return_value=_fake_upstream(loads, seen),
            ), mock.patch("steps.annotation.check_annotation_gpu"):
                summary = run_annotation(config, jobs, output)
            self.assertEqual(summary, {"tempseg": 2, "captioner": 2, "skipped": 0})
            self.assertEqual(loads, ["tempseg", "captioner"])
            self.assertEqual(
                seen,
                [{"video": f"agentview_{index}.mp4", "left_wrist": None, "right_wrist": None}
                 for index in range(2)],
            )
            record = json.loads((output / "annotations" / "ep0.json").read_text(encoding="utf-8"))
            self.assertEqual(record.get("camera_roles"), ["main"])
            self.assertEqual(record.get("unused_camera_roles"), ["wrist"])

            with mock.patch("steps.annotation.load_annotation_modules") as loader:
                summary = run_annotation(config, jobs, output)
            loader.assert_not_called()
            self.assertEqual(summary, {"tempseg": 0, "captioner": 0, "skipped": 4})

            # A TempSeg result recomputed for other inputs, even with the same
            # boundaries, must not keep the old captions.
            tempseg_path = output / "tempseg" / "ep1.json"
            original = tempseg_path.read_text(encoding="utf-8")
            changes = {
                "boundaries": lambda record: _only(record.get("segments", [])).update(end_s=5.0),
                "input_sha256": lambda record: record.update(input_sha256={"main": "f" * 64}),
                "profile": lambda record: record.update(profile="DEX"),
            }
            for name, change in changes.items():
                tempseg = json.loads(original)
                change(tempseg)
                tempseg_path.write_text(json.dumps(tempseg), encoding="utf-8")
                with self.subTest(change=name), self.assertRaisesRegex(ValueError, "stale against"):
                    run_annotation(config, jobs, output)

    def test_missing_gpu_fails_before_any_model_load(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = WorkspaceConfig(
                workspace=root,
                upstream_repo=root / "repo",
                annotation_python=Path(sys.executable),
                rewarder_python=root / "rewarder-python",
            )
            loads: list[str] = []
            probed: list[dict] = []
            job = AnnotationJob(episode_id="ep0", dataset="libero_long", video=root / "a.mp4", profile="yam")
            with mock.patch(
                "steps.annotation.load_annotation_modules", return_value=_fake_upstream(loads, probed)
            ), mock.patch(
                "steps.annotation.check_annotation_gpu", side_effect=RuntimeError("needs CUDA")
            ), self.assertRaisesRegex(RuntimeError, "needs CUDA"):
                run_annotation(config, [job], root / "out")
            self.assertEqual(loads, [])
            # The GPU check runs before the (slow) input probe.
            self.assertEqual(probed, [])
            self.assertFalse((root / "out" / "tempseg").exists())

    def test_bad_input_fails_before_any_model_load(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = WorkspaceConfig(
                workspace=root,
                upstream_repo=root / "repo",
                annotation_python=Path(sys.executable),
                rewarder_python=root / "rewarder-python",
            )
            loads: list[str] = []
            upstream = _fake_upstream(loads, [])

            def reject_long(video, **kwargs):
                raise ValueError("Video exceeds 120 seconds or 7200 frames.")

            upstream.api.DataEnginePipeline._inputs = reject_long
            job = AnnotationJob(episode_id="ep_long", dataset="human1m", video=root / "long.mp4")
            with mock.patch("steps.annotation.load_annotation_modules", return_value=upstream), \
                    mock.patch("steps.annotation.check_annotation_gpu"), \
                    self.assertRaisesRegex(ValueError, "ep_long: Video exceeds 120 seconds"):
                run_annotation(config, [job], root / "out")
            self.assertEqual(loads, [])


def _rewarder_config(root: Path) -> WorkspaceConfig:
    """Config pinned to ``root`` so host FLORA_* variables cannot redirect it."""
    return replace(
        WorkspaceConfig.from_environment(root),
        upstream_repo=root / "repo",
        rewarder_python=Path(sys.executable),
        offline=False,
    )


def _one_job_plan(config: WorkspaceConfig, root: Path) -> dict:
    """Plan one outcome job over an empty placeholder video."""
    video = root / "ep.mp4"
    video.touch()
    return prepare_rewarder_plan(
        config, [ScoreJob(episode_id="ep0", dataset="d", task="t", videos=(video,))], root / "run", mode="outcome"
    )


class RewarderResumeTests(unittest.TestCase):
    def test_completed_output_must_match_planned_ids(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "gpu0.jsonl"
            path.write_text('{"id": "a"}\n{"id": "b"}\n', encoding="utf-8")
            self.assertTrue(_completed_output(path, ["b", "a"]))
            self.assertFalse(_completed_output(path, ["a", "c"]))
            path.write_text('{"id": "a"}\n{broken\n', encoding="utf-8")
            self.assertFalse(_completed_output(path, ["a", "b"]))

    def test_execute_uses_planned_command_and_overwrite_clears_partial(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            # Fake upstream module with the same --jobs/--output contract.
            module = root / "repo" / "rewarder" / "batch_utils" / "terminal_reward.py"
            module.parent.mkdir(parents=True)
            module.write_text(
                "import json, sys\n"
                "args = dict(zip(sys.argv[1::2], sys.argv[2::2]))\n"
                "rows = [json.loads(line) for line in open(args['--jobs'])]\n"
                "with open(args['--output'], 'w') as f:\n"
                "    f.writelines(json.dumps({'id': r['id'], 'model': args['--model']}) + '\\n' for r in rows)\n",
                encoding="utf-8",
            )
            video = root / "ep.mp4"
            video.touch()
            with mock.patch.dict(os.environ, {"FLORA_REWARDER_REPO": "local/rewarder"}):
                config = _rewarder_config(root)
            jobs = [ScoreJob(episode_id=f"ep{i}", dataset="libero_long", task="t", videos=(video,)) for i in range(2)]
            plan = prepare_rewarder_plan(config, jobs, root / "run", mode="outcome")
            self.assertEqual(plan.get("model"), "local/rewarder")
            shard = _only(plan.get("shards", []))
            self.assertEqual(shard.get("command", [])[1:4], ["-B", "-m", "rewarder.batch_utils.terminal_reward"])

            output = Path(shard.get("output_file"))
            partial = output.with_suffix(".jsonl.partial")
            partial.write_text("{}\n", encoding="utf-8")
            with mock.patch("steps.rewarder.check_rewarder_gpu"):
                with self.assertRaisesRegex(FileExistsError, "failed run"):
                    execute_rewarder_plan(config, plan)
                self.assertEqual(execute_rewarder_plan(config, plan, overwrite=True), {"executed": 1, "skipped": 0})
                self.assertFalse(partial.exists())
                rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(
                    rows, [{"id": "ep0", "model": "local/rewarder"}, {"id": "ep1", "model": "local/rewarder"}]
                )
                self.assertEqual(execute_rewarder_plan(config, plan), {"executed": 0, "skipped": 1})

                # Re-planning with another flag rewrites plan.json; old scores must not be reused.
                changed = prepare_rewarder_plan(config, jobs, root / "run", mode="outcome", with_rationale=True)
                with self.assertRaisesRegex(FileExistsError, "model or flags changed"):
                    execute_rewarder_plan(config, changed)
                self.assertEqual(execute_rewarder_plan(config, changed, overwrite=True), {"executed": 1, "skipped": 0})
                self.assertEqual(execute_rewarder_plan(config, changed), {"executed": 0, "skipped": 1})

                # Output without a command record (e.g. from an older run) is not trusted either.
                Path(str(output) + ".command.json").unlink()
                with self.assertRaisesRegex(FileExistsError, "model or flags changed"):
                    execute_rewarder_plan(config, changed)

    def test_gpu_check_runs_before_launch_and_reports_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = _rewarder_config(root)
            plan = _one_job_plan(config, root)
            cases = [
                (0, '{"error": "no GPU is visible"}', "needs a GPU"),
                (0, '{"free_gib": 31.5, "need_gib": 70.4}', "needs 70.4 GiB free on CUDA_VISIBLE_DEVICES=3, found 31.5"),
                (0, '{"free_gib": 31.5}', r"probe failed \(CUDA_VISIBLE_DEVICES=3\): unexpected output"),
                (0, "[1, 2]", "probe failed"),
                (1, '{"free_gib": 90, "need_gib": 70}', r"probe failed \(CUDA_VISIBLE_DEVICES=3\): Traceback"),
            ]
            for code, stdout, message in cases:
                probe = subprocess.CompletedProcess([], code, stdout=stdout + "\n", stderr="Traceback" if code else "")
                with self.subTest(stdout=stdout, code=code), \
                        mock.patch("steps.upstream.subprocess.run", return_value=probe), \
                        mock.patch("steps.rewarder.subprocess.Popen") as popen, \
                        self.assertRaisesRegex(RuntimeError, message):
                    execute_rewarder_plan(config, plan, gpu_ids=[3])
                popen.assert_not_called()

    def test_plan_and_gpu_ids_are_validated_before_launch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = _rewarder_config(root)
            video = root / "ep.mp4"
            video.touch()
            jobs = [ScoreJob(episode_id=f"ep{i}", dataset="d", task="t", videos=(video,)) for i in range(2)]
            plan = prepare_rewarder_plan(config, jobs, root / "run", mode="outcome", shard_count=2)
            cases = [
                (plan, None, "--gpu-ids is required"),
                (plan, [0, 0], "must not repeat"),
                (plan, [0], "count must match"),
                ({"shards": []}, None, "no valid shards"),
                ({"shards": [{"ids": ["ep0"]}]}, None, "no valid shards"),
            ]
            for candidate, gpu_ids, message in cases:
                with self.subTest(message=message, gpu_ids=gpu_ids), \
                        mock.patch("steps.rewarder.check_rewarder_gpu") as check, \
                        self.assertRaisesRegex(ValueError, message):
                    execute_rewarder_plan(config, candidate, gpu_ids=gpu_ids)
                check.assert_not_called()


class UpstreamApiCheckTests(unittest.TestCase):
    def test_reports_missing_symbols_and_parameters(self):
        parameters = {name: list(required) for name, required in REQUIRED_ANNOTATION_SIGNATURES.items()}
        self.assertIsNone(_annotation_api_problem(parameters, True, True))
        self.assertIn("_inputs", _annotation_api_problem(parameters, False, True))
        self.assertIn("Session", _annotation_api_problem(parameters, True, False))
        parameters["segment"] = ["videos", "pools", "session", "instruction", "progress"]
        self.assertIn("['pool']", _annotation_api_problem(parameters, True, True))

    def test_annotation_gpu_check_requires_whole_gpus(self):
        def fake_torch(available: bool, gpus: list[tuple[float, float]]) -> SimpleNamespace:
            """``gpus`` holds (free GiB, total GiB) per visible device."""
            return SimpleNamespace(cuda=SimpleNamespace(
                is_available=lambda: available,
                device_count=lambda: len(gpus),
                mem_get_info=lambda index: tuple(int(value * 1024**3) for value in gpus[index]),
            ))

        cases = [
            (fake_torch(False, []), "no GPU is visible"),
            (fake_torch(True, [(31.5, 80.0)]), r"cuda:0 has 31\.5 of 80\.0 GiB free"),
            # Eight shared GPUs: plenty in total, but upstream puts TempSeg whole on cuda:0.
            (fake_torch(True, [(32.0, 80.0)] * 8), r"cuda:0 has 32\.0 of 80\.0 GiB free"),
            # Captioner is spread over every visible GPU, so a busy second GPU also fails.
            (fake_torch(True, [(79.0, 80.0), (31.5, 80.0)]), r"but cuda:1 has 31\.5 of 80\.0 GiB free"),
            (fake_torch(True, [(39.5, 40.0)]), r"needs >= 75 GiB of GPU memory across visible GPUs, found 40\.0"),
        ]
        for torch_module, message in cases:
            with self.subTest(message=message), mock.patch.dict(sys.modules, {"torch": torch_module}), \
                    self.assertRaisesRegex(RuntimeError, message):
                check_annotation_gpu()
        for gpus in ([(79.0, 80.0)], [(70.0, 80.0), (79.0, 80.0)], [(39.5, 40.0), (39.5, 40.0)]):
            with self.subTest(gpus=gpus), mock.patch.dict(sys.modules, {"torch": fake_torch(True, gpus)}):
                check_annotation_gpu()


if __name__ == "__main__":
    unittest.main()
