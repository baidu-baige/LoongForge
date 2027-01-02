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
from steps import file_sha256
from steps.annotation import (
    STAGES,
    PreparedInputs,
    UPSTREAM_SOURCE_CLOCK,
    _check_tempseg_inputs,
    _StageSession,
    _tempseg_record,
    run_annotation,
)
from steps.config import WorkspaceConfig
from steps.rewarder import execute_rewarder_plan, prepare_rewarder_plan
from steps.upstream import (
    REQUIRED_ANNOTATION_SIGNATURES,
    VERIFIED_UPSTREAM_COMMIT,
    UpstreamCompatibilityError,
    _annotation_api_problem,
    check_annotation_gpu,
    check_upstream_commit,
)
from steps.validate import (
    rewarder_record_problem,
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
        # Upstream media.probe records the SHA-256 of the file bytes.
        return {"main": SimpleNamespace(duration_s=10.0, sha256=file_sha256(Path(video)))}, profile.upper()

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
            for index in range(2):
                (root / f"agentview_{index}.mp4").write_bytes(f"agentview {index}".encode())
            jobs = [
                AnnotationJob(
                    episode_id=f"ep{index}",
                    dataset="libero_long",
                    video=root / f"agentview_{index}.mp4",
                    wrist=root / f"eye_in_hand_{index}.mp4",
                    profile="yam",
                    instruction="pick up the bowl",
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

            # Same episode id, other inputs: cached results must not be reused,
            # for every stage (reviewer case: video, instruction or profile).
            changed_video = root / "agentview_1_recut.mp4"
            changed_video.write_bytes(b"another cut of episode 1")
            changed_jobs = {
                "input videos changed": replace(jobs[1], video=changed_video),
                "instruction changed": replace(jobs[1], instruction="put the bowl in the sink"),
                "profile changed": replace(jobs[1], profile="dex"),
            }
            for message, job in changed_jobs.items():
                for stage in STAGES:
                    with self.subTest(change=message, stage=stage), \
                            mock.patch("steps.annotation.load_annotation_modules") as loader, \
                            self.assertRaisesRegex(ValueError, rf"ep1\.json is stale: {message}"):
                        run_annotation(config, [jobs[0], job], output, stage=stage)
                    loader.assert_not_called()

            # A TempSeg result recomputed with other boundaries must not keep the old captions.
            tempseg_path = output / "tempseg" / "ep1.json"
            tempseg = json.loads(tempseg_path.read_text(encoding="utf-8"))
            _only(tempseg.get("segments", []))["end_s"] = 5.0
            tempseg_path.write_text(json.dumps(tempseg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "stale against"):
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


def _outcome_record(job_id: str, task: str, **changes: object) -> dict:
    """A record shaped like upstream ``terminal_reward.py`` output."""
    record = {
        "id": job_id, "task": task, "score": 4, "expected_score": 3.9, "progress": 0.725,
        "probabilities": {"1": 0.0, "2": 0.01, "3": 0.09, "4": 0.89, "5": 0.01},
        "rationale": None, "duration_s": 6.5, "sampled_frames": 64, "output": "Score: 4",
    }
    record.update(changes)
    return record


def _dense_record(job_id: str, task: str, **changes: object) -> dict:
    """A record shaped like upstream ``dense_reward.py`` output (two 16 s clips, one unparsed)."""
    record = {
        "id": job_id, "task": task, "fps": 30.0, "num_frames": 300, "duration_s": 10.0,
        "worst_score": 2, "mean_score": 2.9, "fraction": {"failure": 0.0, "suboptimal": 0.1, "normal": 0.9},
        "segments": [{"start_s": 0.0, "end_s": 9.0, "score": 3}, {"start_s": 9.0, "end_s": 10.0, "score": 2}],
        "per_second": [3] * 9 + [2],
        "clips": [{"start_s": 0.0, "end_s": 10.0, "valid": True}, {"start_s": 0.0, "end_s": 10.0, "valid": False}],
        "invalid_clips": 1,
    }
    record.update(changes)
    return record


# Fake upstream Rewarder CLI with the real --jobs/--output contract; FAKE_REWARDER_SCORE
# overrides the outcome score so a test can make it emit an invalid record.
_FAKE_REWARDER = """\
import json, os, sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
rows = [json.loads(line) for line in open(args['--jobs'])]
score = int(os.environ.get('FAKE_REWARDER_SCORE', '4'))
record = {RECORD}
with open(args['--output'], 'w') as f:
    for row in rows:
        f.write(json.dumps(dict(record, id=row['id'], task=row['task'], model=args['--model'],
                                **({'score': score} if 'score' in record else {}),
                                **({'rationale': 'grasped and placed'} if '--with-rationale' in sys.argv else {}))) + '\\n')
"""


def _install_fake_rewarder(root: Path) -> None:
    package = root / "repo" / "rewarder" / "batch_utils"
    package.mkdir(parents=True)
    for module, record in (("terminal_reward", _outcome_record("x", "x")), ("dense_reward", _dense_record("x", "x"))):
        (package / f"{module}.py").write_text(_FAKE_REWARDER.replace("{RECORD}", repr(record)), encoding="utf-8")


class RewarderRecordTests(unittest.TestCase):
    def test_outcome_protocol(self):
        self.assertIsNone(rewarder_record_problem("outcome", _outcome_record("ep", "t")))
        cases = {
            "score must be": {"score": 7},
            "probabilities must": {"probabilities": {"4": 1.0}},
            "expected_score": {"expected_score": None},
            "progress must": {"progress": 1.5},
        }
        for message, change in cases.items():
            with self.subTest(message=message):
                self.assertIn(message, rewarder_record_problem("outcome", _outcome_record("ep", "t", **change)))
        self.assertIn("rationale is missing", rewarder_record_problem(
            "outcome", _outcome_record("ep", "t"), with_rationale=True))

    def test_dense_protocol(self):
        self.assertIsNone(rewarder_record_problem("dense", _dense_record("ep", "t")))
        cases = {
            "num_frames": {"num_frames": 0},
            "per_second": {"per_second": [3, 4]},
            "segments must": {"segments": [{"score": 0}]},
            "invalid_clips must": {"invalid_clips": 0},
        }
        for message, change in cases.items():
            with self.subTest(message=message):
                self.assertIn(message, rewarder_record_problem("dense", _dense_record("ep", "t", **change)))
        self.assertIn("frame_scores", rewarder_record_problem("dense", _dense_record("ep", "t"), frame_scores=True))
        self.assertIsNone(rewarder_record_problem(
            "dense", _dense_record("ep", "t", frame_scores=[3] * 300), frame_scores=True))


@mock.patch("steps.rewarder.check_upstream_commit")
class RewarderResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        _install_fake_rewarder(self.root)
        self.video = self.root / "ep.mp4"
        self.video.write_bytes(b"episode video")
        with mock.patch.dict(os.environ, {"FLORA_REWARDER_REPO": "local/rewarder"}):
            self.config = _rewarder_config(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def _plan(self, mode: str = "outcome", task: str = "t", **flags: bool) -> dict:
        jobs = [ScoreJob(episode_id=f"ep{i}", dataset="libero_long", task=task, videos=(self.video,)) for i in range(2)]
        return prepare_rewarder_plan(self.config, jobs, self.root / "run", mode=mode, **flags)

    def _execute(self, plan: dict, **kwargs) -> dict:
        with mock.patch("steps.rewarder.check_rewarder_gpu"):
            return execute_rewarder_plan(self.config, plan, **kwargs)

    def test_execute_uses_planned_command_and_overwrite_clears_partial(self, _commit):
        plan = self._plan()
        self.assertEqual(plan.get("model"), "local/rewarder")
        shard = _only(plan.get("shards", []))
        self.assertEqual(shard.get("command", [])[1:4], ["-B", "-m", "rewarder.batch_utils.terminal_reward"])
        output = Path(shard.get("output_file"))
        partial = output.with_suffix(".jsonl.partial")
        partial.write_text("{}\n", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "failed run"):
            self._execute(plan)
        self.assertEqual(self._execute(plan, overwrite=True), {"executed": 1, "skipped": 0, "degraded": []})
        self.assertFalse(partial.exists())
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(row.get("id"), row.get("model")) for row in rows],
                         [("ep0", "local/rewarder"), ("ep1", "local/rewarder")])
        self.assertEqual(self._execute(plan), {"executed": 0, "skipped": 1, "degraded": []})

    def test_resume_requires_same_command_job_file_and_video_content(self, _commit):
        plan = self._plan()
        output = Path(_only(plan.get("shards", [])).get("output_file"))
        self._execute(plan)
        changes = {
            # Re-planning with another flag rewrites plan.json at the same paths.
            "flag": lambda: self._plan(with_rationale=True),
            # Same job file path, new content.
            "job file": lambda: self._plan(task="put the cup on the tray"),
            # Same video path, new bytes; the plan and job file are unchanged.
            "video": lambda: (self.video.write_bytes(b"re-recorded episode"), self._plan())[1],
        }
        for name, change in changes.items():
            with self.subTest(change=name):
                changed = change()
                with self.assertRaisesRegex(FileExistsError, "another command, job file or videos"):
                    self._execute(changed)
                self.assertEqual(self._execute(changed, overwrite=True)["executed"], 1)
                self.assertEqual(self._execute(changed)["skipped"], 1)
        # Output without an inputs record (e.g. from an older run) is not trusted either.
        Path(str(output) + ".inputs.json").unlink()
        with self.assertRaisesRegex(FileExistsError, "another command, job file or videos"):
            self._execute(changed)

    def test_invalid_records_are_failures_not_completed_shards(self, _commit):
        plan = self._plan()
        output = Path(_only(plan.get("shards", [])).get("output_file"))
        with mock.patch.dict(os.environ, {"FAKE_REWARDER_SCORE": "7"}), \
                self.assertRaisesRegex(RuntimeError, "ep0: score must be an integer from 1 to 5"):
            self._execute(plan)
        self.assertFalse(output.exists())
        # A finished output that is later corrupted is not reused either.
        self._execute(plan, overwrite=True)
        rows = output.read_text(encoding="utf-8").splitlines()
        output.write_text(rows[0] + "\n", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "output ids do not match the planned jobs"):
            self._execute(plan)

    def test_dense_unparsed_clips_are_reported(self, _commit):
        result = self._execute(self._plan(mode="dense"))
        self.assertEqual(
            result["degraded"],
            [{"shard": 0, "id": "ep0", "invalid_clips": 1, "clips": 2},
             {"shard": 0, "id": "ep1", "invalid_clips": 1, "clips": 2}],
        )
        self.assertEqual(self._execute(self._plan(mode="dense"))["skipped"], 1)

    def test_gpu_check_runs_before_launch_and_reports_memory(self, _commit):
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

    def test_plan_and_gpu_ids_are_validated_before_launch(self, _commit):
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
    def test_upstream_commit_must_be_the_verified_unmodified_checkout(self):
        def git(head: str, status: str = "") -> mock.MagicMock:
            def run(command, **kwargs):
                stdout = head if "rev-parse" in command else status
                return subprocess.CompletedProcess(command, 0, stdout=stdout + "\n", stderr="")
            return mock.patch("steps.upstream.subprocess.run", side_effect=run)

        with tempfile.TemporaryDirectory() as temp_dir:
            config = replace(_rewarder_config(Path(temp_dir)), upstream_repo=Path(temp_dir))
            with self.assertRaisesRegex(UpstreamCompatibilityError, "not a git checkout"):
                check_upstream_commit(config)
            (Path(temp_dir) / ".git").mkdir()
            with git(VERIFIED_UPSTREAM_COMMIT):
                self.assertEqual(check_upstream_commit(config), VERIFIED_UPSTREAM_COMMIT)
            with git("0" * 40), self.assertRaisesRegex(UpstreamCompatibilityError, f"checkout {VERIFIED_UPSTREAM_COMMIT}"):
                check_upstream_commit(config)
            with git(VERIFIED_UPSTREAM_COMMIT, " M captioner/batch_utils/models.py"), \
                    self.assertRaisesRegex(UpstreamCompatibilityError, "local modifications"):
                check_upstream_commit(config)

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
