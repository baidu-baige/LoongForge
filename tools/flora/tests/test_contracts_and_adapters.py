# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for job contracts and dataset manifest adapters."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

_TOOL_DIR = Path(__file__).resolve().parent.parent
if str(_TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOL_DIR))

from adapters import get_dataset_profile, load_annotation_jobs, load_score_jobs
from contracts.jobs import AnnotationJob


def _only(items: list) -> object:
    """Return the single element of ``items``; fail the test otherwise."""
    if len(items) != 1:
        raise AssertionError(f"expected exactly one item, got {len(items)}")
    (item,) = items
    return item


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_robotwin_annotation_manifest_and_upstream_row(self):
        manifest = self.root / "batch.jsonl"
        _write_jsonl(manifest, [{
            "id": "robotwin__handover_block_episode_0000000",
            "video": "videos/main.mp4",
            "profile": "yam",
            "instruction": "Grabbed and handed over a block.",
        }])
        jobs = load_annotation_jobs(manifest, get_dataset_profile("robotwin"))
        self.assertEqual(len(jobs), 1)
        job = _only(jobs)
        self.assertEqual(job.video, (self.root / "videos/main.mp4").resolve())
        self.assertEqual(job.profile, "yam")
        self.assertEqual(job.instruction, "Grabbed and handed over a block.")
        row = job.upstream_row(self.root.resolve())
        self.assertEqual(set(row), {"id", "video", "profile", "yam32", "instruction"})
        self.assertEqual(row.get("video"), "videos/main.mp4")

    def test_egoverse_id_template_and_blank_instruction(self):
        manifest = self.root / "egoverse.jsonl"
        _write_jsonl(manifest, [{
            "id": "egoverse_mecka_360__episode_014059",
            "task": "Assemble a craft decoration.",
            "duration_s": 59.8,
            "fps": 30,
            "source_start_s": 12.5,
        }])
        video_root = self.root / "videos"
        jobs = load_annotation_jobs(
            manifest, get_dataset_profile("egoverse"), video_root=video_root
        )
        self.assertEqual(
            _only(jobs).video,
            (video_root / "egoverse_mecka_360__episode_014059.mp4").resolve(),
        )
        self.assertEqual(_only(jobs).instruction, "")
        self.assertEqual(_only(jobs).source_start_s, 12.5)

    def test_human1m_score_task_uses_summary_and_preserves_offset(self):
        manifest = self.root / "human1m.jsonl"
        _write_jsonl(manifest, [{
            "id": "episode_abc",
            "task_summary_from_subtasks": "Fold the fabric, then seal the bag.",
            "video_start_s": 743.3,
            "duration_s": 113.433333,
            "fps": 30,
        }])
        jobs = load_score_jobs(
            manifest, get_dataset_profile("human-1m"), video_root=self.root / "videos"
        )
        self.assertEqual(_only(jobs).task, "Fold the fabric, then seal the bag.")
        self.assertEqual(_only(jobs).source_start_s, 743.3)
        self.assertEqual(_only(jobs).videos, ((self.root / "videos/episode_abc.mp4").resolve(),))
        self.assertEqual(
            set(_only(jobs).upstream_row(self.root)),
            {"id", "task", "videos"},
        )

    def test_annotation_job_rejects_partial_wrist_pair(self):
        with self.assertRaisesRegex(ValueError, "left_wrist and right_wrist"):
            AnnotationJob(
                episode_id="ep1",
                dataset="robotwin",
                video=self.root / "main.mp4",
                profile="yam",
                left_wrist=self.root / "left.mp4",
            )

    def test_human_profile_rejects_wrist_pair(self):
        with self.assertRaisesRegex(ValueError, "human profile accepts one video"):
            AnnotationJob(
                episode_id="ep1",
                dataset="egoverse",
                video=self.root / "main.mp4",
                left_wrist=self.root / "left.mp4",
                right_wrist=self.root / "right.mp4",
            )


class CameraLayoutTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def _manifest(self, rows: list[dict]) -> Path:
        manifest = self.root / "manifest.jsonl"
        _write_jsonl(manifest, rows)
        return manifest

    def test_libero_single_wrist_feeds_rewarder_but_not_annotation(self):
        manifest = self._manifest([{
            "id": "libero_long__episode_000000",
            "task": "put both the alphabet soup and the tomato sauce in the basket",
            "video": "agentview/episode_000000.mp4",
            "wrist": "eye_in_hand/episode_000000.mp4",
        }])
        profile = get_dataset_profile("libero")
        score = _only(load_score_jobs(manifest, profile))
        self.assertEqual(score.videos, (
            (self.root / "agentview/episode_000000.mp4").resolve(),
            (self.root / "eye_in_hand/episode_000000.mp4").resolve(),
        ))
        job = _only(load_annotation_jobs(manifest, profile, task_as_instruction=True))
        self.assertEqual(job.profile, "yam")
        self.assertEqual(job.unused_camera_roles, ("wrist",))
        self.assertEqual(
            set(job.upstream_row(self.root)),
            {"id", "video", "profile", "yam32", "instruction"},
        )

    def test_bimanual_roles_use_rewarder_left_center_right_order(self):
        manifest = self._manifest([{
            "id": "ep1", "task": "hand over the block", "video": "top.mp4",
            "left_wrist": "left.mp4", "right_wrist": "right.mp4",
        }])
        score = _only(load_score_jobs(manifest, get_dataset_profile("robotwin")))
        self.assertEqual(
            [path.name for path in score.videos], ["left.mp4", "top.mp4", "right.mp4"]
        )
        job = _only(load_annotation_jobs(manifest, get_dataset_profile("robotwin")))
        row = job.upstream_row(self.root.resolve())
        self.assertEqual(
            (row.get("video"), row.get("left_wrist"), row.get("right_wrist")),
            ("top.mp4", "left.mp4", "right.mp4"),
        )

    def test_annotation_rejects_multiview_collage_list(self):
        manifest = self._manifest([{
            "id": "ep1", "task": "t", "videos": ["left.mp4", "top.mp4", "right.mp4"],
        }])
        with self.assertRaisesRegex(ValueError, r"manifest\.jsonl:1: .*Rewarder collage order"):
            load_annotation_jobs(manifest, get_dataset_profile("robotwin"))

    def test_wrist_cannot_mix_with_wrist_pair(self):
        manifest = self._manifest([{
            "id": "ep1", "task": "t", "video": "top.mp4", "wrist": "w.mp4",
            "left_wrist": "l.mp4", "right_wrist": "r.mp4",
        }])
        with self.assertRaisesRegex(ValueError, "single-arm view"):
            load_score_jobs(manifest, get_dataset_profile("robotwin"))

    def test_mixed_camera_layouts_are_rejected(self):
        manifest = self._manifest([
            {"id": "ep1", "task": "t", "video": "a.mp4", "wrist": "a_wrist.mp4"},
            {"id": "ep2", "task": "t", "video": "b.mp4"},
        ])
        for loader in (load_score_jobs, load_annotation_jobs):
            with self.subTest(loader=loader.__name__), \
                    self.assertRaisesRegex(ValueError, r"mix camera layouts \(main=1, main\+wrist=1\)"):
                loader(manifest, get_dataset_profile("libero"))

    def test_dataset_is_adapter_name_and_row_dataset_is_metadata(self):
        manifest = self._manifest([{
            "id": "ep1", "task": "t", "video": "a.mp4", "dataset": "PhysicalAI-Human-1M-100K",
        }])
        for alias in ("human-1m", "human_1m"):
            job = _only(load_score_jobs(manifest, get_dataset_profile(alias)))
            self.assertEqual(job.dataset, "human1m")
            self.assertEqual(job.metadata["dataset"], "PhysicalAI-Human-1M-100K")

    def test_bad_typed_fields_are_rejected_not_coerced(self):
        cases = [
            ({"duration_s": "12.5"}, "duration_s must be a finite number"),
            ({"fps": -30}, "fps must be a finite number"),
            ({"yam32": "false"}, "yam32 must be true or false"),
        ]
        for extra, message in cases:
            with self.subTest(extra=extra):
                manifest = self._manifest([{"id": "ep1", "task": "t", "video": "a.mp4", **extra}])
                with self.assertRaisesRegex(ValueError, message):
                    load_annotation_jobs(manifest, get_dataset_profile("robotwin"))

    def test_conflicting_start_fields_are_rejected(self):
        manifest = self._manifest([{
            "id": "ep1", "task": "t", "video": "a.mp4", "video_start_s": 1.0, "source_start_s": 2.0,
        }])
        with self.assertRaisesRegex(ValueError, "disagree"):
            load_score_jobs(manifest, get_dataset_profile("libero"))

    def test_rewarder_view_limit(self):
        manifest = self._manifest([{
            "id": "ep1", "task": "t", "videos": [f"v{i}.mp4" for i in range(5)],
        }])
        with self.assertRaisesRegex(ValueError, "1 to 4 camera paths"):
            load_score_jobs(manifest, get_dataset_profile("libero"))


if __name__ == "__main__":
    unittest.main()
