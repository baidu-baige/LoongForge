# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Utilities for the LoongForge VLA evaluation module."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from loongforge.evaluation.embodied.metrics.repro_compare import compare_results
from loongforge.evaluation.embodied.metrics.report import write_eval_report
from loongforge.evaluation.embodied.metrics.resource_monitor import sample_resources
from loongforge.evaluation.embodied.metrics.results import (
    completed_episode_keys,
    load_jsonl,
    summarize_records,
    summarize_suites,
    validate_episode_floor,
    write_suite_summary_csv,
    write_summary_csv,
)
from loongforge.evaluation.embodied.metrics.trace_archive import archive_traces


def test_summary_includes_confidence_and_failures(tmp_path: Path) -> None:
    """Run test_summary_includes_confidence_and_failures."""
    records = [
        {"benchmark": "libero", "task_suite": "libero_goal", "task_id": 0, "episode_idx": 0, "success": 1, "steps": 10},
        {
            "benchmark": "libero",
            "task_suite": "libero_goal",
            "task_id": 0,
            "episode_idx": 1,
            "success": 0,
            "steps": 20,
            "failure_reason": "not_successful_within_max_steps",
        },
    ]

    rows = summarize_records(records)

    assert len(rows) == 1
    assert rows[0]["success_rate"] == 0.5
    assert rows[0]["successes"] == 1
    assert rows[0]["success_stderr"] == 0.3535533905932738
    assert 0.0 <= rows[0]["success_ci95_low"] <= rows[0]["success_ci95_high"] <= 1.0
    assert rows[0]["failure_reasons"] == "not_successful_within_max_steps:1"

    summary_path = tmp_path / "summary.csv"
    write_summary_csv(summary_path, records)
    content = summary_path.read_text(encoding="utf-8")
    assert "success_ci95_low" in content
    assert "failure_reasons" in content

    suite_rows = summarize_suites(records, min_episodes=3)
    assert suite_rows[0]["n_tasks"] == 1
    assert suite_rows[0]["min_episodes_per_task"] == 2
    assert suite_rows[0]["episode_floor_met"] is False
    assert validate_episode_floor(records, min_episodes=3)[0]["task_id"] == 0

    suite_summary_path = tmp_path / "suite_summary.csv"
    write_suite_summary_csv(suite_summary_path, records, min_episodes=3)
    assert "episode_floor_violations" in suite_summary_path.read_text(encoding="utf-8")


def test_write_eval_report_archives_failure_artifacts(tmp_path: Path) -> None:
    """Run test_write_eval_report_archives_failure_artifacts."""
    trace_path = tmp_path / "trace.json"
    trace_path.write_text("[]\n", encoding="utf-8")
    results_path = tmp_path / "results.jsonl"
    results_path.write_text(
        json.dumps(
            {
                "benchmark": "simplerenv",
                "task_suite": "widowx_put_eggplant_in_basket",
                "task_id": 0,
                "episode_idx": 0,
                "success": 0,
                "steps": 3,
                "failure_reason": "not_successful_within_max_steps",
                "trace_path": str(trace_path),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    outputs = write_eval_report(results_path, tmp_path / "report", title="Smoke Report")

    report_path = Path(outputs["report_path"])
    manifest_path = Path(outputs["failure_artifacts_manifest_path"])
    assert report_path.exists()
    assert manifest_path.exists()
    report_text = report_path.read_text(encoding="utf-8")
    assert "Smoke Report" in report_text
    assert "Per Suite" in report_text
    assert Path(outputs["resource_snapshot_path"]).exists()
    assert Path(outputs["episode_floor_violations_path"]).exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest[0]["failure_reason"] == "not_successful_within_max_steps"
    assert Path(manifest[0]["paths"][0]).exists()
    assert load_jsonl(results_path)[0]["success"] == 0

    trace_manifest = archive_traces(results_path, tmp_path / "trace_archive", run_id="run-a")
    assert len(trace_manifest) == 1
    assert Path(trace_manifest[0]["archive_path"]).exists()

    resource_result = sample_resources(tmp_path / "resources.jsonl", interval_sec=0.1, duration_sec=0.0)
    assert resource_result["samples"] == 1
    assert (tmp_path / "resources.jsonl").exists()


def test_compare_results_ignores_runtime_fields(tmp_path: Path) -> None:
    """Run test_compare_results_ignores_runtime_fields."""
    left_path = tmp_path / "left.jsonl"
    right_path = tmp_path / "right.jsonl"
    base = {
        "benchmark": "libero",
        "task_suite": "libero_goal",
        "task_id": 0,
        "episode_idx": 0,
        "success": 1,
        "steps": 12,
    }
    left = dict(base, episode_time_sec=1.0, trace_path="/tmp/a.json")
    right = dict(base, episode_time_sec=2.0, trace_path="/tmp/b.json")
    left_path.write_text(json.dumps(left) + "\n", encoding="utf-8")
    right_path.write_text(json.dumps(right) + "\n", encoding="utf-8")

    result = compare_results(left_path, right_path)

    assert result["match"] is True
    assert result["changed_records"] == []


def test_infra_failures_are_not_completed_and_not_in_denominator() -> None:
    """Infra failures must be retried and must not dilute the success rate."""
    failed = [
        {
            "benchmark": "libero",
            "task_suite": "libero_object",
            "task_id": 0,
            "episode_idx": episode,
            "success": 0,
            "failure_reason": "server_unreachable",
        }
        for episode in range(3)
    ]
    succeeded = {
        "benchmark": "libero",
        "task_suite": "libero_object",
        "task_id": 1,
        "episode_idx": 0,
        "success": 1,
        "failure_reason": None,
    }

    assert completed_episode_keys(failed) == set()
    assert completed_episode_keys(failed + [succeeded]) == {("libero", "libero_object", 1, 0)}

    row = summarize_suites(failed + [succeeded], min_episodes=1, expected_counts={0: 3, 1: 1})[0]
    assert row["n_records"] == 4
    assert row["n_episodes"] == 1
    assert row["infra_failed"] == 3
    assert row["success_rate"] == 1.0
    assert row["episode_floor_met"] is False
    assert "task0:0" in row["episode_floor_violations"]

    violations = validate_episode_floor(failed + [succeeded], 1, expected_counts={0: 3, 1: 1})
    assert [(item["task_id"], item["n_episodes"]) for item in violations] == [(0, 0)]


@pytest.mark.parametrize("with_other_task", [False, True])
def test_infra_only_task_counts_toward_coverage_until_retry(with_other_task: bool) -> None:
    """Without an explicit task plan, an infra-only task still owes a valid episode."""
    failed = {
        "benchmark": "libero",
        "task_suite": "libero_goal",
        "task_id": 0,
        "episode_idx": 0,
        "success": 0,
        "failure_reason": "server_unreachable",
    }
    succeeded = dict(failed, success=1, failure_reason=None)
    records = [failed]
    if with_other_task:
        records.append(dict(succeeded, task_id=1))

    row = summarize_suites(records)[0]
    assert row["n_tasks"] == len(records)
    assert row["min_episodes_per_task"] == 0
    assert row["episode_floor_met"] is False
    assert row["episode_floor_violations"] == "task0:0"
    assert validate_episode_floor(records, min_episodes=1) == [
        {"benchmark": "libero", "task_suite": "libero_goal", "task_id": 0, "n_episodes": 0, "min_required_episodes": 1}
    ]

    records.append(succeeded)
    retried = summarize_suites(records)[0]
    assert retried["infra_failed"] == 1
    assert retried["n_episodes"] == retried["n_tasks"]
    assert retried["success_rate"] == 1.0
    assert retried["episode_floor_met"] is True
    assert validate_episode_floor(records, min_episodes=1) == []


def test_expected_counts_report_a_fully_missing_task() -> None:
    """A task absent from the records must be visible, not silently skipped."""
    records = [
        {"benchmark": "libero", "task_suite": "libero_object", "task_id": task, "episode_idx": episode, "success": 1}
        for task in range(2)
        for episode in range(3)
    ]
    row = summarize_suites(records, expected_counts={0: 3, 1: 3, 2: 3})[0]
    assert row["n_tasks"] == 3
    assert row["min_episodes_per_task"] == 0
    assert row["episode_floor_met"] is False
    assert "task2:0" in row["episode_floor_violations"]
    assert [item["task_id"] for item in validate_episode_floor(records, 3, expected_counts={0: 3, 1: 3, 2: 3})] == [2]


def test_compare_results_handles_calvin_sequences(tmp_path: Path) -> None:
    """CALVIN has no task_id/episode_idx; sequence_idx is the record identity."""
    left_path = tmp_path / "left.jsonl"
    right_path = tmp_path / "right.jsonl"
    left = {"benchmark": "calvin", "task_suite": "task_D_D", "sequence_idx": 0, "success_count": 5}
    right = dict(left, success_count=4)
    left_path.write_text(json.dumps(left) + "\n", encoding="utf-8")
    right_path.write_text(json.dumps(right) + "\n", encoding="utf-8")

    result = compare_results(left_path, right_path)

    assert result["match"] is False
    assert result["changed_records"][0]["key"] == ("calvin", "task_D_D", "sequence", 0)
    assert result["left_suite_summary"][0]["n_episodes"] == 1


@pytest.mark.parametrize("has_records", [False, True])
def test_expected_counts_report_fully_missing_suites(has_records: bool) -> None:
    expected = {
        ("libero", "libero_goal"): {0: 1},
        ("libero", "libero_object"): {2: 3, 5: 4},
        ("calvin", "task_D_D"): {0: 0},
    }
    records = []
    if has_records:
        records = [
            {"benchmark": "libero", "task_suite": "libero_goal", "task_id": 0, "episode_idx": 0, "success": 1},
            {"benchmark": "robotwin", "task_suite": "stack", "task_id": 0, "episode_idx": 0, "success": 0},
        ]

    rows = summarize_suites(iter(records), min_episodes=9, expected_counts=expected)
    suites = {(row["benchmark"], row["task_suite"]): row for row in rows}
    assert set(suites) == set(expected) | ({("robotwin", "stack")} if has_records else set())
    missing = suites[("libero", "libero_object")]
    assert missing["n_tasks"] == 2
    assert missing["n_records"] == missing["n_episodes"] == missing["successes"] == 0
    assert missing["infra_failed"] == 0
    assert missing["success_rate"] == 0.0
    assert missing["success_ci95_low"] == missing["success_ci95_high"] == 0.0
    assert missing["episode_floor_met"] is False
    assert missing["episode_floor_violations"] == "task2:0;task5:0"
    assert suites[("libero", "libero_goal")]["episode_floor_met"] is has_records
    assert suites[("calvin", "task_D_D")]["episode_floor_met"] is True

    violations = validate_episode_floor(iter(records), 9, expected_counts=expected)
    missing_tasks = [item for item in violations if item["task_suite"] == "libero_object"]
    assert missing_tasks == [
        {"benchmark": "libero", "task_suite": "libero_object", "task_id": 2, "n_episodes": 0, "min_required_episodes": 3},
        {"benchmark": "libero", "task_suite": "libero_object", "task_id": 5, "n_episodes": 0, "min_required_episodes": 4},
    ]
    assert not any(item["benchmark"] == "calvin" for item in violations)


def test_empty_result_report_preserves_expected_coverage(tmp_path: Path) -> None:
    results_path = tmp_path / "results.jsonl"
    results_path.write_text("", encoding="utf-8")
    expected = {("libero", "libero_goal"): {0: 2}}

    outputs = write_eval_report(results_path, tmp_path / "report", expected_counts=expected)
    violations = json.loads(Path(outputs["episode_floor_violations_path"]).read_text(encoding="utf-8"))
    assert violations == [
        {"benchmark": "libero", "task_suite": "libero_goal", "task_id": 0, "n_episodes": 0, "min_required_episodes": 2}
    ]
    assert "| libero | libero_goal |" in Path(outputs["report_path"]).read_text(encoding="utf-8")

    summary_path = tmp_path / "suites.csv"
    write_suite_summary_csv(summary_path, [], expected_counts=expected)
    with summary_path.open(encoding="utf-8", newline="") as summary_file:
        rows = list(csv.DictReader(summary_file))
    assert len(rows) == 1
    assert rows[0]["n_tasks"] == "1"
    assert rows[0]["n_episodes"] == "0"
    assert rows[0]["episode_floor_met"] == "False"
    assert rows[0]["episode_floor_violations"] == "task0:0"


@pytest.mark.parametrize("expected", [None, {}])
def test_empty_results_without_expected_suites_remain_empty(expected: dict | None) -> None:
    assert summarize_suites([], expected_counts=expected) == []
    assert validate_episode_floor([], 1, expected_counts=expected) == []
