# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for coordinated-run coverage validation."""

from __future__ import annotations

from typing import Any, Dict

from loongforge.evaluation.embodied.orchestrator.validation import format_report, short_shards, validate


def _rec(episode_id: str, success: bool = True, reason: str | None = None) -> Dict[str, Any]:
    return {"episode_id": episode_id, "success": success, "failure_reason": reason}


def test_a_complete_run_is_ok() -> None:
    """Run test_a_complete_run_is_ok."""
    report = validate({"a": 2}, ["a", "a"], [[_rec("x/1")], [_rec("x/2")]])
    assert report["ok"]
    assert report["actual"] == 2
    assert report["missing"] == 0


def test_missing_episodes_are_counted() -> None:
    """Run test_missing_episodes_are_counted."""
    report = validate({"a": 3}, ["a"], [[_rec("x/1")]])
    assert not report["ok"]
    assert report["missing"] == 2


def test_a_rerun_of_the_same_shard_is_not_a_duplicate() -> None:
    """Re-running a shard overlaps on purpose; dedup by episode_id handles it."""
    records = [_rec("x/1"), _rec("x/2")]
    report = validate({"a": 2}, ["a", "a"], [records, records])
    assert report["ok"]
    assert report["duplicates"] == 0
    assert report["records"] == 4  # the overlap is visible, it just is not a fault


def test_two_shards_claiming_the_same_episode_is_a_duplicate() -> None:
    """Run test_two_shards_claiming_the_same_episode_is_a_duplicate."""
    report = validate({"a": 1, "b": 1}, ["a", "b"], [[_rec("x/1")], [_rec("x/1")]])
    assert report["duplicates"] == 1
    assert not report["ok"]


def test_extra_episodes_are_allowed_replacements() -> None:
    """RoboTwin skips unstable seeds; the replacement seed is extra, not a fault."""
    report = validate({"a": 1}, ["a"], [[_rec("x/1"), _rec("x/2")]])
    assert report["unexpected"] == 1
    assert report["ok"]


def test_short_shards_reports_only_the_short_ones() -> None:
    """Run test_short_shards_reports_only_the_short_ones."""
    assert short_shards({"a": 2, "b": 1}, ["a", "b"], [[_rec("x/1")], [_rec("y/1")]]) == ["a"]


def test_infra_failures_are_separated_from_model_failures() -> None:
    """Run test_infra_failures_are_separated_from_model_failures."""
    report = validate(
        {"a": 3},
        ["a"],
        [
            [
                _rec("x/1", success=False, reason="not_successful_within_max_steps"),
                _rec("x/2", success=False, reason="episode_error"),
                _rec("x/3"),
            ]
        ],
    )
    assert report["ok"]  # every planned episode produced a record
    assert report["successes"] == 1
    assert report["infra_failed"] == 1
    assert "success_rate=0.3333" in format_report(report)


def test_an_empty_shard_is_not_masked_by_another_shard_over_producing() -> None:
    """`missing` is global, so a dead shard must be caught per shard.

    Replacement seeds produce ids outside the plan, so `actual` can reach
    `expected` while one shard contributed nothing.
    """
    records_a = [_rec("a/1"), _rec("a/2"), _rec("a/rep1"), _rec("a/rep2")]
    report = validate({"a": 2, "b": 2}, ["a", "b"], [records_a, []])
    # The global numbers look perfect: four records for four planned episodes.
    assert report["missing"] == 0
    assert report["unexpected"] == 0
    # But shard "b" produced nothing, so the run is not covered.
    assert not report["ok"]


def test_validate_plan_robodojo_offline_checks_launched_and_artifacts(monkeypatch, tmp_path) -> None:
    """Offline RoboDojo validation checks plan['launched'] order and validates worker artifacts."""
    import json
    import sys
    import pytest

    from loongforge.evaluation.embodied.orchestrator import validation as val_mod

    shard = {
        "id": "t/custom/seed17/eps=0-0",
        "overrides": {
            "benchmark": {
                "task_name": "t",
                "env_cfg_type": "custom",
                "seed": 17,
                "episode_offset": 0,
                "layout_ids": [4],
            }
        },
        "expected": 1,
    }
    plan = {
        "family": "robodojo",
        "shards": [shard],
        "launched": [shard["id"]],
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    # Incomplete worker -> strict CLI exits 1
    monkeypatch.setattr(
        sys, "argv", ["validation", "--output-dir", str(tmp_path), "--plan", str(plan_path), "--strict"]
    )
    with pytest.raises(SystemExit) as excinfo:
        val_mod.main()
    assert excinfo.value.code == 1

    # Complete worker artifacts -> strict CLI succeeds with ok=True
    worker = tmp_path / "worker_0"
    worker.mkdir(parents=True, exist_ok=True)
    (worker / "results.jsonl").write_text(
        json.dumps({
            "benchmark": "robodojo",
            "task_suite": "t",
            "env_cfg_type": "custom",
            "seed": 17,
            "episode_id": "t/custom/seed17/episode0",
            "episode_idx": 0,
            "layout_id": 4,
            "planned_layout_id": 4,
            "success": 1,
            "skipped": False,
            "run_id": "offline_ok",
        }) + "\n",
        encoding="utf-8",
    )
    (worker / "robodojo_summary.json").write_text(
        json.dumps({"completed": True, "returncode": 0, "run_id": "offline_ok"}),
        encoding="utf-8",
    )
    val_mod.main()
    report = val_mod.validate_plan(tmp_path, plan)
    assert report["ok"] is True
    assert report["evaluated"] == 1
    assert report["successes"] == 1

    # Mismatched launched list (truncated, reordered, or extra) must be rejected
    for bad_launched in ([], ["other/id"], [shard["id"], shard["id"]]):
        bad_plan = {**plan, "launched": bad_launched}
        with pytest.raises(ValueError, match="launched"):
            val_mod.validate_plan(tmp_path, bad_plan)
