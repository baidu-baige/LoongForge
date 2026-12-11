# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the calibration report builder."""

from __future__ import annotations

from loongforge.evaluation.embodied.orchestrator.calibration.report import build_report, render_markdown


def test_server_busy_fraction() -> None:
    """Run test_server_busy_fraction."""
    sweep = [{"N": 8, "wall_sec": 100.0, "requests": 1200}]
    report = build_report(sweep, {"mean": 50.0})
    assert report["sweep"][0]["server_busy_frac"] == round(1200 * 50.0 / 1000.0 / 100.0, 3)


def test_missing_requests_is_none() -> None:
    """Run test_missing_requests_is_none."""
    report = build_report([{"N": 1, "wall_sec": 40.0}], {"mean": 50.0})
    assert report["sweep"][0]["server_busy_frac"] is None


def test_render_markdown_contains_rows_and_headers() -> None:
    """Run test_render_markdown_contains_rows_and_headers."""
    sweep = [
        {"N": 1, "wall_sec": 40.0, "requests": 150, "throughput_ep_per_min": 1.5},
        {"N": 8, "wall_sec": 94.0, "requests": 1200, "throughput_ep_per_min": 5.1},
    ]
    markdown = render_markdown(build_report(sweep, {"mean": 49.2}))
    assert "| 1 |" in markdown and "| 8 |" in markdown
    assert "server busy frac" in markdown
    assert "utilization.gpu" in markdown  # the "do not use" note


def test_render_markdown_shows_a_per_card_or_per_group_gpu_peak() -> None:
    """The peak is a map: per card, or per group when placement is separate."""
    flat = render_markdown(
        build_report(
            [{"N": 1, "wall_sec": 40.0, "requests": 150, "gpu_peak_mb": {"0": 30146, "1": 30412}}],
            {"mean": 49.2},
        )
    )
    assert "0 30146/1 30412" in flat

    grouped = render_markdown(
        build_report(
            [
                {
                    "N": 1,
                    "wall_sec": 40.0,
                    "requests": 150,
                    "gpu_peak_mb": {"sim": {"0": 30146}, "server": {"2": 24700}},
                }
            ],
            {"mean": 49.2},
        )
    )
    assert "sim 30146/server 24700" in grouped


def test_inflight_and_slot_wait_replace_the_busy_fraction() -> None:
    """``requests x mean / wall / servers`` is a concurrency; dividing by N is
    the fraction a slot spends waiting, which is what the N decision needs."""
    report = build_report(
        [{"N": 8, "workers": 64, "wall_sec": 100.0, "requests": 1200, "service_mean_ms": 50.0}],
        {"mean": 50.0},
    )
    row = report["sweep"][0]
    assert row["inflight_per_server"] == 0.075
    assert row["slot_wait_frac"] == round(0.075 / 8, 3)
    assert 0.0 <= row["slot_wait_frac"] <= 1.0
    assert row["server_busy_frac"] == row["inflight_per_server"]  # deprecated alias
    markdown = render_markdown(report)
    assert "inflight/server" in markdown and "slot wait frac" in markdown
