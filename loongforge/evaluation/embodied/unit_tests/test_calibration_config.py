# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for parallel-config validation and the calibration cache."""

from __future__ import annotations

from loongforge.evaluation.embodied.orchestrator.calibration.config import (
    calibration_key,
    load_calibration,
    save_calibration,
    validate_parallel_config,
)


def _config(n=16, timeout=60000, gpu_k=None):
    pools = {"cpu_sim": {"n_sims_per_server": n}}
    if gpu_k is not None:
        pools["gpu_sim"] = {"n_sims_per_server": gpu_k}
    return {"calibrated": {"pools": pools, "timeouts": {"policy_call_ms": timeout}}}


def test_key_format() -> None:
    """Run test_key_format."""
    assert calibration_key("fastwam", "libero_10", "A800") == "fastwam__libero_10__A800"


def test_valid_config_passes() -> None:
    """Run test_valid_config_passes."""
    env = {"cores": 128, "cores_per_sim": 1.5, "vram_total_mb": 81920, "vram_model_mb": 24700, "vram_per_sim_mb": 0}
    result = validate_parallel_config(_config(n=16), env, service_time_ms=50.9)
    assert result["result"] == "PASS"


def test_cpu_bound_violation_fails() -> None:
    """Run test_cpu_bound_violation_fails."""
    env = {"cores": 8, "cores_per_sim": 1.5}  # cap = 5
    result = validate_parallel_config(_config(n=16), env, service_time_ms=50.9)
    assert result["result"] == "FAIL"
    assert any(c["rule"].startswith("cpu:") and not c["ok"] for c in result["checks"])


def test_vram_bound_violation_fails() -> None:
    """Run test_vram_bound_violation_fails."""
    env = {"vram_total_mb": 81920, "vram_model_mb": 24700, "vram_per_sim_mb": 20000}
    result = validate_parallel_config(_config(gpu_k=8), env, service_time_ms=50.9)
    assert result["result"] == "FAIL"
    assert any(c["rule"].startswith("gpu:") and not c["ok"] for c in result["checks"])


def test_timeout_bound_violation_fails() -> None:
    """Run test_timeout_bound_violation_fails."""
    env = {"cores": 128}
    result = validate_parallel_config(_config(n=100, timeout=5000), env, service_time_ms=50.9)
    assert result["result"] == "FAIL"
    assert any(c["rule"].startswith("timeout") and not c["ok"] for c in result["checks"])


def test_separate_placement_checks_sim_and_server_cards_apart() -> None:
    """With the model on its own cards, neither group may be over-counted."""
    env = {
        "placement": "separate",
        "vram_total_mb": 81920,
        "vram_per_sim_mb": 20000,
        "vram_model_mb": 24700,
        "server_vram_total_mb": 81920,
    }
    result = validate_parallel_config(_config(gpu_k=4), env, service_time_ms=50.9)
    rules = {c["rule"] for c in result["checks"]}
    assert "gpu(sim): k*vram_per_sim <= vram_total" in rules
    assert "gpu(server): vram_model <= server_vram_total" in rules
    assert result["result"] == "PASS"


def test_separate_placement_flags_an_oversized_model_on_its_own_card() -> None:
    """The server group fails on its own budget, not on the sim cards' one."""
    env = {
        "placement": "separate",
        "vram_total_mb": 81920,
        "vram_per_sim_mb": 20000,
        "vram_model_mb": 90000,
        "server_vram_total_mb": 81920,
    }
    result = validate_parallel_config(_config(gpu_k=2), env, service_time_ms=50.9)
    assert result["result"] == "FAIL"
    assert any(c["rule"].startswith("gpu(server):") and not c["ok"] for c in result["checks"])


def test_separate_placement_without_server_budget_is_unchecked() -> None:
    """A missing server-card figure must not be reported as a PASS."""
    env = {
        "placement": "separate",
        "vram_total_mb": 81920,
        "vram_per_sim_mb": 20000,
        "vram_model_mb": 24700,
    }
    result = validate_parallel_config(_config(gpu_k=2), env, service_time_ms=50.9)
    assert any(c["rule"].startswith("gpu(server):") and "unchecked" in c["note"] for c in result["checks"])


def test_unmeasured_cores_per_sim_is_unchecked() -> None:
    """Run test_unmeasured_cores_per_sim_is_unchecked."""
    env = {"cores": 128}
    result = validate_parallel_config(_config(n=16), env, service_time_ms=50.9)
    assert any("unchecked" in c["note"] for c in result["checks"])


def test_cache_round_trip(tmp_path) -> None:
    """Run test_cache_round_trip."""
    store = str(tmp_path / "cache.json")
    key = calibration_key("fastwam", "libero_10", "A800")
    assert load_calibration(store, key) is None
    save_calibration(store, key, {"calibrated": {"pools": {}}}, {"kind": "m0_calibration"})
    entry = load_calibration(store, key)
    assert entry is not None and entry["report"]["kind"] == "m0_calibration"


def test_diff_timing_recovers_the_window_between_snapshots() -> None:
    """Cumulative count/mean are additive, so the window is exact."""
    from loongforge.evaluation.embodied.orchestrator.calibration.calibrate import _diff_timing

    before = {"count": 100, "mean": 100.0, "p95": 120.0}
    after = {"count": 300, "mean": 160.0, "p95": 200.0}
    delta = _diff_timing(before, after)
    assert delta["count"] == 200
    assert delta["mean"] == (300 * 160.0 - 100 * 100.0) / 200
    assert "p95" not in delta  # cumulative percentiles cannot be differenced


def test_diff_timing_reports_nothing_when_the_count_did_not_grow() -> None:
    """A restarted (or swapped) service must not yield a negative window."""
    from loongforge.evaluation.embodied.orchestrator.calibration.calibrate import _diff_timing

    assert _diff_timing({"count": 100, "mean": 10.0}, {"count": 100, "mean": 10.0}) == {}
    assert _diff_timing({"count": 100, "mean": 10.0}, {"count": 5, "mean": 10.0}) == {}


def test_timing_window_writes_a_plain_timing_json(tmp_path) -> None:
    """The derived file uses the name ``_read_timing`` falls back to."""
    import json

    from loongforge.evaluation.embodied.orchestrator.calibration.calibrate import _timing_window

    resident = tmp_path / "resident_timing.json"
    resident.write_text(json.dumps({"count": 10, "mean": 100.0, "max": 130.0}), encoding="utf-8")
    out = tmp_path / "N4"
    with _timing_window([str(resident)], 0, False, out):
        resident.write_text(json.dumps({"count": 30, "mean": 150.0, "max": 200.0}), encoding="utf-8")

    written = json.loads((out / "timing.json").read_text(encoding="utf-8"))
    assert written["count"] == 20
    assert written["mean"] == 175.0
    assert written["servers"] == 1


def test_client_timing_merges_units_under_the_coordinator_out_dir(tmp_path) -> None:
    """Units live in ``<point>/out/worker_<i>``, which is where we must look."""
    import json

    from loongforge.evaluation.embodied.orchestrator.calibration.calibrate import _client_timing

    unit = tmp_path / "out" / "worker_0"
    unit.mkdir(parents=True)
    (unit / "client_timing.json").write_text(
        json.dumps({"samples": [100.0, 200.0, 300.0]}), encoding="utf-8"
    )
    summary = _client_timing(tmp_path)
    assert summary["count"] == 3
    assert summary["p50"] == 200.0
    assert (tmp_path / "client_timing.json").exists()


def test_timing_window_is_a_noop_without_a_configured_path(tmp_path) -> None:
    """No resident timing path -> no file, and the metrics stay n/a."""
    from loongforge.evaluation.embodied.orchestrator.calibration.calibrate import _timing_window

    out = tmp_path / "N4"
    with _timing_window([], 0, False, out):
        pass
    assert not (out / "timing.json").exists()
