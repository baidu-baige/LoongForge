# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
"""Offline logger contract tests; these do not replace GPU acceptance."""

import importlib
from pathlib import Path
import pytest


def test_fastwam_loss_names_are_preserved_and_reported(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    regression = importlib.import_module("fp8_five_scene_regression")
    report = importlib.import_module("fp8_five_scene_report")
    log = tmp_path / "train.log"
    log.write_text(
        "iteration 1/20 | global batch size: 64 | "
        "loss video: 3.605805E-01 | loss action: 1.238908E+00 | "
        "loss scale: 1.0 | grad norm: 2.0 | "
        "elapsed time per iteration (ms): 2300 | "
        "number of nan iterations: 0 |\n"
    )
    metrics = regression.parse_metrics(log)
    assert metrics[0]["loss_video"] == 0.3605805
    assert metrics[0]["loss_action"] == 1.238908
    for key in ("loss", "loss_action", "loss_video", "action_loss", "total_loss"):
        assert report.is_loss_metric(key)
    assert not report.is_loss_metric("loss_scale")
    assert not report.is_loss_metric("nan_iterations")
    row = {
        "status": "PASS", "output": str(tmp_path), "optimizer": "TorchFusedAdamW",
        "metrics": metrics, "performance_comparable": True,
    }
    summary = report.summarize(row, 5)
    assert {"loss_video", "loss_action"} <= summary["curve_statistics"].keys()
    assert "loss_scale" not in summary["curve_statistics"]
    comparison = report.comparison(row, row, "logger contract")
    assert comparison["observed_relative_error"]["loss_action"]["max"] == 0
    assert comparison["observed_relative_error"]["loss_video"]["max"] == 0


def test_ipc_tmp_path_rejects_long_output_root(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    regression = importlib.import_module("fp8_five_scene_regression")
    regression.validate_ipc_tmp_path("/dev/shm/lf125_v6/gr00t_n1_7/s4_loadfp8_nonresume/tmp")
    with pytest.raises(ValueError, match="TMPDIR too long"):
        regression.validate_ipc_tmp_path(
            "/dev/shm/xjp_loongforge125_20261205_Wgoxgpye/"
            "regression20_v5/pi05/s1_bf16/tmp"
        )
