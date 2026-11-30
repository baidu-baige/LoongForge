"""Regression coverage for the master/dev JSONL metric-name seam."""

import importlib.util
from pathlib import Path

import pytest


path = Path(__file__).resolve().parents[3] / "tools/embodied/run_vpp2_dev_validation.py"
spec = importlib.util.spec_from_file_location("vpp2_validation_runner", path)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_master_aliases_are_normalized_without_mutating_evidence():
    raw = {"step": 1, "action_loss": 1.25, "video_loss": 0.0}
    normalized = runner.normalize_metrics([raw])[0]
    assert normalized["loss_action"] == 1.25
    assert normalized["loss_video"] == 0.0
    assert "loss_action" not in raw


def test_dev_names_are_preserved():
    raw = {"loss_action": 1.25, "loss_video": 0.0}
    assert runner.normalize_metrics([raw]) == [raw]


def test_conflicting_aliases_are_rejected():
    with pytest.raises(ValueError, match="Conflicting metric aliases"):
        runner.normalize_metrics([{"loss_action": 1.25, "action_loss": 2.0}])
