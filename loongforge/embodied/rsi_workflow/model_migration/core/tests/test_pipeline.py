# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end scheduler test with a deterministic fake skill agent."""

import json
import shutil
import sys
from pathlib import Path

from loongforge.embodied.rsi_workflow.model_migration.core.config import RunConfig
from loongforge.embodied.rsi_workflow.model_migration.core.invocation import parse_invocation
from loongforge.embodied.rsi_workflow.model_migration.core.pipeline import Pipeline
from loongforge.embodied.rsi_workflow.model_migration.core.runner import CommandBackend

FAKE_AGENT = Path(__file__).with_name("fake_agent.py")


def _build_world(tmp_path):
    base = tmp_path / "base"
    (base / "code" / "model").mkdir(parents=True)
    (base / "code" / "train.py").write_text("print('base')\n")
    (base / "datasets").mkdir()
    (base / "models").mkdir()
    (base / "train").mkdir()

    transplant = tmp_path / "LoongForge"
    landing = transplant / "loongforge" / "embodied"
    (landing / "model").mkdir(parents=True)
    (landing / "train").mkdir()
    (landing / "train" / "config_map.py").write_text("MODEL_SCHEMA = {}\n")
    (landing / "data" / "datasets").mkdir(parents=True)
    (landing / "data" / "datasets" / "dataset_builder.py").write_text("_LOADERS = {}\n")
    (transplant / "configs" / "models" / "embodied").mkdir(parents=True)
    (transplant / "examples" / "embodied").mkdir(parents=True)

    text = (
        "使用skill:model-adaptation对demo-brain0.7进行模型移植，\n"
        f"base_path = {base / 'code'}、{base / 'datasets'}、{base / 'models'}、{base / 'train'}\n"
        f"transplant_path = {transplant}\n"
        "landing_dir = loongforge/embodied\n"
        "scope = all\n"
        f"base_log_dir = {tmp_path / 'logs' / 'base'}\n"
        f"transplant_log_dir = {tmp_path / 'logs' / 'transplant'}\n"
    )
    config = RunConfig.from_invocation(
        parse_invocation(text), run_id="selftest", run_root=tmp_path / "run"
    )
    return config


def test_pipeline_runs_both_skills_and_flattens_dataset(tmp_path):
    config = _build_world(tmp_path)
    backend = CommandBackend([sys.executable, str(FAKE_AGENT), "{prompt_file}"])
    report = Pipeline(config, backend, run_root=config.run_dir).run()

    assert report.status == "PASS", report.to_dict()
    assert [s.name for s in report.stages] == [
        "intake",
        "preflight",
        "model-adaptation",
        "precision-alignment",
        "report",
    ]

    dataset_dir = config.dataset_dir
    assert (dataset_dir / "__init__.py").exists()
    assert (dataset_dir / "reader.py").exists()
    assert (dataset_dir / "transforms" / "ops.py").exists()
    assert not any(p.is_dir() and p.name != "transforms" for p in dataset_dir.iterdir())

    assert (config.run_dir / "artifacts" / "model-adaptation.json").exists()
    assert (config.run_dir / "artifacts" / "precision-alignment.json").exists()
    assert (config.run_dir / "RSI_REPORT.json").exists()
    assert (config.run_dir / "RSI_REPORT.md").exists()
    assert (config.run_dir / "dataset_layout.json").exists()

    payload = json.loads((config.run_dir / "RSI_REPORT.json").read_text())
    assert payload["status"] == "PASS"
    assert payload["model"] == "demo-brain0.7"
    assert payload["slug"] == "demo_brain07"


def test_pipeline_is_blocked_when_base_is_missing(tmp_path):
    config = _build_world(tmp_path)
    shutil.rmtree(tmp_path / "base")
    backend = CommandBackend([sys.executable, str(FAKE_AGENT), "{prompt_file}"])
    report = Pipeline(config, backend).run()
    assert report.status == "BLOCKED"
    gap = [g for g in report.gates if g.name == "preflight.base_paths"][0]
    assert gap.status == "fail"


def test_pipeline_is_blocked_without_an_agent_backend(tmp_path):
    config = _build_world(tmp_path)
    report = Pipeline(config, None).run()
    assert report.status == "BLOCKED"
    assert any(g.name == "preflight.agent" for g in report.gates)
