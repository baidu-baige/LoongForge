# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic end-to-end self-test for the scheduler (no GPU, no model agent)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from .config import RunConfig
from .invocation import parse_invocation
from .pipeline import Pipeline
from .runner import CommandBackend

__all__ = ["run_selftest"]


def run_selftest(keep: bool = False) -> tuple[object, Path]:
    work = Path(tempfile.mkdtemp(prefix="rsi-selftest-"))
    config = _build_world(work)
    fake_agent = Path(__file__).resolve().parent / "tests" / "fake_agent.py"
    backend = CommandBackend([sys.executable, str(fake_agent), "{prompt_file}"])
    report = Pipeline(config, backend).run()
    if not keep and report.status == "PASS":
        pass
    return report, work


def _build_world(work: Path) -> RunConfig:
    base = work / "base"
    (base / "code" / "model").mkdir(parents=True)
    (base / "code" / "train.py").write_text("print('base')\n")
    for name in ("datasets", "models", "train"):
        (base / name).mkdir()

    transplant = work / "LoongForge"
    landing = transplant / "loongforge" / "embodied"
    (landing / "model").mkdir(parents=True)
    (landing / "train").mkdir()
    (landing / "train" / "config_map.py").write_text("MODEL_SCHEMA = {}\n")
    (landing / "data" / "datasets").mkdir(parents=True)
    (landing / "data" / "datasets" / "dataset_builder.py").write_text("_LOADERS = {}\n")
    (transplant / "configs" / "models" / "embodied").mkdir(parents=True)
    (transplant / "examples" / "embodied").mkdir(parents=True)

    text = (
        "使用skill:model-adaptation对selftest-model进行模型移植，\n"
        f"base_path = {base / 'code'}、{base / 'datasets'}、{base / 'models'}、{base / 'train'}\n"
        f"transplant_path = {transplant}\n"
        "landing_dir = loongforge/embodied\n"
        "scope = all\n"
        f"base_log_dir = {work / 'logs' / 'base'}\n"
        f"transplant_log_dir = {work / 'logs' / 'transplant'}\n"
    )
    return RunConfig.from_invocation(
        parse_invocation(text), run_id="selftest", run_root=work / "run"
    )
