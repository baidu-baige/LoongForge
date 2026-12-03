# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Per-run temporary workspace lifecycle and profile synthesis."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from loongforge.embodied.rsi_workflow.model_migration.core.config import RunConfig
from loongforge.embodied.rsi_workflow.model_migration.core.invocation import parse_invocation
from loongforge.embodied.rsi_workflow.model_migration.core.runner import AgentResult
from loongforge.embodied.rsi_workflow.model_migration.core.synthesis import (
    build_synthesis_prompt,
    synthesize_profile,
)
from loongforge.embodied.rsi_workflow.model_migration.core.workspace import TempWorkspace

PROFILE = """\
def generate(ctx):
    return {"status": "pass", "summary": "", "changed_files": [], "errors": []}


def probe(ctx):
    return {"status": "pass", "step1": {"loss_rel_diff": 0.0}}
"""


class _WritingBackend:
    """Fake synthesis backend: writes a valid profile into the workspace."""

    name = "fake"

    def __init__(self, *, omit: str | None = None) -> None:
        self.omit = omit

    def run(self, prompt, cwd, timeout_s):
        workspace = Path(prompt.payload["workspace_dir"])
        workspace.mkdir(parents=True, exist_ok=True)
        if self.omit != "spec.json":
            (workspace / "spec.json").write_text(
                json.dumps({"model": "demo", "generator": "generator.py", "probe": "probe.py"})
            )
        if self.omit != "generator.py":
            (workspace / "generator.py").write_text(PROFILE)
        if self.omit != "probe.py":
            (workspace / "probe.py").write_text(PROFILE)
        log = workspace / "backend.log"
        log.write_text("ok\n")
        return AgentResult(self.name, 0, log, 0.0)


def _config(tmp_path: Path) -> RunConfig:
    (tmp_path / "base").mkdir()
    (tmp_path / "transplant").mkdir()
    text = (
        "使用skill:model-adaptation对demo-brain0.7进行模型移植，\n"
        f"base_path = {tmp_path / 'base'}\n"
        f"transplant_path = {tmp_path / 'transplant'}\n"
        "landing_dir = loongforge/embodied\n"
        "scope = all\n"
    )
    return RunConfig.from_invocation(
        parse_invocation(text), run_id="test-run", run_root=tmp_path / "run"
    )


def test_workspace_is_created_and_removed(tmp_path):
    workspace = TempWorkspace("unit-run")
    path = workspace.create()
    assert path.is_dir()
    (path / "file.txt").write_text("x")
    workspace.cleanup()
    assert not path.exists()


def test_cleanup_is_idempotent():
    workspace = TempWorkspace("unit-run")
    workspace.create()
    workspace.cleanup()
    workspace.cleanup()  # must not raise


def test_synthesis_prompt_is_model_agnostic(tmp_path):
    config = _config(tmp_path)
    prompt = build_synthesis_prompt(config, tmp_path / "ws")
    assert "PortContext" in prompt.text
    assert "generate(ctx)" in prompt.text
    assert "probe(ctx)" in prompt.text
    assert str(config.base_paths[0]) in prompt.text
    assert prompt.payload["workspace_dir"]


def test_synthesis_returns_spec_and_plugins(tmp_path):
    config = _config(tmp_path)
    workspace = TempWorkspace("synthesis-run")
    workspace.create()
    try:
        log = (workspace.path / "driver.log").open("w")
        try:
            spec = synthesize_profile(config, _WritingBackend(), workspace.path, log)
        finally:
            log.close()
        assert spec == workspace.path / "spec.json"
        assert (workspace.path / "generator.py").is_file()
    finally:
        workspace.cleanup()


def test_synthesis_rejects_missing_spec(tmp_path):
    config = _config(tmp_path)
    workspace = TempWorkspace("synthesis-run")
    workspace.create()
    try:
        log = (workspace.path / "driver.log").open("w")
        try:
            with pytest.raises(FileNotFoundError, match="spec.json"):
                synthesize_profile(config, _WritingBackend(omit="spec.json"), workspace.path, log)
        finally:
            log.close()
    finally:
        workspace.cleanup()


def test_synthesis_rejects_broken_plugin(tmp_path):
    config = _config(tmp_path)
    workspace = TempWorkspace("synthesis-run")
    workspace.create()

    class Broken(_WritingBackend):
        def run(self, prompt, cwd, timeout_s):
            result = super().run(prompt, cwd, timeout_s)
            (Path(prompt.payload["workspace_dir"]) / "generator.py").write_text("def broken(:\n")
            return result

    try:
        log = (workspace.path / "driver.log").open("w")
        try:
            with pytest.raises(RuntimeError, match="does not compile"):
                synthesize_profile(config, Broken(), workspace.path, log)
        finally:
            log.close()
    finally:
        workspace.cleanup()


def test_pipeline_cleans_workspace_even_on_failure(tmp_path):
    from loongforge.embodied.rsi_workflow.model_migration.core.pipeline import Pipeline
    from loongforge.embodied.rsi_workflow.model_migration.core.workspace import temp_root

    class _BuiltinStub:
        name = "builtin"

        def run(self, prompt, cwd, timeout_s):
            return AgentResult("builtin", 0, Path(prompt.payload["run_dir"]) / "stub.log", 0.0)

    config = _config(tmp_path)
    run_id = "pytest-cleanup"
    from dataclasses import replace

    config = replace(config, run_id=run_id)
    workspace_path = temp_root() / run_id
    assert not workspace_path.exists()

    pipeline = Pipeline(
        config,
        _BuiltinStub(),
        run_root=tmp_path / "run",
        synth_backend=_WritingBackend(),
    )
    report = pipeline.run()

    assert report.status in {"FAIL", "BLOCKED"}
    assert not workspace_path.exists()
    # The temporary profile must not leak into the run directory either.
    assert not list((tmp_path / "run").rglob("generator.py"))


def test_spec_path_flag_is_honoured_with_invocation_text(tmp_path):
    from loongforge.embodied.rsi_workflow.model_migration.core.cli import (
        _build_parser,
        _config_from_args,
    )

    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps({"model": "demo", "generator": "generator.py", "probe": "probe.py"})
    )
    (tmp_path / "generator.py").write_text(PROFILE)
    (tmp_path / "probe.py").write_text(PROFILE)
    text = (
        "使用skill:model-adaptation对demo-brain0.7进行模型移植，\n"
        f"base_path = {tmp_path / 'base'}\n"
        f"transplant_path = {tmp_path / 'transplant'}\n"
        "landing_dir = loongforge/embodied\n"
        "scope = all\n"
    )
    args = _build_parser().parse_args(["synth", text, "--spec-path", str(spec)])
    config = _config_from_args(args)
    assert config.spec_path == spec.resolve()


def test_synth_subcommand_writes_handoff(tmp_path):
    from loongforge.embodied.rsi_workflow.model_migration.core.cli import main

    (tmp_path / "base").mkdir()
    (tmp_path / "transplant").mkdir()
    text = (
        "使用skill:model-adaptation对demo-brain0.7进行模型移植，\n"
        f"base_path = {tmp_path / 'base'}\n"
        f"transplant_path = {tmp_path / 'transplant'}\n"
        "landing_dir = loongforge/embodied\n"
        "scope = all\n"
    )
    out = tmp_path / "handoff"
    assert main(["synth", text, "--out", str(out)]) == 0
    assert (out / "SYNTHESIS.md").is_file()
    assert (out / "SYNTHESIS.json").is_file()
    assert not (out / "spec.json").exists()


def test_pipeline_removes_spec_kept_under_temp(tmp_path):
    from dataclasses import replace

    from loongforge.embodied.rsi_workflow.model_migration.core.pipeline import Pipeline
    from loongforge.embodied.rsi_workflow.model_migration.core.workspace import TempWorkspace

    class _BuiltinStub:
        name = "builtin"

        def run(self, prompt, cwd, timeout_s):
            return AgentResult("builtin", 0, Path(prompt.payload["run_dir"]) / "stub.log", 0.0)

    workspace = TempWorkspace("pytest-spec")
    workspace.create()
    (workspace.path / "spec.json").write_text(
        json.dumps({"model": "demo", "generator": "generator.py", "probe": "probe.py"})
    )
    try:
        config = replace(_config(tmp_path), spec_path=workspace.path / "spec.json")
        Pipeline(config, _BuiltinStub(), run_root=tmp_path / "run-spec").run()
        assert not workspace.path.exists()
    finally:
        workspace.cleanup()
