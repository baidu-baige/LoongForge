# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Model-agnostic port-profile plumbing."""

import json

import pytest

from loongforge.embodied.rsi_workflow.model_migration.core.port import (
    PortContext,
    compile_sources,
    load_plugin,
    load_spec,
    resolve_spec_path,
)

PLUGIN = """\
def generate(ctx):
    return {"status": "pass", "summary": "ok", "changed_files": [], "errors": []}


def probe(ctx):
    return {"status": "pass", "step1": {"loss_rel_diff": 0.0}}
"""


def _profile(tmp_path, **overrides):
    (tmp_path / "generator.py").write_text(PLUGIN)
    spec = {"model": "demo", "generator": "generator.py", "probe": "generator.py"}
    spec.update(overrides)
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    return path


def _ctx(tmp_path, spec_path, log):
    return PortContext(
        model="demo-model0.7",
        slug="demo_model07",
        base_paths=(tmp_path / "base",),
        transplant=tmp_path,
        landing=tmp_path / "landing",
        dataset_dir=tmp_path / "landing" / "data" / "datasets" / "demo_model07",
        run_dir=tmp_path / "run",
        base_log_dir=tmp_path / "base_log",
        transplant_log_dir=tmp_path / "transplant_log",
        spec_path=spec_path,
        spec=load_spec(spec_path),
        log=log,
    )


def test_explicit_spec_path_wins(tmp_path):
    spec = _profile(tmp_path)
    payload = {"spec_path": str(spec), "landing_dir": str(tmp_path), "slug": "demo_model07"}
    assert resolve_spec_path(payload) == spec.resolve()


def test_spec_path_falls_back_to_landing_convention(tmp_path):
    landing = tmp_path / "landing"
    port_dir = landing / "rsi" / "ports" / "demo_model07"
    port_dir.mkdir(parents=True)
    spec = port_dir / "spec.json"
    spec.write_text(json.dumps({"model": "demo"}))
    payload = {"landing_dir": str(landing), "slug": "demo_model07"}
    assert resolve_spec_path(payload) == spec.resolve()


def test_missing_spec_is_actionable(tmp_path):
    with pytest.raises(FileNotFoundError, match="spec_path"):
        resolve_spec_path({"landing_dir": str(tmp_path), "slug": "demo_model07"})


def test_load_plugin_by_relative_path(tmp_path):
    spec_path = _profile(tmp_path)
    ctx = _ctx(tmp_path, spec_path, open(tmp_path / "log.txt", "w"))
    try:
        module = load_plugin(ctx, "generator")
        assert module.generate(ctx)["status"] == "pass"
        assert module.probe(ctx)["step1"]["loss_rel_diff"] == 0.0
    finally:
        ctx.log.close()


def test_compile_sources_reports_syntax_errors(tmp_path):
    model_dir = tmp_path / "landing" / "model" / "demo_model07"
    model_dir.mkdir(parents=True)
    (model_dir / "good.py").write_text("x = 1\n")
    (model_dir / "bad.py").write_text("def broken(:\n")
    results, errors = compile_sources("demo_model07", tmp_path / "landing", tmp_path / "absent")
    assert results["modules_compile"] is False
    assert any("bad.py" in item for item in errors)


def test_compile_sources_passes_clean_tree(tmp_path):
    model_dir = tmp_path / "landing" / "model" / "demo_model07"
    model_dir.mkdir(parents=True)
    (model_dir / "ok.py").write_text("x = 1\n")
    results, errors = compile_sources("demo_model07", tmp_path / "landing", tmp_path / "absent")
    assert results["modules_compile"] is True
    assert errors == []
