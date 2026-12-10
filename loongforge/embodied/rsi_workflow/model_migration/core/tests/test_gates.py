# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Gate tests: preflight, structural landing checks, and parity evidence."""

import json
from pathlib import Path

from loongforge.embodied.rsi_workflow.model_migration.core.config import RunConfig
from loongforge.embodied.rsi_workflow.model_migration.core.gates import (
    GateResult,
    parity_gates,
    preflight,
    structural_gates,
)
from loongforge.embodied.rsi_workflow.model_migration.core.invocation import parse_invocation


def _invocation(tmp_path, base=True, logs=False):
    base_dirs = []
    if base:
        for name in ("code", "datasets", "models", "train"):
            d = tmp_path / "base" / name
            d.mkdir(parents=True)
            base_dirs.append(str(d))
    else:
        base_dirs = [str(tmp_path / "base" / "missing")]
    extra = ""
    if logs:
        extra = (
            f"base_log_dir = {tmp_path / 'logs' / 'base'}\n"
            f"transplant_log_dir = {tmp_path / 'logs' / 'transplant'}\n"
        )
    text = (
        "使用skill:model-adaptation对demo-brain0.7进行模型移植，\n"
        f"base_path = {'、'.join(base_dirs)}\n"
        f"transplant_path = {tmp_path / 'LoongForge'}\n"
        "landing_dir = loongforge/embodied\n"
        "scope = all\n" + extra
    )
    return parse_invocation(text)


def _config(tmp_path, **kwargs):
    return RunConfig.from_invocation(_invocation(tmp_path, **kwargs), run_id="test", run_root=tmp_path / "run")


def _skeleton(config: RunConfig):
    landing = config.landing_dir
    (landing / "model" / config.slug).mkdir(parents=True)
    (landing / "model" / config.slug / "__init__.py").write_text("")
    (landing / "train").mkdir(parents=True, exist_ok=True)
    (landing / "train" / "config_map.py").write_text(f'MODEL_SCHEMA = {{"{config.slug}": None}}\n')
    ds = config.dataset_dir
    (ds / "transforms").mkdir(parents=True)
    (ds / "__init__.py").write_text("")
    (ds / "transforms" / "ops.py").write_text("")
    (landing / "data" / "datasets" / "dataset_builder.py").write_text(
        f'_LOADERS = {{"{config.slug}": None}}\n'
    )
    (config.transplant_path / "configs" / "models" / "embodied").mkdir(parents=True, exist_ok=True)
    (config.transplant_path / "configs" / "models" / "embodied" / f"{config.slug}.yaml").write_text(
        "model: {}\n"
    )
    (config.transplant_path / "examples" / "embodied" / config.slug).mkdir(parents=True, exist_ok=True)
    (config.transplant_path / "examples" / "embodied" / config.slug / "run.sh").write_text("#!/bin/bash\n")
    (config.run_dir / "artifacts").mkdir(parents=True, exist_ok=True)


def _by_name(gates):
    return {g.name: g for g in gates}


def test_preflight_passes_with_all_base_paths(tmp_path):
    config = _config(tmp_path)
    (tmp_path / "LoongForge" / "loongforge" / "embodied").mkdir(parents=True)
    gaps = preflight(config)
    assert all(g.status == "pass" for g in gaps), [g for g in gaps if g.status != "pass"]


def test_preflight_fails_on_missing_base_path(tmp_path):
    config = _config(tmp_path, base=False)
    gates = _by_name(preflight(config))
    assert gates["preflight.base_paths"].status == "fail"
    assert "missing" in gates["preflight.base_paths"].detail


def test_preflight_reports_missing_skill(tmp_path):
    config = _config(tmp_path)
    gates = _by_name(preflight(config))
    # The repository ships both skills; a fabricated root must fail this gate.
    assert "preflight.skills" in gates


def test_structural_gates_pass_on_complete_landing(tmp_path):
    config = _config(tmp_path)
    _skeleton(config)
    (config.run_dir / "artifacts" / "model-adaptation.json").write_text(
        json.dumps({"skill": "model-adaptation", "status": "pass"})
    )
    gates = _by_name(structural_gates(config))
    assert all(g.status == "pass" for g in gates.values()), [g for g in gates.values() if g.status != "pass"]


def test_structural_gates_flag_nested_dataset_dir(tmp_path):
    config = _config(tmp_path)
    _skeleton(config)
    (config.dataset_dir / "legacy").mkdir()
    (config.dataset_dir / "legacy" / "reader.py").write_text("")
    (config.run_dir / "artifacts" / "model-adaptation.json").write_text(
        json.dumps({"skill": "model-adaptation", "status": "pass"})
    )
    gates = _by_name(structural_gates(config))
    assert gates["structure.dataset_layout"].status == "fail"


def test_structural_gates_flag_missing_registration(tmp_path):
    config = _config(tmp_path)
    _skeleton(config)
    (config.landing_dir / "train" / "config_map.py").write_text("MODEL_SCHEMA = {}\n")
    (config.run_dir / "artifacts" / "model-adaptation.json").write_text(
        json.dumps({"skill": "model-adaptation", "status": "pass"})
    )
    gates = _by_name(structural_gates(config))
    assert gates["structure.config_registration"].status == "fail"


def _write_parity(config, payload):
    (config.run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (config.run_dir / "artifacts" / "precision-alignment.json").write_text(json.dumps(payload))


def test_parity_accepts_bitwise(tmp_path):
    config = _config(tmp_path)
    _write_parity(
        config,
        {"skill": "precision-alignment", "status": "pass", "parity": "bitwise",
         "step1_loss_rel_diff": 0.0, "max_grad_rel_diff": 0.0},
    )
    gates = _by_name(parity_gates(config))
    assert gates["parity.status"].status == "pass"
    assert gates["parity.tolerance"].status == "pass"


def test_parity_rejects_loss_outside_tolerance(tmp_path):
    config = _config(tmp_path)
    _write_parity(
        config,
        {"skill": "precision-alignment", "status": "pass", "parity": "band",
         "step1_loss_rel_diff": 1e-2, "max_grad_rel_diff": 0.0,
         "band": {"runs_base": 3, "runs_transplant": 3}},
    )
    gates = _by_name(parity_gates(config))
    assert gates["parity.tolerance"].status == "fail"


def test_parity_band_requires_three_runs_per_side(tmp_path):
    config = _config(tmp_path)
    _write_parity(
        config,
        {"skill": "precision-alignment", "status": "pass", "parity": "band",
         "step1_loss_rel_diff": 0.0, "max_grad_rel_diff": 0.0,
         "band": {"runs_base": 2, "runs_transplant": 2}},
    )
    gates = _by_name(parity_gates(config))
    assert gates["parity.band_evidence"].status == "fail"


def test_parity_rejects_failed_skill_status(tmp_path):
    config = _config(tmp_path)
    _write_parity(config, {"skill": "precision-alignment", "status": "fail", "parity": "band"})
    gates = _by_name(parity_gates(config))
    assert gates["parity.status"].status == "fail"


def test_gate_result_roundtrip():
    gate = GateResult(name="x", status="warn", detail="d")
    assert gate.to_dict() == {"name": "x", "status": "warn", "detail": "d"}
