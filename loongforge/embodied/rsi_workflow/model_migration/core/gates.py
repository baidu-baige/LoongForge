# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic gates around the two skills.

The skills do the substantive work.  These gates are the RSI's own audit: they
verify that the run was launched against real inputs, that the migration landed
in the framework's registries and conventions, and that the precision evidence
is present and within the configured tolerance.  They are structural evidence,
not a replacement for the precision probes described in the skill.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import RunConfig
from .dataset_layout import validate_flat
from .models import resolve_model_package
from .paths import is_writable_dir, is_within

__all__ = [
    "GateResult",
    "has_failures",
    "parity_gates",
    "preflight",
    "structural_gates",
]

PASS = "pass"
FAIL = "fail"
WARN = "warn"
SKIP = "skip"

_PASS_STATUSES = {"pass", "ok", "done", "success", "succeeded", "green"}


@dataclass(frozen=True)
class GateResult:
    name: str
    status: str
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status != FAIL

    def to_dict(self) -> dict:
        return {"name": self.name, "status": self.status, "detail": self.detail}


def has_failures(gates: list[GateResult]) -> bool:
    return any(gate.status == FAIL for gate in gates)


def preflight(config: RunConfig) -> list[GateResult]:
    gates: list[GateResult] = []

    missing = [str(path) for path in config.base_paths if not path.is_dir()]
    gates.append(
        GateResult(
            "preflight.base_paths",
            FAIL if missing else PASS,
            f"missing or not a directory: {missing}" if missing else f"{len(config.base_paths)} base root(s) present",
        )
    )

    transplant_ok = config.transplant_path.is_dir()
    landing_ok = config.landing_dir.is_dir()
    gates.append(
        GateResult(
            "preflight.transplant",
            PASS if transplant_ok and landing_ok and is_within(config.landing_dir, config.transplant_path) else FAIL,
            f"transplant={config.transplant_path} landing={config.landing_dir}",
        )
    )

    gates.append(
        GateResult(
            "preflight.landing",
            PASS if landing_ok and is_writable_dir(config.landing_dir) else FAIL,
            f"landing dir exists and is writable: {config.landing_dir}" if landing_ok else f"missing landing dir: {config.landing_dir}",
        )
    )

    missing_skills = [
        name
        for name in ("model-adaptation", "precision-alignment")
        if not (config.skills_root / name / "SKILL.md").is_file()
    ]
    gates.append(
        GateResult(
            "preflight.skills",
            FAIL if missing_skills else PASS,
            f"missing SKILL.md for: {missing_skills}" if missing_skills else f"skills root: {config.skills_root}",
        )
    )

    log_ok = (
        config.base_log_dir != config.transplant_log_dir
        and is_writable_dir(config.base_log_dir)
        and is_writable_dir(config.transplant_log_dir)
    )
    gates.append(
        GateResult(
            "preflight.log_dirs",
            PASS if log_ok else FAIL,
            f"base_log={config.base_log_dir} transplant_log={config.transplant_log_dir}",
        )
    )

    slug_ok = bool(config.slug) and "/" not in config.slug and "\\" not in config.slug
    gates.append(
        GateResult(
            "preflight.model_name",
            PASS if slug_ok else FAIL,
            f"model={config.model} slug={config.slug}",
        )
    )

    inside_base = [
        str(base) for base in config.base_paths if is_within(config.transplant_path, base)
    ]
    gates.append(
        GateResult(
            "preflight.transplant_not_in_base",
            FAIL if inside_base else PASS,
            f"transplant is inside read-only BASE: {inside_base}" if inside_base else "transplant is outside every BASE root",
        )
    )

    gates.append(
        GateResult(
            "preflight.dataset_dir",
            PASS if is_writable_dir(config.dataset_dir) else FAIL,
            f"dataset dir: {config.dataset_dir}",
        )
    )

    return gates


def _read_json(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _artifact_status(payload: dict | None) -> str:
    if payload is None:
        return ""
    return str(payload.get("status", "")).strip().lower()


def structural_gates(config: RunConfig) -> list[GateResult]:
    gates: list[GateResult] = []
    landing = config.landing_dir
    slug = config.slug

    artifact = config.artifact_path("model-adaptation")
    payload = _read_json(artifact)
    gates.append(
        GateResult(
            "structure.adaptation_artifact",
            PASS if payload is not None and _artifact_status(payload) in _PASS_STATUSES else FAIL,
            f"{artifact} (status={_artifact_status(payload) or 'missing'})",
        )
    )

    model_package = resolve_model_package(landing, config.model)
    gates.append(
        GateResult(
            "structure.model_package",
            PASS if model_package and (model_package / "__init__.py").is_file() else FAIL,
            f"model package: {model_package or landing / 'model' / slug}",
        )
    )

    config_map = landing / "train" / "config_map.py"
    config_map_text = config_map.read_text(errors="ignore") if config_map.is_file() else ""
    gates.append(
        GateResult(
            "structure.config_registration",
            PASS if slug in config_map_text else FAIL,
            f"'{slug}' in {config_map}" if slug in config_map_text else f"'{slug}' is not registered in {config_map}",
        )
    )

    dataset_init = config.dataset_dir / "__init__.py"
    gates.append(
        GateResult(
            "structure.dataset_package",
            PASS if dataset_init.is_file() else FAIL,
            f"dataset package: {config.dataset_dir}",
        )
    )

    builder = landing / "data" / "datasets" / "dataset_builder.py"
    builder_text = builder.read_text(errors="ignore") if builder.is_file() else ""
    gates.append(
        GateResult(
            "structure.dataset_builder",
            PASS if slug in builder_text else FAIL,
            f"'{slug}' in {builder}" if slug in builder_text else f"'{slug}' is not registered in {builder}",
        )
    )

    violations = validate_flat(config.dataset_dir)
    gates.append(
        GateResult(
            "structure.dataset_layout",
            FAIL if violations else PASS,
            "; ".join(violations) if violations else f"flat dataset dir: {config.dataset_dir}",
        )
    )

    config_root = config.transplant_path / "configs" / "models"
    yaml_matches = sorted(config_root.glob(f"**/{slug}.yaml")) if config_root.is_dir() else []
    gates.append(
        GateResult(
            "structure.config_yaml",
            PASS if yaml_matches else FAIL,
            f"config yaml: {yaml_matches[0]}" if yaml_matches else f"no {slug}.yaml under {config_root}",
        )
    )

    example_dir = config.example_dir
    has_example = example_dir.is_dir() and any(path.is_file() for path in example_dir.rglob("*"))
    gates.append(
        GateResult(
            "structure.example",
            PASS if has_example else FAIL,
            f"example dir: {example_dir}",
        )
    )

    return gates


def _as_float(payload: dict, key: str) -> float | None:
    value = payload.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parity_gates(config: RunConfig) -> list[GateResult]:
    artifact = config.artifact_path("precision-alignment")
    payload = _read_json(artifact)
    gates: list[GateResult] = []

    status = _artifact_status(payload)
    gates.append(
        GateResult(
            "parity.status",
            PASS if payload is not None and status in _PASS_STATUSES else FAIL,
            f"{artifact} (status={status or 'missing'})",
        )
    )

    if payload is None:
        gates.append(GateResult("parity.tolerance", FAIL, "no precision-alignment artifact"))
        gates.append(GateResult("parity.band_evidence", SKIP, "no artifact"))
        gates.append(GateResult("parity.logs", WARN, "no artifact"))
        return gates

    parity = str(payload.get("parity", "")).strip().lower()
    loss_diff = _as_float(payload, "step1_loss_rel_diff")
    grad_diff = _as_float(payload, "max_grad_rel_diff")

    if parity == "bitwise":
        tolerance_ok = (loss_diff or 0.0) <= config.loss_rel_tol and (
            grad_diff or 0.0
        ) <= config.grad_rel_tol
        detail = (
            f"bitwise: step1_loss_rel_diff={loss_diff} max_grad_rel_diff={grad_diff} "
            f"(tol {config.loss_rel_tol}/{config.grad_rel_tol})"
        )
    elif parity == "band":
        tolerance_ok = (
            loss_diff is not None
            and grad_diff is not None
            and loss_diff <= config.loss_rel_tol
            and grad_diff <= config.grad_rel_tol
        )
        detail = (
            f"band: step1_loss_rel_diff={loss_diff} max_grad_rel_diff={grad_diff} "
            f"(tol {config.loss_rel_tol}/{config.grad_rel_tol})"
        )
    else:
        tolerance_ok = False
        detail = f"unknown parity mode '{parity}'; expected 'bitwise' or 'band'"

    gates.append(GateResult("parity.tolerance", PASS if tolerance_ok else FAIL, detail))

    band = payload.get("band") or {}
    if parity == "band":
        try:
            runs_base = int(band.get("runs_base", 0))
            runs_transplant = int(band.get("runs_transplant", 0))
        except (TypeError, ValueError):
            runs_base = runs_transplant = 0
        evidence_ok = runs_base >= 3 and runs_transplant >= 3
        gates.append(
            GateResult(
                "parity.band_evidence",
                PASS if evidence_ok else FAIL,
                f"runs_base={runs_base} runs_transplant={runs_transplant} (need >=3 each)",
            )
        )
    else:
        gates.append(
            GateResult("parity.band_evidence", SKIP, "bitwise parity needs no run-to-run band")
        )

    log_paths = [
        Path(path).expanduser()
        for path in (payload.get("logs") or {}).values()
        if isinstance(path, str) and path
    ]
    log_paths.extend([config.base_log_dir, config.transplant_log_dir])
    populated = [path for path in log_paths if path.exists() and any(p.is_file() for p in path.rglob("*"))]
    gates.append(
        GateResult(
            "parity.logs",
            PASS if populated else WARN,
            f"populated log dirs: {[str(path) for path in populated]}" if populated else "no run logs found; attach base/transplant logs",
        )
    )

    return gates
