# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Model-agnostic port-profile plumbing for the builtin agent.

The RSI core contains no model knowledge. A run points at a *port profile* — a
JSON file supplied through the invocation's ``spec_path``::

    {
      "model": "<display name>",
      "generator": "generator.py",   # optional: module exposing generate(ctx)
      "probe": "probe.py"            # optional: module exposing probe(ctx)
    }

Relative plugin paths are resolved against the spec file's directory. The
plugins own every model-specific detail (source layout, naming, import rewrites,
generated templates, probe dimensions); this module only builds the context and
loads the code.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

__all__ = [
    "PortContext",
    "compile_sources",
    "load_plugin",
    "load_spec",
    "resolve_spec_path",
]

_GENERATED_DIRS = ("model", "data/datasets")


@dataclass
class PortContext:
    """Everything a port profile may use, resolved from the skill payload."""

    model: str
    slug: str
    base_paths: tuple[Path, ...]
    transplant: Path
    landing: Path
    dataset_dir: Path
    run_dir: Path
    base_log_dir: Path
    transplant_log_dir: Path
    spec_path: Path
    spec: dict
    log: TextIO


def resolve_spec_path(payload: dict) -> Path:
    """Resolve the port profile for this run.

    Precedence: explicit ``spec_path`` from the invocation, then the
    convention ``<landing>/rsi/ports/<slug>/spec.json``.
    """

    raw = payload.get("spec_path")
    if raw:
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"port profile not found: {path}")
        return path

    landing = Path(payload["landing_dir"])
    candidate = landing / "rsi" / "ports" / payload["slug"] / "spec.json"
    if candidate.is_file():
        return candidate.resolve()

    raise FileNotFoundError(
        "no port profile: pass `spec_path = <spec.json>` in the invocation or "
        f"place one at {candidate}"
    )


def load_spec(path: Path) -> dict:
    spec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError(f"port profile must be a JSON object: {path}")
    for key in ("generator", "probe"):
        value = spec.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"port profile field {key!r} must be a path string")
    return spec


def load_plugin(ctx: PortContext, key: str):
    """Import a plugin module declared by the profile, or return ``None``."""

    relative = ctx.spec.get(key)
    if not relative:
        return None
    path = (ctx.spec_path.parent / relative).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"port profile {key!r} module not found: {path}")

    name = f"_rsi_port_{key}_{ctx.slug}_{abs(hash(str(path))) & 0xFFFF:x}"
    module_spec = importlib.util.spec_from_file_location(name, path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"cannot import port plugin: {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module


def compile_sources(slug: str, landing: Path, dataset_dir: Path) -> tuple[dict[str, bool], list[str]]:
    """Compile every generated module under the landing dirs.

    Model-agnostic: the path conventions are the framework's, not the model's.
    """

    results: dict[str, bool] = {}
    errors: list[str] = []
    model_dir = landing / "model" / slug

    roots = [model_dir]
    if dataset_dir.is_dir():
        roots.append(dataset_dir)

    ok = True
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            try:
                compile(path.read_text(encoding="utf-8"), str(path), "exec")
            except SyntaxError as exc:
                ok = False
                errors.append(f"syntax error in {path}: {exc.msg} (line {exc.lineno})")
    results["modules_compile"] = ok
    return results, errors


def as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}
