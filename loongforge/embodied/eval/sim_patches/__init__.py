# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in patches applied inside RoboDojo's Isaac Sim process.

Some evaluation-speed problems live in the benchmark's own env code (per-substep tensor
clones, a control expansion computed once per robot, PhysX running single-threaded). We do
not edit the RoboDojo checkout and we do not add launch flags for them: the checkout stays
exactly as published, so a user runs the official client unchanged.

Instead the runner puts ``sim_patches/bootstrap`` on ``PYTHONPATH`` and names the wanted
patches in ``LOONGFORGE_ROBODOJO_SIM_PATCHES``. Python imports ``bootstrap/sitecustomize.py``
at interpreter start -- before ``main.py``, before the Isaac app launches -- and that calls
:func:`install_from_env` here, which defers each patch until the module it targets is first
imported.

Writing a patch:

- Register it with :func:`register`: the target module, the callable that applies it, and the
  fingerprint of every function it replaces or depends on.
- Fingerprints are SHA-256 over the target's source. If a RoboDojo (or Isaac Lab) version
  changes that source, the patch **refuses to apply and the process exits**. A silently
  skipped patch would be worse than a crash: the switch would be on, the run would look
  valid, and the measured gain would be noise.
- Keep patch modules free of ``loongforge`` imports: they run in RoboDojo's own environment.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.abc
import importlib.util
import inspect
import os
import sys
import textwrap
from typing import Any, Callable, Dict, List, Tuple

ENV_VAR = "LOONGFORGE_ROBODOJO_SIM_PATCHES"

# name -> (target module, apply callable, {"<dotted target>": "<sha256 prefix>"})
_REGISTRY: Dict[str, Tuple[str, Callable[[Any], None], Dict[str, str]]] = {}
_PENDING: Dict[str, List[str]] = {}
_APPLIED: List[str] = []


def register(name: str, module: str, apply: Callable[[Any], None], fingerprints: Dict[str, str]) -> None:
    """Make patch ``name`` available; it patches ``module`` once that module is imported."""
    _REGISTRY[name] = (module, apply, fingerprints)


def fingerprint(obj: Any) -> str:
    """SHA-256 (first 16 hex chars) of ``obj``'s dedented source."""
    source = textwrap.dedent(inspect.getsource(obj))
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


def check_fingerprints(module: Any, expected: Dict[str, str]) -> None:
    """Raise unless every named attribute of ``module`` still has its recorded source hash."""
    for dotted, want in expected.items():
        target: Any = module
        for part in dotted.split("."):
            target = getattr(target, part)
        got = fingerprint(target)
        if got != want:
            raise RuntimeError(
                f"sim patch target {module.__name__}.{dotted} changed: fingerprint {got}, "
                f"expected {want}. Re-read the function, update the patch and its fingerprint; "
                f"do not skip it silently -- the run would report a gain the patch never made."
            )


class _ApplyOnImport(importlib.abc.MetaPathFinder):
    """Apply the registered patches right after their target module executes.

    The patch targets are RoboDojo / Isaac Lab functions, which do not exist yet when the
    bootstrap runs. Sitting first on ``sys.meta_path`` lets this finder delegate the real
    lookup and wrap the loader, so the callback runs once, immediately after the module body.
    """

    def find_spec(self, fullname, path=None, target=None):
        """Wrap the loader of a module some pending patch is waiting for."""
        if fullname not in _PENDING:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        inner_exec = spec.loader.exec_module

        def exec_module(module, _inner=inner_exec, _name=fullname):
            _inner(module)
            _apply_pending(_name, module)

        spec.loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


_FINDER = _ApplyOnImport()


def _apply_pending(module_name: str, module: Any) -> None:
    """Run every patch waiting for ``module_name`` (fingerprints first)."""
    for name in _PENDING.pop(module_name, []):
        _, apply, expected = _REGISTRY[name]
        check_fingerprints(module, expected)
        apply(module)
        _APPLIED.append(name)
        print(f"[loongforge sim patch] applied {name} to {module_name}", flush=True)


def install(names: List[str]) -> None:
    """Arm the named patches; each applies when its target module is first imported."""
    unknown = [name for name in names if name not in _REGISTRY]
    if unknown:
        raise RuntimeError(f"unknown sim patches {unknown}; known: {sorted(_REGISTRY)}")
    for name in names:
        module_name = _REGISTRY[name][0]
        _PENDING.setdefault(module_name, []).append(name)
        if module_name in sys.modules:  # already imported: patch it now
            _apply_pending(module_name, sys.modules[module_name])
    if _PENDING and _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)


def install_from_env() -> List[str]:
    """Arm the patches named in ``LOONGFORGE_ROBODOJO_SIM_PATCHES`` (comma-separated)."""
    names = [part.strip() for part in os.environ.get(ENV_VAR, "").split(",") if part.strip()]
    if not names:
        return []
    from loongforge.embodied.eval.sim_patches import (  # noqa: F401  (import registers them)
        joint_state_nocopy,
        physx_threads,
    )

    install(names)
    return names
