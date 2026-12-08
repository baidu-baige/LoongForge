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
- Targets inside a Kit extension (``isaaclab.*``) are imported by Kit's own loader, which
  bypasses ``sys.meta_path``; :data:`SWEEP_TRIGGERS` covers them. Whatever the route, the log
  carries one ``applied <name> to <module>`` line per patch per sim process, and an
  ``ERROR: never applied`` line at exit if one did not run -- check it before trusting a round.
- Keep patch modules free of ``loongforge`` imports: they run in RoboDojo's own environment.
"""

from __future__ import annotations

import atexit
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

# RoboDojo modules that the sim process imports through the normal import system, after Kit
# has started its extensions and before the simulation context exists. Kit loads an extension's
# Python package with its own loader, which never consults ``sys.meta_path``, so a patch whose
# target lives in an extension (``isaaclab.*``) is not seen by the finder below -- that is how
# physx_threads silently stayed unapplied on 11-27. Importing one of these triggers a sweep that
# applies every pending patch whose target is already in ``sys.modules``.
SWEEP_TRIGGERS = ("env.environment.base_env", "env.robot_manager.robot_manager")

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
            if _PENDING.get(fullname):
                raise RuntimeError(
                    f"sim patches {_PENDING[fullname]} wait for {fullname}, which has no loader "
                    f"to wrap (spec={spec}). Refusing to let the import proceed unpatched."
                )
            return None
        inner_exec = spec.loader.exec_module

        def exec_module(module, _inner=inner_exec, _name=fullname):
            _inner(module)
            _apply_pending(_name, module)
            _sweep_imported()

        spec.loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


_FINDER = _ApplyOnImport()


def _say(message: str) -> None:
    """Diagnostics go to stderr.

    RoboDojo's ``scripts/eval_policy.sh`` resolves its sim config with
    ``sim_cfg_name="$(python3 -c ...)"``, and the sim process inherits
    ``LOONGFORGE_ROBODOJO_SIM_PATCHES``, so that helper arms the patches too. Anything printed
    on stdout lands inside the captured variable and the client dies with "Sim config file not
    found" (seen 11-27). Stderr still reaches the unit's log, which is where these lines are read.
    """
    print(message, file=sys.stderr, flush=True)


def _apply_pending(module_name: str, module: Any) -> None:
    """Run every patch waiting for ``module_name`` (fingerprints first)."""
    for name in _PENDING.pop(module_name, []):
        _, apply, expected = _REGISTRY[name]
        check_fingerprints(module, expected)
        apply(module)
        _APPLIED.append(name)
        _say(f"[loongforge sim patch] applied {name} to {module_name}")


def _sweep_imported() -> None:
    """Apply pending patches whose target module is already imported (see SWEEP_TRIGGERS)."""
    for module_name in [name for name in _PENDING if name in sys.modules]:
        _apply_pending(module_name, sys.modules[module_name])


def _report_unapplied() -> None:
    """At exit, say which armed patches never ran: the switch was on but the code was not.

    Only in a process that started Isaac: the short ``python3 -c`` helpers of the official
    scripts arm the patches as well and have nothing to patch, so they would print this every
    time and bury the one line that matters.
    """
    missing = {module: names for module, names in _PENDING.items() if names}
    isaac = any(name.split(".")[0] in ("omni", "isaacsim", "isaaclab") for name in sys.modules)
    if missing and isaac:
        _say(
            f"[loongforge sim patch] ERROR: never applied {missing}; the target modules were not "
            "imported in this process, so the measured run does NOT include these patches"
        )


def install(names: List[str]) -> None:
    """Arm the named patches; each applies when its target module is first imported."""
    unknown = [name for name in names if name not in _REGISTRY]
    if unknown:
        raise RuntimeError(f"unknown sim patches {unknown}; known: {sorted(_REGISTRY)}")
    for name in names:
        module_name = _REGISTRY[name][0]
        _PENDING.setdefault(module_name, []).append(name)
    _say(
        "[loongforge sim patch] armed "
        + ", ".join(f"{name} -> {_REGISTRY[name][0]}" for name in names)
    )
    _sweep_imported()  # a target that is already imported is patched right away
    if _PENDING:
        for trigger in SWEEP_TRIGGERS:
            _PENDING.setdefault(trigger, [])
        if _FINDER not in sys.meta_path:
            sys.meta_path.insert(0, _FINDER)
        _sweep_imported()
        atexit.register(_report_unapplied)


def install_from_env() -> List[str]:
    """Arm the patches named in ``LOONGFORGE_ROBODOJO_SIM_PATCHES`` (comma-separated)."""
    names = [part.strip() for part in os.environ.get(ENV_VAR, "").split(",") if part.strip()]
    if not names:
        return []
    from loongforge.embodied.eval.sim_patches import (  # noqa: F401  (import registers them)
        joint_state_nocopy,
        physx_threads,
        unpaced_render,
        usd_extra_listeners,
        usd_ui_listeners,
    )

    install(names)
    return names
