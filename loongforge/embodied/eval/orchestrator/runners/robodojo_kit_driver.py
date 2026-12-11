# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run several RoboDojo units in ONE Isaac Sim process (Kit reuse).

RoboDojo's official client is a single-unit program: ``src/eval_client/main.py`` creates the
``SimulationApp`` at *import time* and ``main()`` builds one ``EvalEnv`` from the module-level
``args_cli``, runs the episode loop and closes the app at the end. A unit therefore pays the
Kit start once; a sharded run pays it once per shard.

This module turns that client into a loop over units without modifying it. The unit queue is
read from ``LOONGFORGE_KIT_QUEUE`` (written by
:mod:`loongforge.embodied.eval.orchestrator.runners.robodojo_runner`), the official module is
imported once under the name ``robodojo_eval_main`` with a ``sys.argv`` that mirrors
``scripts/eval_policy.sh``, and for every unit it

1. sets ``ROBODOJO_RUN_ID`` / ``EVAL_NUM`` (the official client reads them inside ``main()``,
   and derives its result directory, videos and resume manifest from the run id),
2. rewrites the module-level ``args_cli`` fields ``main()`` consumes,
3. recomputes ``enable_monitor`` (it depends on the unit's task config),
4. calls ``main()`` -- which rebuilds the env (and the sim context) from scratch, the same
   path the official client already takes when it re-opens the env between batches -- and
   writes a ``kit_unit.done`` marker on success,
5. drops the env reference and runs ``gc.collect()``, logging RSS / CUDA-allocated so a
   single-GPU run can show whether anything grows per unit.

The per-unit layout restriction (``_resume_<run_id>.json``) is written by the *runner*
before the sim starts, one per unit: a restarted driver therefore finds each unit's manifest
exactly as it left it, and a unit that already finished is recognised by its marker and
skipped.

``main()`` calls ``simulation_app.close()`` on every return, which would tear Kit down after
the first unit; a proxy around ``simulation_app`` swallows those calls and only forwards the
driver's own final one. A fatal sim failure (PhysX ``SystemExit(99)``, or the process dying
with SIGABRT/SIGSEGV) stops the remaining units and exits with the same code, so the
``eval_policy.sh`` retry loop restarts the whole group against a fresh Kit instead of
carrying a half-broken one forward.

This file must stay import-free of ``loongforge``: it runs in RoboDojo's Isaac Sim Python,
which only has the RoboDojo checkout (and ``XPolicyLab``) on ``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import signal
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence

#: Environment variable naming the queue file (one JSON list, one entry per unit).
QUEUE_ENV = "LOONGFORGE_KIT_QUEUE"
#: Environment variable overriding where per-unit completion markers are written.
MARKER_DIR_ENV = "LOONGFORGE_KIT_MARKER_DIR"
#: Environment variable naming the XPolicyLab plugin (overridable per queue entry).
POLICY_NAME_ENV = "LOONGFORGE_KIT_POLICY_NAME"
#: Module name the official client is imported under (keeps it out of ``__main__``).
MODULE_NAME = "robodojo_eval_main"
#: XPolicyLab plugin name used when neither the queue entry nor the environment says.
DEFAULT_POLICY_NAME = "LoongForge"
#: ``scripts/eval_policy.sh`` enables these Kit extensions for every official client run.
KIT_ENABLE_EXTS = ("isaacsim.replicator.behavior", "isaacsim.sensors.camera")
#: Name of the per-unit completion marker inside the unit's output directory.
MARKER_NAME = "kit_unit.done"
#: Exit codes ``eval_policy.sh`` treats as "restart the client" (PhysX fatal / SIGABRT /
#: SIGSEGV). The driver must pass them through unchanged so the bash loop can do that.
SHELL_RESTART_CODES = (99, 134, 139)
#: ``args_cli`` attributes the official ``main()`` reads and a unit may change.
UNIT_ARG_FIELDS = (
    "task_name",
    "num_envs",
    "env_cfg_type",
    "device_id",
    "policy_name",
    "port",
    "host",
    "protocol",
    "policy_server_url",
    "additional_info",
    "seed",
)
#: Fields that must be identical for every unit of one Kit process.
HOMOGENEOUS_FIELDS = ("device_id", "policy_name")


def _log(message: str) -> None:
    """Prefixed, line-buffered progress line on stdout (the runner tees it to a log)."""
    print(f"[kit-reuse] {message}", flush=True)


def _as_int(value: Any, field: str, unit_index: int) -> int:
    """Parse an integer field, naming the offending unit on failure."""
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"kit unit {unit_index}: {field} must be an integer, got {value!r}") from exc


def normalize_unit(raw: Any, index: int) -> Dict[str, Any]:
    """Validate one queue entry and fill the defaults the driver needs.

    Unknown keys are ignored on purpose (diagnostics may be added later); the fields the
    official ``main()`` depends on are required, so a malformed queue fails here instead of
    in the middle of a group.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"kit unit {index} must be a mapping, got {type(raw).__name__}")
    task_name = str(raw.get("task_name") or "")
    run_id = str(raw.get("run_id") or "")
    if not task_name:
        raise ValueError(f"kit unit {index}: task_name is required")
    if not run_id:
        raise ValueError(f"kit unit {index}: run_id is required")
    num_envs = _as_int(raw.get("num_envs") if raw.get("num_envs") is not None else 1, "num_envs", index)
    if num_envs < 1:
        raise ValueError(f"kit unit {index}: num_envs must be >= 1, got {num_envs}")
    return {
        "index": index,
        "task_name": task_name,
        "layout_ids": sorted({_as_int(i, "layout_ids[]", index) for i in (raw.get("layout_ids") or [])}),
        "eval_num": _as_int(raw.get("eval_num") or 0, "eval_num", index),
        "run_id": run_id,
        "seed": _as_int(raw.get("seed") or 0, "seed", index),
        "additional_info": str(raw.get("additional_info") or ""),
        "device_id": _as_int(raw.get("device_id") if raw.get("device_id") is not None else 0, "device_id", index),
        "port": _as_int(raw.get("port") or 0, "port", index),
        "host": str(raw.get("host") or "127.0.0.1"),
        "protocol": str(raw.get("protocol") or "ws"),
        "policy_server_url": str(raw.get("policy_server_url") or ""),
        "env_cfg_type": str(raw.get("env_cfg_type") or ""),
        "num_envs": num_envs,
        "policy_name": str(raw.get("policy_name") or os.environ.get(POLICY_NAME_ENV) or DEFAULT_POLICY_NAME),
        "output_dir": str(raw.get("output_dir") or ""),
        "marker_dir": str(raw.get("marker_dir") or ""),
    }


def load_queue(path: str) -> List[Dict[str, Any]]:
    """Read and validate the unit queue (a non-empty JSON list)."""
    queue_path = pathlib.Path(path)
    if not queue_path.is_file():
        raise FileNotFoundError(f"kit unit queue not found: {queue_path}")
    raw_units = json.loads(queue_path.read_text(encoding="utf-8"))
    if not isinstance(raw_units, list) or not raw_units:
        raise ValueError(f"kit unit queue must be a non-empty JSON list: {queue_path}")
    units = [normalize_unit(raw, index) for index, raw in enumerate(raw_units)]
    if not units[0]["env_cfg_type"]:
        raise ValueError("kit unit 0: env_cfg_type is required")
    return units


def unit_eval_num(unit: Dict[str, Any]) -> int:
    """Episodes this unit may run: the layout count when restricted, else ``eval_num``.

    The runner restricts the client to the unit's layout ids through its resume manifest and
    sets the same count in ``EVAL_NUM`` (see ``robodojo_runner.write_layout_restriction``); a
    unit without ``layout_ids`` keeps the configured cap (0 = the task's native count).
    """
    layout_ids = unit.get("layout_ids") or []
    if layout_ids:
        return len(layout_ids)
    return int(unit.get("eval_num") or 0)


def check_homogeneous(units: Sequence[Dict[str, Any]]) -> None:
    """Reject a group whose units would need a different Kit process.

    ``device_id`` is consumed once, when Kit starts, and ``policy_name`` selects the
    XPolicyLab plugin package, so neither can change between units of one process.
    """
    first = units[0]
    for unit in units[1:]:
        for field in HOMOGENEOUS_FIELDS:
            if unit[field] != first[field]:
                raise ValueError(
                    f"kit units {first['index']} and {unit['index']} disagree on {field} "
                    f"({first[field]!r} vs {unit[field]!r}); one Kit process cannot switch it"
                )


def unit_argv(main_py: str, unit: Dict[str, Any]) -> List[str]:
    """The official client's arguments for one unit (mirrors ``scripts/eval_policy.sh``).

    The script is bypassed (it would start a new Python process per unit), so the flags it
    forwards are reproduced here: ``--headless`` and ``--enable_cameras`` are the mandatory
    pair, ``--kit_args`` carries the Kit extensions the script enables, and the rest are the
    ``args_cli`` fields ``main()`` reads. ``sys.argv[0]`` is set by the caller.
    """
    kit_args = " ".join(f"--enable {extension}" for extension in KIT_ENABLE_EXTS)
    policy_server_url = unit["policy_server_url"] or f"ws://{unit['host']}:{int(unit['port'])}"
    return [
        "--task_name", unit["task_name"],
        "--env_cfg_type", unit["env_cfg_type"],
        "--num_envs", str(int(unit["num_envs"])),
        "--enable_cameras",
        "--kit_args", f" {kit_args}",
        "--device_id", str(int(unit["device_id"])),
        "--policy_name", unit["policy_name"],
        "--port", str(int(unit["port"])),
        "--protocol", unit["protocol"],
        "--policy_server_url", policy_server_url,
        "--additional_info", unit["additional_info"],
        "--seed", str(int(unit["seed"])),
        "--host", unit["host"],
        "--headless",
    ]


def load_official_module(main_py: pathlib.Path):
    """Import the official client by path under ``MODULE_NAME`` without running ``main()``.

    ``importlib`` rather than ``runpy``: the module must stay importable (``main()`` is called
    explicitly per unit) and its ``args_cli`` must stay reachable for rewriting. It is
    registered in ``sys.modules`` because the official code imports its own submodules by
    package name.
    """
    spec = importlib.util.spec_from_file_location(MODULE_NAME, str(main_py))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import RoboDojo's eval client from {main_py}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


class SimulationAppGuard:
    """``simulation_app`` proxy that ignores ``close()`` until the driver allows it.

    Every other attribute goes to the real app, so the official code keeps working.
    """

    def __init__(self, app: Any) -> None:
        self._app = app
        self.allow_close = False
        self.close_calls = 0
        self.closed = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._app, name)

    def close(self) -> Any:
        """Count the call; forward it only for the driver's final shutdown."""
        self.close_calls += 1
        if not self.allow_close:
            _log(f"intercepted simulation_app.close() (#{self.close_calls}); Kit stays up")
            return None
        _log(f"final simulation_app.close() (#{self.close_calls})")
        result = self._app.close()
        self.closed = True
        return result


def marker_path(unit: Dict[str, Any]) -> pathlib.Path:
    """Completion marker of one unit (inside the unit's own output directory)."""
    directory = unit.get("marker_dir") or os.environ.get(MARKER_DIR_ENV) or unit.get("output_dir")
    if not directory:
        raise ValueError(
            f"kit unit {unit['index']} has neither output_dir nor marker_dir; "
            f"set {MARKER_DIR_ENV} or the queue entry"
        )
    return pathlib.Path(str(directory)) / MARKER_NAME


def write_marker(unit: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> pathlib.Path:
    """Record that one unit finished, so the runner can attribute its results."""
    path = marker_path(unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "index": unit["index"],
        "run_id": unit["run_id"],
        "task_name": unit["task_name"],
        "layout_ids": unit["layout_ids"],
        "eval_num": unit_eval_num(unit),
        "returncode": 0,
    }
    payload.update(extra or {})
    atomic_json(path, payload)
    return path


def read_marker(unit: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The unit's marker payload when it belongs to this unit's ``run_id``, else ``None``.

    A marker left by an earlier attempt at the same run id is what lets a restarted driver
    (the ``eval_policy.sh`` retry loop) skip the units that already finished: their resume
    manifest is gone, so re-running them would evaluate every layout of the task again.
    """
    path = marker_path(unit)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or any(
        payload.get(key) != value for key, value in {
            "run_id": unit["run_id"], "task_name": unit["task_name"],
            "layout_ids": unit["layout_ids"], "eval_num": unit_eval_num(unit),
            "returncode": 0,
        }.items()
    ):
        return None
    return payload


def atomic_json(path: pathlib.Path, payload: Any) -> None:
    """Publish a complete JSON document, never a half-written transaction."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _apply_unit_env(unit: Dict[str, Any]) -> None:
    """The environment the official client reads per ``main()`` call."""
    os.environ["ROBODOJO_RUN_ID"] = unit["run_id"]
    eval_num = unit_eval_num(unit)
    if eval_num > 0:
        os.environ["EVAL_NUM"] = str(eval_num)
    else:
        # A native-count unit must not inherit the previous unit's cap.
        os.environ.pop("EVAL_NUM", None)
    # The official in-process restart counter is per invocation; a leftover value would eat
    # into this unit's restart budget.
    if os.environ.pop("ROBODOJO_FATAL_RESTART_COUNT", None) is not None:
        _log(f"unit {unit['index']}: cleared ROBODOJO_FATAL_RESTART_COUNT from the previous unit")


def _apply_unit_args(module: Any, unit: Dict[str, Any]) -> None:
    """Rewrite the module-level ``args_cli`` fields the official ``main()`` consumes.

    Only these fields change: ``kit_args`` / ``headless`` / ``enable_cameras`` / ``device``
    were consumed by ``AppLauncher`` at import time and must keep their import-time values.
    """
    args_cli = module.args_cli
    for field in UNIT_ARG_FIELDS:
        setattr(args_cli, field, unit[field])


def _configure_monitor(module: Any, task_name: str) -> bool:
    """Recompute ``enable_monitor`` for this unit's task, arming the monitor if needed.

    ``enable_monitor`` is a module global decided at import time from the *first* unit's task
    config; it decides whether ``main()`` catches PhysX failures. A later unit whose task
    needs the monitor would call ``get_monitor()`` on the import-time stub (which returns
    ``None``), so the real monitor is armed here and the module globals are rebound. The fd
    redirection it normally does before ``AppLauncher`` happens late for such a unit; that is
    logged, since it weakens log capture but not detection.
    """
    needed_fn = getattr(module, "_physx_monitor_needed", None)
    needed = bool(needed_fn(task_name)) if callable(needed_fn) else True
    armed = module.get_monitor() is not None
    if needed and not armed:
        from src.eval_client.physx_warning_monitor import (  # noqa: PLC0415 - RoboDojo on sys.path
            PhysXBrokenError,
            PhysXFatalError,
            get_monitor,
        )

        monitor = get_monitor()
        if monitor is None:
            raise RuntimeError("PhysX monitor initialization returned None")
        monitor.start(enabled=True)
        module.get_monitor = get_monitor
        module.PhysXBrokenError = PhysXBrokenError
        module.PhysXFatalError = PhysXFatalError
        _log(
            f"WARNING: armed the PhysX monitor for task {task_name!r} after Kit had started "
            "(the import-time task did not need it); log capture is weaker for this unit"
        )
    module.enable_monitor = needed
    return needed


def _rss_mb() -> Optional[float]:
    """Resident set size of this process, in MiB (Linux ``/proc``; ``None`` elsewhere)."""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except (OSError, ValueError):
        return None
    return None


def _cuda_allocated_mb() -> Optional[float]:
    """``torch.cuda.memory_allocated()`` in MiB, or ``None`` when torch/CUDA is absent."""
    try:
        import torch  # noqa: PLC0415 - only importable inside the sim environment
    except Exception:  # noqa: BLE001 - diagnostics only
        return None
    try:
        if not torch.cuda.is_available():
            return None
        return round(float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0), 1)
    except Exception:  # noqa: BLE001 - diagnostics only
        return None


def _log_memory(unit: Dict[str, Any], collected: int) -> None:
    """Print the per-unit memory line a single-GPU run reads to spot a per-unit leak."""
    rss = _rss_mb()
    cuda = _cuda_allocated_mb()
    _log(
        f"mem unit={unit['index']} rss={'-' if rss is None else f'{rss:.1f}MB'} "
        f"cuda_allocated={'-' if cuda is None else f'{cuda:.1f}MB'} gc_collected={collected}"
    )


class _EnvTracker:
    """Records the ``EvalEnv`` the official ``create_eval_env`` builds for each unit.

    ``main()`` keeps the env in a local, so after it returns the only handle left is ours.
    RoboDojo's ``CameraView`` annotators are detached in ``__del__`` only, and
    ``TiledCaptureManager.destroy()`` does not detach them, so the env must actually be
    collected between units: dropping this reference and calling ``gc.collect()`` is what
    gives ``__del__`` a chance to run before the next unit allocates its own cameras.
    """

    def __init__(self, module: Any) -> None:
        self._original = getattr(module, "create_eval_env", None)
        self.envs: List[Any] = []
        if callable(self._original):
            module.create_eval_env = self._tracking

    def _tracking(self, *args: Any, **kwargs: Any) -> Any:
        env = self._original(*args, **kwargs)
        self.envs.append(env)
        return env

    def release(self, unit: Dict[str, Any]) -> int:
        """Drop every tracked env, collect garbage, log memory; return the collected count."""
        import gc  # noqa: PLC0415 - only needed after a unit

        self.envs.clear()
        collected = gc.collect()
        _log_memory(unit, collected)
        return collected


def run_resident(root: pathlib.Path, ipc: pathlib.Path) -> int:
    """Serve correlated unit transactions, importing Kit once per slot generation.

    Failure leaves the simulation state unknown: publish a failure then exit, never
    use that Kit for another unit. All outputs are relative to the stable unit cwd.
    """
    module = guard = tracker = None
    current = None

    def persist():
        if tracker is not None:
            for env in tracker.envs:
                save = getattr(env, "persist_resume_manifest", None)
                if callable(save):
                    save(restart_count=0)

    def cancel(signum, frame):
        try:
            persist()
        finally:
            raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, cancel)
    main_py = root / "src" / "eval_client" / "main.py"
    try:
        while True:
            request_path = ipc / "request.json"
            if not request_path.exists():
                time.sleep(0.02)
                continue
            request = json.loads(request_path.read_text())
            request_path.unlink()
            request_id = request["request_id"]
            current = normalize_unit(request["unit"], 0)
            os.chdir(current["output_dir"])
            _apply_unit_env(current)
            sys.argv = [str(main_py)] + unit_argv(str(main_py), current)
            rc, error = 0, ""
            try:
                if module is None:
                    # Arm the real fd monitor BEFORE AppLauncher, even if the first
                    # task doesn't use it. Later tasks cannot inherit a None stub.
                    monitor_py = root / "src" / "eval_client" / "physx_warning_monitor.py"
                    if monitor_py.is_file():
                        from src.eval_client import physx_warning_monitor as monitor_module
                        monitor = monitor_module.get_monitor()
                        if monitor is None:
                            raise RuntimeError("PhysX monitor initialization returned None")
                        monitor.start(enabled=True)
                    module = load_official_module(main_py)
                    if monitor_py.is_file():
                        module.get_monitor = monitor_module.get_monitor
                        module.PhysXBrokenError = monitor_module.PhysXBrokenError
                        module.PhysXFatalError = monitor_module.PhysXFatalError
                    guard = SimulationAppGuard(module.simulation_app)
                    module.simulation_app = guard
                    tracker = _EnvTracker(module)
                    # Never execv the official single-unit entry out of this resident.
                    def fatal(env, app, message):
                        env.persist_resume_manifest(restart_count=1)
                        raise SystemExit(99)
                    module._restart_or_exit = fatal
                    def shell_fatal(env, message):
                        fatal(env, guard, message)
                    module._exit_for_shell_restart = shell_fatal
                    original_delete = module._delete_resume_manifest
                    def completed(env):
                        # Keep the authoritative manifest, including details, until
                        # result validation succeeds. Useful even if normal close crashes.
                        env.persist_resume_manifest(restart_count=0)
                        module._kit_completed = True
                    module._delete_resume_manifest = completed
                    module._kit_original_delete = original_delete
                    if hasattr(module, "_eval_batch_from_deploy"):
                        batch = current["policy_name"] == "LoongForgeBatch"
                        module._eval_batch_from_deploy = lambda name: batch
                else:
                    check_homogeneous([module._kit_first_unit, current])
                module._kit_first_unit = current
                module._kit_completed = False
                _apply_unit_args(module, current)
                _configure_monitor(module, current["task_name"])
                module.main()
                if not module._kit_completed:
                    raise RuntimeError("official main returned without completion")
                write_marker(current, {"request_id": request_id})
                tracker.release(current)
            except BaseException as exc:
                rc = int(exc.code or 1) if isinstance(exc, SystemExit) and isinstance(exc.code, int) else 1
                error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
                try:
                    persist()
                except Exception:
                    traceback.print_exc()
            atomic_json(ipc / "reply.json", {"request_id": request_id, "returncode": rc, "error": error})
            if rc:
                return rc
    finally:
        if guard is not None:
            guard.allow_close = True
            guard.close()


def run_queue(
    module: Any,
    units: Sequence[Dict[str, Any]],
    main_py: Optional[pathlib.Path] = None,
) -> int:
    """Run every unit through the imported official module; return a process exit code.

    On an exception it prints the traceback, skips the remaining units (the Kit state is
    unknown after a failure) and returns non-zero; a non-zero ``SystemExit`` (the official
    PhysX-fatal path uses 99) is passed through unchanged so ``eval_policy.sh`` can restart
    the whole group against a fresh Kit.
    """
    argv0 = str(main_py or getattr(module, "__file__", "main.py"))
    app = getattr(module, "simulation_app", None)
    guard = SimulationAppGuard(app) if app is not None else None
    if guard is not None:
        module.simulation_app = guard
    else:  # pragma: no cover - the official client always creates one
        _log("WARNING: the official client exposes no simulation_app; close() cannot be guarded")
    tracker = _EnvTracker(module)

    returncode = 0
    try:
        for position, unit in enumerate(units):
            done = read_marker(unit)
            if done is not None:
                _log(
                    f"unit {unit['index']} already finished in an earlier attempt "
                    f"(run_id={unit['run_id']}); skipping"
                )
                continue
            # Keep ``sys.argv`` aligned with the unit being run: the official PhysX-fatal
            # path re-execs ``sys.executable + sys.argv``, and that must restart *this* unit.
            sys.argv = [argv0] + unit_argv(argv0, unit)
            _apply_unit_env(unit)
            _apply_unit_args(module, unit)
            monitor = _configure_monitor(module, unit["task_name"])
            _log(
                f"unit {unit['index']} ({position + 1}/{len(units)}): task={unit['task_name']} "
                f"layouts={unit['layout_ids']} eval_num={unit_eval_num(unit)} "
                f"run_id={unit['run_id']} env={unit['env_cfg_type']} seed={unit['seed']} "
                f"num_envs={unit['num_envs']} monitor={monitor} pid={os.getpid()}"
            )
            started = time.time()
            try:
                module.main()
            except SystemExit as exc:
                code = 0 if exc.code is None else exc.code
                if code == 0:
                    _log(f"unit {unit['index']}: main() raised SystemExit(0); treating as done")
                else:
                    note = " (PhysX fatal: bash will restart the group)" if code in SHELL_RESTART_CODES else ""
                    _log(f"ERROR: unit {unit['index']} exited with SystemExit({code!r}){note}; stopping the group")
                    returncode = int(code) if isinstance(code, int) else 1
                    break
            except BaseException:  # noqa: BLE001 - never swallow: log, then fail the group
                _log(f"ERROR: unit {unit['index']} raised; traceback follows")
                traceback.print_exc()
                returncode = 1
                break
            wall_sec = time.time() - started
            write_marker(
                unit,
                {
                    "started_at": started,
                    "finished_at": time.time(),
                    "wall_sec": round(wall_sec, 3),
                    "monitor": monitor,
                },
            )
            _log(f"unit {unit['index']} done in {wall_sec:.1f}s (marker {marker_path(unit)})")
            tracker.release(unit)
        return returncode
    finally:
        if guard is not None:
            guard.allow_close = True
            try:
                guard.close()
            except Exception:  # noqa: BLE001 - a failing Kit shutdown must not hide the result
                _log("WARNING: simulation_app.close() raised; traceback follows")
                traceback.print_exc()


def build_argparser() -> argparse.ArgumentParser:
    """Driver options; the unit list itself comes from ``LOONGFORGE_KIT_QUEUE``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--queue", default="", help=f"unit queue JSON (default: ${QUEUE_ENV})")
    parser.add_argument("--robodojo-root", default="", help="RoboDojo checkout (default: $ROBODOJO_ROOT)")
    parser.add_argument("--resident", default="", help="resident IPC directory (no static queue)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point: read the queue, import the official client once, run every unit."""
    args = build_argparser().parse_args(argv)
    queue_path = args.queue or os.environ.get(QUEUE_ENV, "")
    raw_root = args.robodojo_root or os.environ.get("ROBODOJO_ROOT", "")
    if args.resident and raw_root:
        return run_resident(pathlib.Path(raw_root).resolve(), pathlib.Path(args.resident).resolve())
    if not queue_path:
        _log(f"ERROR: no queue given (pass --queue or set {QUEUE_ENV})")
        return 2
    if not raw_root:
        _log("ERROR: no RoboDojo checkout given (pass --robodojo-root or set ROBODOJO_ROOT)")
        return 2
    root = pathlib.Path(raw_root).resolve()
    main_py = root / "src" / "eval_client" / "main.py"
    if not main_py.is_file():
        _log(f"ERROR: official eval client not found: {main_py}")
        return 2
    try:
        units = load_queue(queue_path)
        check_homogeneous(units)
    except (OSError, ValueError) as exc:
        _log(f"ERROR: invalid kit unit queue: {exc}")
        return 2
    _log(
        f"queue={queue_path} units={len(units)} root={root} "
        f"tasks={[unit['task_name'] for unit in units]}"
    )
    # The official client reads ``Assets/...`` and writes ``eval_result/...`` relative to its
    # project root; ``eval_policy.sh`` does the same ``cd`` before starting it.
    os.chdir(root)
    # The official client parses ``sys.argv`` *at import time* (``main.py`` line 64, before
    # ``AppLauncher``), so the first unit's arguments and run id must be in place before the
    # import: the module-level parser rejects a driver-style argv.
    first = units[0]
    sys.argv = [str(main_py)] + unit_argv(str(main_py), first)
    _apply_unit_env(first)
    started = time.time()
    try:
        module = load_official_module(main_py)
    except BaseException:  # noqa: BLE001 - import-time Kit failures must be visible
        _log("ERROR: importing the official eval client failed; traceback follows")
        traceback.print_exc()
        return 1
    returncode = run_queue(module, units, main_py)
    _log(f"finished {len(units)} unit(s) rc={returncode} in {time.time() - started:.1f}s")
    return returncode


if __name__ == "__main__":
    sys.exit(main())
