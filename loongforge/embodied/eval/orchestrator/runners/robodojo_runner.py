# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Launch RoboDojo's official Isaac Sim evaluator against a standalone LoongForge server.

RoboDojo is a "form B" benchmark: the official sim client (``scripts/eval_policy.sh``
-> ``src/eval_client/main.py``) drives every episode and talks to an XPolicyLab policy
server. For one ``(task, layout seed)`` this runner

1. writes the LoongForge XPolicyLab plugin package into
   ``<RoboDojo>/XPolicyLab/policy/LoongForge`` (``ensure_plugin``: the episode loops come from
   ``bridges/robodojo_deploy.py``, the ``Model`` from ``bridges/robodojo_policy.py``);
2. starts the XPolicyLab policy server with a per-run deploy config, which hosts
   :class:`~loongforge.embodied.eval.bridges.robodojo_policy.RoboDojoPolicyModel`
   and forwards each env step to the already running LoongForge server;
3. runs the official sim client unchanged and waits for it;
4. converts the official ``_result.json`` into ``results.jsonl`` / ``summary.csv`` rows
   (one row per episode, carrying RoboDojo's partial-progress ``score``).

``benchmark.eval_batch: true`` switches to RoboDojo's own batched mode: the sim client runs
``benchmark.num_envs`` envs in one Isaac Sim process and calls ``eval_one_episode_batch``. The
plugin is then generated under the name ``LoongForgeBatch`` with ``eval_batch: true`` in its
deploy.yml (RoboDojo reads it from there), and the runner also writes a copy of
``eval_policy.sh`` with the env count, since the official script takes it from the sim config
and drops unknown flags (see ``eval_policy_script``).

``benchmark.kit_group_units > 1`` groups consecutive plan shards so one Isaac Sim process
runs several units back to back (see :mod:`loongforge.embodied.eval.orchestrator.runners.robodojo_kit_driver`),
saving the per-unit Kit start. ``run_evaluation`` then takes the group path, which mirrors the
one-unit path for everything the coordinator observes: every unit keeps its own ``run_id``,
output directory, resume manifest and ``results.jsonl`` rows, and the group's ``results.jsonl``
gets the same rows appended so coverage checks are unchanged.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import pathlib
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import threading
import uuid
from typing import Any, Dict, List, Optional

import yaml

from loongforge.embodied.eval.metrics.results import append_jsonl, write_suite_summary_csv, write_summary_csv
from loongforge.embodied.eval.orchestrator.runners import robodojo_kit_driver

PLUGIN_NAME = "LoongForge"
BATCH_PLUGIN_NAME = "LoongForgeBatch"  # eval_batch: true (several envs per Isaac Sim process)
# Read by the generated plugin's deploy.py in the sim process (benchmark.chunk_start_obs_only):
# it then takes an observation only at chunk start.
CHUNK_START_OBS_ONLY_ENV = "LOONGFORGE_ROBODOJO_CHUNK_START_OBS_ONLY"
CHUNK_OBS_RENDER_STRIDE_ENV = "LOONGFORGE_ROBODOJO_CHUNK_OBS_RENDER_STRIDE"
# benchmark.sim_patches: patches applied inside the sim process (see eval/sim_patches).
# The hardware-independent set is on by default: it changes no call order and no episode
# result, and its fingerprint check refuses to run against an unexpected RoboDojo version.
# ``sim_patches: []`` in the config disables them. The names go in an env var and the
# bootstrap directory on PYTHONPATH, so the RoboDojo checkout and the official command line
# stay untouched.
SIM_PATCHES_ENV = "LOONGFORGE_ROBODOJO_SIM_PATCHES"
DEFAULT_SIM_PATCHES = ("joint_state_nocopy", "usd_ui_listeners_off", "usd_extra_listeners_off")
_SIM_PATCH_BOOTSTRAP = pathlib.Path(__file__).resolve().parents[2] / "sim_patches" / "bootstrap"
BENCHMARK_DIR = "RoboDojo"


def plugin_name(args: argparse.Namespace) -> str:
    """XPolicyLab policy name the sim client runs: the batched plugin when ``eval_batch``."""
    return BATCH_PLUGIN_NAME if getattr(args, "eval_batch", False) else PLUGIN_NAME


def build_argparser() -> argparse.ArgumentParser:
    """Run build_argparser."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--loongforge-root", default=os.environ.get("LOONGFORGE_ROOT", ""))
    parser.add_argument("--robodojo-root", default=os.environ.get("ROBODOJO_ROOT", ""))
    parser.add_argument("--robodojo-python", default=os.environ.get("ROBODOJO_PYTHON", sys.executable))
    # XPolicyLab's policy server needs websockets>=14 (websockets.asyncio), while RoboDojo's
    # Isaac Sim env pins websockets 12, so the bridge runs in a separate "policy env"
    # (by default the LoongForge server's Python).
    parser.add_argument("--policy-python", default="")
    parser.add_argument("--policy-ckpt-path", default="")
    parser.add_argument("--task-name", default="")
    parser.add_argument("--seed", type=int, default=0, help="RoboDojo layout seed (Eval_Layout/<env>/<seed>)")
    parser.add_argument("--env-cfg-type", default="arx_x5")
    parser.add_argument("--eval-num", type=int, default=None, help="cap on episodes; None = native count")
    parser.add_argument("--action-bridge", default="lingbot_va_joint30")
    parser.add_argument("--action-channel-ids", type=json.loads, default=None)
    parser.add_argument("--first-chunk-len", type=int, default=None)
    parser.add_argument("--chunk-len", type=int, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093, help="LoongForge policy server port")
    parser.add_argument("--policy-server-port", type=int, default=0, help="XPolicyLab policy server port")
    parser.add_argument("--device-id", type=int, default=None, help="GPU for the sim client")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--additional-info", default="")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--timeout-sec", type=float, default=0.0)
    parser.add_argument("--policy-server-start-timeout-sec", type=float, default=120.0)
    parser.add_argument("--lf-timeout-sec", type=float, default=600.0)
    parser.add_argument("--sim-env", type=json.loads, default=None, help="extra env vars for the sim client")
    parser.add_argument("--eval-batch", action="store_true",
                        help="several envs per Isaac Sim process (LoongForgeBatch plugin)")
    parser.add_argument("--num-envs", type=int, default=0,
                        help="envs per Isaac Sim process with --eval-batch (0: the sim config's own count)")
    parser.add_argument("--layout-ids", type=json.loads, default=None,
                        help="evaluate only these layout ids (a coordinator unit); with "
                             "--layout-fallback-ids an abandoned or unstable one is refilled")
    parser.add_argument("--layout-fallback-ids", type=json.loads, default=None,
                        help="unused task layouts the official client may refill with "
                             "(benchmark.layout_fallback_ids from the planner)")
    parser.add_argument("--episode-offset", type=int, default=0,
                        help="index of this unit's first episode within the task")
    parser.add_argument("--batch-parallel", action="store_true",
                        help="with --eval-batch: send the envs' chunk requests concurrently")
    parser.add_argument("--chunk-start-obs-only", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="with --eval-batch: observe only at chunk start (default: on with "
                             "--eval-batch; --no-chunk-start-obs-only restores per-step observations)")
    parser.add_argument("--sim-patches", type=json.loads, default=None,
                        help="patch names applied inside the sim process (eval/sim_patches); "
                             f"default: {list(DEFAULT_SIM_PATCHES)}, [] disables")
    parser.add_argument("--accept-physx-abandoned", action="store_true",
                        help="explicitly classify official PhysX-abandoned layouts as physx_abandoned instead of failing coverage")
    parser.add_argument("--kit-units", type=json.loads, default=None,
                        help="units one sim process runs back to back (benchmark.kit_units from the plan); "
                             "None/one entry keeps the one-unit-per-process path")
    return parser


def _apply_config(args: argparse.Namespace, config: Dict[str, Any]) -> argparse.Namespace:
    """Map YAML sections onto runner args."""
    benchmark = config.get("benchmark") or {}
    model = config.get("model") or {}
    server = config.get("server") or {}
    env = config.get("env") or {}
    run = config.get("run") or {}
    timeouts = config.get("timeouts") or {}
    if not isinstance(benchmark, dict) or not isinstance(model, dict) or not isinstance(server, dict):
        raise ValueError("benchmark, model, and server sections must be mappings")

    mapping = [
        (benchmark, "task_name", "task_name"),
        (benchmark, "seed", "seed"),
        (benchmark, "env_cfg_type", "env_cfg_type"),
        (benchmark, "eval_num", "eval_num"),
        (benchmark, "action_bridge", "action_bridge"),
        (benchmark, "action_channel_ids", "action_channel_ids"),
        (benchmark, "first_chunk_len", "first_chunk_len"),
        (benchmark, "chunk_len", "chunk_len"),
        (benchmark, "eval_batch", "eval_batch"),
        (benchmark, "num_envs", "num_envs"),
        (benchmark, "batch_parallel", "batch_parallel"),
        (benchmark, "chunk_start_obs_only", "chunk_start_obs_only"),
        (benchmark, "chunk_obs_render_stride", "chunk_obs_render_stride"),
        (benchmark, "sim_patches", "sim_patches"),
        (benchmark, "layout_ids", "layout_ids"),
        (benchmark, "fallback_layout_ids", "layout_fallback_ids"),
        (benchmark, "episode_offset", "episode_offset"),
        (benchmark, "kit_units", "kit_units"),
        (benchmark, "accept_physx_abandoned", "accept_physx_abandoned"),
        (server, "ckpt_path", "policy_ckpt_path"),
        (server, "host", "host"),
        (server, "port", "port"),
        (env, "loongforge_root", "loongforge_root"),
        (env, "robodojo_root", "robodojo_root"),
        (env, "robodojo_python", "robodojo_python"),
        (env, "policy_python", "policy_python"),
        (server, "python", "server_python"),
        (env, "sim_env", "sim_env"),
        (run, "output_dir", "output_dir"),
        (run, "run_id", "run_id"),
        (run, "kit_unit_run_id", "kit_unit_run_id"),
        (run, "kit_unit_output_dir", "kit_unit_output_dir"),
        (run, "additional_info", "additional_info"),
        (run, "policy_server_port", "policy_server_port"),
        (run, "device_id", "device_id"),
        (run, "trace", "trace"),
        (timeouts, "per_task_sec", "timeout_sec"),
        (timeouts, "policy_call_sec", "lf_timeout_sec"),
        (timeouts, "policy_server_start_sec", "policy_server_start_timeout_sec"),
    ]
    for section, key, attr in mapping:
        value = section.get(key) if isinstance(section, dict) else None
        if value is not None:
            setattr(args, attr, value)

    # LingBot-VA chunk schedule follows from the model section unless given explicitly.
    if args.first_chunk_len is None or args.chunk_len is None:
        if "frame_chunk_size" in model and "action_per_frame" in model:
            from loongforge.embodied.eval.bridges.robodojo_policy import chunk_lengths_from_model

            first, rest = chunk_lengths_from_model(model)
            args.first_chunk_len = args.first_chunk_len or first
            args.chunk_len = args.chunk_len or rest
    if args.device_id is None and run.get("cuda_visible_devices") is not None:
        args.device_id = int(str(run["cuda_visible_devices"]).split(",")[0])
    if not args.policy_python:
        args.policy_python = getattr(args, "server_python", "") or sys.executable
    if getattr(args, "chunk_start_obs_only", None) is None:
        # Only the batched loop has in-chunk observations to drop; follow eval_batch unless
        # the config says otherwise.
        args.chunk_start_obs_only = bool(getattr(args, "eval_batch", False))
    if getattr(args, "chunk_start_obs_only", False) and not getattr(args, "eval_batch", False):
        # Only the batched loop has in-chunk observations to drop.
        raise ValueError("benchmark.chunk_start_obs_only needs benchmark.eval_batch")
    return args


_GENERATED_BY = "generated by loongforge.embodied.eval.orchestrator.runners.robodojo_runner"
# Copied into the generated plugin as ``deploy.py``; it must stay import-free of loongforge
# because it runs inside RoboDojo's Isaac Sim environment.
_DEPLOY_SOURCE = pathlib.Path(__file__).resolve().parents[2] / "bridges" / "robodojo_deploy.py"


def _plugin_files(name: str, batch: bool) -> Dict[str, str]:
    """The four files of the XPolicyLab plugin package RoboDojo imports by name."""
    return {
        "__init__.py": (
            "# Copyright 2026 The LoongForge Authors.\n"
            "# SPDX-License-Identifier: Apache-2.0\n\n"
            f'"""XPolicyLab policy plugin "{name}" -- {_GENERATED_BY}.\n\n'
            "RoboDojo imports ``XPolicyLab.policy.<name>.deploy`` in its Isaac Sim process and\n"
            "``.model`` in the XPolicyLab policy server, and reads ``eval_batch`` from the static\n"
            "deploy.yml next to them, so the plugin has to exist as a package under this name.\n"
            "Do not edit: the runner rewrites these files whenever LoongForge changes.\n"
            '"""\n'
        ),
        "deploy.py": _DEPLOY_SOURCE.read_text(encoding="utf-8"),
        "model.py": (
            "# Copyright 2026 The LoongForge Authors.\n"
            "# SPDX-License-Identifier: Apache-2.0\n\n"
            f'"""XPolicyLab ``Model`` entry for "{name}" -- {_GENERATED_BY}."""\n\n'
            "from loongforge.embodied.eval.bridges.robodojo_policy import RoboDojoPolicyModel as Model\n\n"
            '__all__ = ["Model"]\n'
        ),
        "deploy.yml": (
            f"# Static plugin metadata read by RoboDojo's sim client -- {_GENERATED_BY}.\n"
            "# The policy server gets its per-run deploy config from the runner instead.\n"
            f"policy_name: {name}\n"
            "protocol: ws\n"
            f"eval_batch: {'true' if batch else 'false'}\n"
        ),
    }


def ensure_plugin(robodojo_root: pathlib.Path, batch: bool = False) -> pathlib.Path:
    """Write the LoongForge plugin package into ``XPolicyLab/policy``; never touch a foreign one.

    Generating it (rather than shipping two plugin directories) keeps the repository free of
    packages that only exist to satisfy RoboDojo's name lookup, and lets one bridge serve both
    env counts: the only real difference between them is ``eval_batch`` in deploy.yml, which
    RoboDojo reads from the static file. The content depends on nothing but the mode, so
    concurrent units converge on the same files; an existing package is rewritten only where it
    differs, and one that LoongForge did not generate is left alone.
    """
    name = BATCH_PLUGIN_NAME if batch else PLUGIN_NAME
    package = robodojo_root / "XPolicyLab" / "policy" / name
    files = _plugin_files(name, batch)
    if package.exists() or package.is_symlink():
        marker = package / "__init__.py"
        if package.is_symlink() or not marker.is_file() or _GENERATED_BY not in marker.read_text(encoding="utf-8"):
            raise FileExistsError(
                f"{package} exists and was not generated by LoongForge; refusing to replace it"
            )
    package.mkdir(parents=True, exist_ok=True)
    for filename, content in files.items():
        path = package / filename
        if not path.is_file() or path.read_text(encoding="utf-8") != content:
            path.write_text(content, encoding="utf-8")
    return package


def check_robodojo_root(robodojo_root: pathlib.Path, env_cfg_type: str) -> None:
    """Fail early when the RoboDojo checkout or its assets are incomplete."""
    required = [
        robodojo_root / "src" / "eval_client" / "main.py",
        robodojo_root / "scripts" / "eval_policy.sh",
        robodojo_root / "XPolicyLab" / "setup_policy_server.py",
        robodojo_root / "env_cfg" / f"{env_cfg_type}.yml",
        robodojo_root / "Assets" / "Eval_Layout",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"RoboDojo checkout is incomplete, missing: {missing}")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_port(host: str, port: int, timeout: float, process: subprocess.Popen,
               cancel_event: Optional[threading.Event] = None) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("policy startup cancelled")
        if process.poll() is not None:
            raise RuntimeError(f"XPolicyLab policy server exited early with code {process.returncode}")
        try:
            with socket.create_connection((host, port), timeout=min(
                    1.0, max(0.001, deadline - time.monotonic()))):
                return
        except OSError:
            delay = min(0.5, max(0.0, deadline - time.monotonic()))
            if cancel_event is None:
                time.sleep(delay)
            elif cancel_event.wait(delay):
                raise InterruptedError("policy startup cancelled")
    raise TimeoutError(f"XPolicyLab policy server did not listen on {host}:{port} within {timeout}s")


# Isaac Sim's crash reporter (Carbonite) keeps trying to open a ``zenity`` dialog after a GPU /
# PhysX crash and the client never exits. Once a zenity attempt shows up, the client counts as
# hung if no step progress (``step: `` lines) follows for this long. Progress, not "the last
# lines are all zenity", is the test: the crash reporter interleaves its own lines (minidump
# upload attempts) and the official eval_policy.sh relaunches the client after a crash, both of
# which would reset a "last lines" check forever.
ZENITY_HANG_SEC = 240.0


def _zenity_hung(log_path: pathlib.Path, since: Dict[str, float]) -> bool:
    """True once a zenity crash-dialog attempt has not been followed by step progress for ``ZENITY_HANG_SEC``."""
    try:
        size = log_path.stat().st_size
        with log_path.open("rb") as handle:
            if "t" not in since:
                handle.seek(max(0, size - 4096))
                if b"zenity" not in handle.read():
                    return False
                since["t"], since["pos"] = time.time(), size
                return False
            handle.seek(int(since["pos"]))
            after = handle.read()
    except OSError:
        return False
    if b"step: " in after:
        since.clear()
        return False
    return time.time() - since["t"] >= ZENITY_HANG_SEC


# Under load Isaac Sim sometimes never exits after "Simulation App Shutting Down", with the
# results already written; such a process is stopped after this long.
SHUTDOWN_HANG_SEC = 120.0
STARTUP_HANG_SEC = float(os.environ.get("LOONGFORGE_ROBODOJO_STARTUP_HANG_SEC", "600"))


def _startup_hung(
    log_path: pathlib.Path,
    state: Dict[str, Any],
    threshold_sec: Optional[float] = None,
) -> bool:
    """True once an active unit makes zero step progress for ``STARTUP_HANG_SEC`` since dispatch.

    ``state`` must be initialized at dispatch time with ``{"t0": time.time(), "pos": start_pos,
    "progressed": False}`` where ``start_pos`` is the existing log byte offset so prior units'
    ``step: `` lines in a resident session cannot satisfy progress for the new unit.
    """
    if state.get("progressed"):
        return False
    try:
        size = log_path.stat().st_size
        pos = int(state.get("pos", 0))
        if size > pos:
            with log_path.open("rb") as handle:
                handle.seek(pos)
                chunk = handle.read(size - pos)
            if b"step: " in chunk or b"(eval completed)" in chunk:
                state["progressed"] = True
                return False
            # Keep a small overlap so tokens split across probe boundaries are still matched.
            state["pos"] = max(pos, size - 32)
    except OSError:
        pass
    limit = STARTUP_HANG_SEC if threshold_sec is None else float(threshold_sec)
    if limit <= 0:
        return False
    return time.time() - float(state.get("t0", time.time())) >= limit


def _shutdown_hung(log_path: pathlib.Path, since: Dict[str, float]) -> bool:
    """True once the sim log has ended with the Kit shutdown line for ``SHUTDOWN_HANG_SEC``."""
    try:
        with log_path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - 2048))
            tail = handle.read().decode("utf-8", errors="replace").strip().splitlines()[-3:]
    except OSError:
        return False
    if not any("Simulation App Shutting Down" in line for line in tail):
        since.pop("t", None)
        return False
    first = since.setdefault("t", time.time())
    return time.time() - first >= SHUTDOWN_HANG_SEC


def client_completed(sim_log: pathlib.Path) -> bool:
    """True when the official client logged its normal completion."""
    try:
        return "(eval completed)" in sim_log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def _stop_process_group(process: Optional[subprocess.Popen], grace_sec: float = 10.0) -> None:
    """SIGTERM the process group, then SIGKILL whatever is left in it.

    The group leader is ``bash eval_policy.sh``; it exits on SIGTERM while its Isaac Sim child
    ignores SIGTERM, so stopping at the leader's exit leaves the sim running (seen: sims alive
    an hour after their run finished). The group is always swept, also when the leader has
    already exited.
    """
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=grace_sec)
    except subprocess.TimeoutExpired:
        pass
    deadline = time.time() + grace_sec
    while time.time() < deadline:
        try:
            os.killpg(process.pid, 0)  # anyone left in the group?
        except ProcessLookupError:
            return
        time.sleep(0.5)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def write_policy_deploy_config(args: argparse.Namespace, path: pathlib.Path) -> Dict[str, Any]:
    """Per-run XPolicyLab deploy config consumed by ``RoboDojoPolicyModel``."""
    if args.first_chunk_len is None or args.chunk_len is None:
        raise ValueError("benchmark.first_chunk_len / chunk_len (or model frame_chunk_size / action_per_frame) required")
    cfg = {
        "policy_name": plugin_name(args),
        "protocol": "ws",
        "eval_batch": bool(getattr(args, "eval_batch", False)),
        "host": "127.0.0.1",
        "port": int(args.policy_server_port),
        "task_name": args.task_name,
        "seed": int(args.seed),
        "env_cfg_type": args.env_cfg_type,
        "action_bridge": args.action_bridge,
        "action_channel_ids": args.action_channel_ids,
        "first_chunk_len": int(args.first_chunk_len),
        "chunk_len": int(args.chunk_len),
        "lf_host": args.host,
        "lf_port": int(args.port),
        "lf_timeout_sec": float(args.lf_timeout_sec),
        "trace_dir": str(pathlib.Path(args.output_dir) / "trace") if args.trace else None,
        "batch_parallel": bool(getattr(args, "batch_parallel", False)),
        # Units of one coordinator run share a LoongForge server: keep their episode ids apart.
        "episode_tag": args.run_id,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg


def _base_env(args: argparse.Namespace, python: str) -> Dict[str, str]:
    """Environment for a RoboDojo-side process run by ``python`` (sim venv or policy env)."""
    env = os.environ.copy()
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(key, None)
    robodojo_root = pathlib.Path(args.robodojo_root).resolve()
    loongforge_root = pathlib.Path(args.loongforge_root).resolve()
    py_paths = [str(robodojo_root), str(robodojo_root / "XPolicyLab"), str(loongforge_root)]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(py_paths)
    python_bin = pathlib.Path(python).parent
    env["PATH"] = f"{python_bin}:{env.get('PATH', '')}"
    if (python_bin.parent / "pyvenv.cfg").is_file():
        env["VIRTUAL_ENV"] = str(python_bin.parent)
    else:
        env.pop("VIRTUAL_ENV", None)
    env["PYTHONNOUSERSITE"] = "1"
    return env


def sim_client_env(args: argparse.Namespace) -> Dict[str, str]:
    """Environment of the official sim client (``eval_policy.sh``) for this run."""
    env = _base_env(args, args.robodojo_python)
    env["ROBODOJO_RUN_ID"] = args.run_id
    if args.eval_num:
        env["EVAL_NUM"] = str(int(args.eval_num))
    if getattr(args, "chunk_start_obs_only", False):
        # The generated deploy.py reads it from the environment: the plugin is stdlib-only and
        # has no access to the deploy config.
        env[CHUNK_START_OBS_ONLY_ENV] = "1"
        stride = getattr(args, "chunk_obs_render_stride", None)
        if stride is not None:
            env[CHUNK_OBS_RENDER_STRIDE_ENV] = str(int(stride))
    patches = (list(DEFAULT_SIM_PATCHES) if getattr(args, "sim_patches", None) is None
               else [str(name) for name in args.sim_patches])
    if patches:
        # sitecustomize in the bootstrap dir arms them at interpreter start, before main.py.
        env[SIM_PATCHES_ENV] = ",".join(patches)
        env["PYTHONPATH"] = f"{_SIM_PATCH_BOOTSTRAP}:{env['PYTHONPATH']}"
    for key, value in (args.sim_env or {}).items():
        env[str(key)] = str(value)
    return env


def start_policy_server(args: argparse.Namespace, deploy_cfg_path: pathlib.Path, log_path: pathlib.Path) -> subprocess.Popen:
    """Start the XPolicyLab policy server hosting the LoongForge bridge (CPU only)."""
    robodojo_root = pathlib.Path(args.robodojo_root).resolve()
    env = _base_env(args, args.policy_python)
    if getattr(args, "kit_unit_output_dir", ""):
        env["PYTHONPATH"] = f"{args.kit_unit_output_dir}:{env['PYTHONPATH']}"
    env["CUDA_VISIBLE_DEVICES"] = ""
    command = [
        args.policy_python,
        str(robodojo_root / "XPolicyLab" / "setup_policy_server.py"),
        "--config_path",
        str(deploy_cfg_path),
    ]
    log = log_path.open("a", buffering=1)
    log.write("COMMAND: " + " ".join(command) + "\n")
    return subprocess.Popen(
        command,
        cwd=str(robodojo_root),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


_EVAL_POLICY_ROOT_LINE = 'PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"'
_EVAL_POLICY_NUM_ENVS_PREFIX = 'num_envs="$(python3 -c "import sys,yaml;print(yaml.safe_load(open(sys.argv[1])).get(\'scene\',{}).get(\'num_envs\',1))" "$sim_cfg_file")"'


def eval_policy_script(args: argparse.Namespace) -> pathlib.Path:
    """The official ``scripts/eval_policy.sh``, or a per-run copy that sets the env count.

    The official script takes ``num_envs`` from the sim config (10 for arx_x5) and drops extra
    flags before calling the client, so ``--num_envs`` cannot be passed through. With
    ``eval_batch`` and an explicit ``num_envs`` the runner writes a copy into the run's output
    dir with exactly two lines changed: the project root points at the checkout (the copy lives
    elsewhere) and ``num_envs`` is the requested value. Both lines are matched verbatim; if the
    official script changes, this fails instead of silently running something else.
    """
    official = pathlib.Path(args.robodojo_root).resolve() / "scripts" / "eval_policy.sh"
    if not (getattr(args, "eval_batch", False) and getattr(args, "num_envs", 0)):
        return official
    num_envs = int(args.num_envs)
    if args.eval_num:
        # An env without an episode still simulates and renders (its seed is None, it is only
        # marked done): never create more envs than the run has episodes.
        num_envs = max(1, min(num_envs, int(args.eval_num)))
    text = official.read_text(encoding="utf-8")
    if _EVAL_POLICY_ROOT_LINE not in text or _EVAL_POLICY_NUM_ENVS_PREFIX not in text:
        raise RuntimeError(f"{official} changed; cannot set num_envs (expected lines not found)")
    text = text.replace(_EVAL_POLICY_ROOT_LINE, f'PROJECT_ROOT="{official.parent.parent}"', 1)
    text = text.replace(_EVAL_POLICY_NUM_ENVS_PREFIX, f'num_envs="{num_envs}"', 1)
    copy = pathlib.Path(args.output_dir) / "eval_policy_num_envs.sh"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(text, encoding="utf-8")
    return copy


def build_sim_command(args: argparse.Namespace, script: Optional[pathlib.Path] = None) -> List[str]:
    """Official sim client entry (the RoboDojo script; see ``eval_policy_script``)."""
    robodojo_root = pathlib.Path(args.robodojo_root).resolve()
    return [
        "bash",
        str(script or eval_policy_script(args)),
        "--root_dir", str(robodojo_root),
        "--task_name", args.task_name,
        "--env_cfg_type", args.env_cfg_type,
        "--device_id", str(args.device_id),
        "--policy_name", plugin_name(args),
        "--port", str(args.policy_server_port),
        "--host", "127.0.0.1",
        "--protocol", "ws",
        "--seed", str(args.seed),
        "--additional_info", args.additional_info,
    ]


def result_dir(args: argparse.Namespace) -> pathlib.Path:
    """``eval_result/RoboDojo/<task>/<plugin>/<env>/<seed>_<info>/<run_id>`` under the RoboDojo root."""
    return (
        pathlib.Path(getattr(args, "kit_unit_output_dir", "") or args.robodojo_root).resolve()
        / "eval_result"
        / BENCHMARK_DIR
        / args.task_name
        / plugin_name(args)
        / args.env_cfg_type
        / f"{args.seed}_{args.additional_info}"
        / args.run_id
    )


def layout_dir(args: argparse.Namespace) -> pathlib.Path:
    """``Assets/Eval_Layout/RoboDojo/<env>/<seed>`` (one ``<task>_<i>.json`` per layout)."""
    return (
        pathlib.Path(args.robodojo_root).resolve()
        / "Assets" / "Eval_Layout" / BENCHMARK_DIR / args.env_cfg_type / str(args.seed)
    )


def write_layout_restriction(args: argparse.Namespace) -> Optional[pathlib.Path]:
    """Restrict the official client to this unit's layouts without changing it.

    The client resumes from ``_resume_<run_id>.json`` next to its result dir and leaves out
    the layout ids listed there as completed or abandoned. A fresh manifest that abandons
    every other layout of the task makes it evaluate exactly this unit's layouts (in id
    order); ``EVAL_NUM`` is set to their count. The unit's main ids come first, followed by
    the unused task layouts (``layout_fallback_ids``): the official client then refills an
    abandoned or unstable seed from the next layout, as the unsharded client does.
    """
    if not getattr(args, "layout_ids", None):
        return None
    wanted = sorted({int(i) for i in args.layout_ids})
    fallback = [
        i for i in sorted({int(i) for i in (getattr(args, "layout_fallback_ids", None) or [])})
        if i not in set(wanted)
    ]
    candidate = wanted + fallback
    pattern = re.compile(rf"{re.escape(args.task_name)}_(\d+)\.json")
    available = sorted(
        int(match.group(1))
        for match in (pattern.fullmatch(path.name) for path in layout_dir(args).iterdir())
        if match
    )
    missing = sorted(set(candidate) - set(available))
    if missing:
        raise ValueError(f"layout ids {missing} not in {layout_dir(args)}")
    manifest = result_dir(args).parent / f"_resume_{args.run_id}.json"
    args.eval_num = len(wanted)
    if manifest.exists():
        if not getattr(args, "kit_unit_output_dir", ""):
            state = _normal_artifact(args, manifest, manifest.read_text())
            if "layout_ids" not in state:
                raise ValueError("planned layouts unknown for existing run_id; use a fresh run_id")
            completed = {int(d["layout_id"]) for d in state.get("details", {}).values()}
            pending = set(candidate) - completed
            # PhysX abandonment is attempt-local, not evidence of unstable scenes.
            # Never replay completed layouts or release restrictions outside this unit.
            state["abandoned_layout_ids"] = [
                i for i in state.get("abandoned_layout_ids", []) if i not in pending]
            state["layout_ids"] = candidate
            state["fallback_layout_ids"] = fallback
            robodojo_kit_driver.atomic_json(manifest, state)
        return manifest
    progress = {}
    if not getattr(args, "kit_unit_output_dir", ""):
        result_path = result_dir(args) / "_result.json"
        if result_path.exists():
            progress = _normal_artifact(args, result_path, result_path.read_text())
            if "layout_ids" not in progress:
                raise ValueError("planned layouts unknown for result-only run_id; use a fresh run_id")
    details = progress.get("details", {})
    successes = sum(bool(d["success"]) for d in details.values())
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                "run_id": args.run_id,
                "layout_ids": candidate,
                "fallback_layout_ids": fallback,
                "success_nums": successes,
                "fail_nums": len(details) - successes,
                "unstable_nums": 0,
                "total_score": sum(d["score"] for d in details.values()),
                "completed_layout_ids": sorted(d["layout_id"] for d in details.values()),
                "abandoned_layout_ids": [i for i in available if i not in set(candidate)],
                "details": details,
                "restart_count": 0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest


def _authoritative_physx_abandoned(args: argparse.Namespace, result: Dict[str, Any]) -> List[int]:
    """Planned layouts explicitly abandoned by official PhysX on a completed unit."""
    if not bool(getattr(args, "accept_physx_abandoned", False)):
        return []
    if result.get("_official_completed") is not True:
        return []
    wanted = set(int(i) for i in (getattr(args, "layout_ids", None) or []))
    allowed = wanted | set(int(i) for i in (getattr(args, "layout_fallback_ids", None) or []))
    if not allowed:
        return []
    done = {int(item["layout_id"]) for item in (result.get("details") or {}).values()}
    missing = allowed - done
    if not missing:
        return []
    abandoned = {int(i) for i in (result.get("abandoned_layout_ids") or [])}
    return sorted(missing & abandoned)


def result_complete(args: argparse.Namespace, result: Dict[str, Any]) -> bool:
    """Coverage requires distinct results or authoritative official unstable counts.

    The official evaluator excludes unstable layouts from ``details``. A normal
    completion hook plus a persisted matching unstable count is required: an arbitrary
    short result file alone never turns its missing layouts into skipped episodes.
    """
    try:
        details = result.get("details") or {}
        layouts = [int(item["layout_id"]) for item in details.values()]
        wanted = set(int(i) for i in (args.layout_ids or []))
        allowed = wanted | set(int(i) for i in (getattr(args, "layout_fallback_ids", None) or []))
        count = int(args.eval_num or 0)
        if len(layouts) != len(set(layouts)):
            return False
        if wanted:
            if not set(layouts) <= allowed:
                return False
            if count and len(layouts) == count:
                # The official client refilled abandoned seeds to the target count.
                return True
            missing = allowed - set(layouts)
            if not missing:
                # The fallback pool was exhausted; the official run would stop here too.
                return result.get("_official_completed") is True
            abandoned = set(_authoritative_physx_abandoned(args, result))
            remaining_for_unstable = missing - abandoned
            return result.get("_official_completed") is True and (
                int(result.get("unstable_nums") or 0) == len(remaining_for_unstable))
        return bool(details) and len(layouts) >= max(1, count)
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def build_records(args: argparse.Namespace, result: Dict[str, Any], returncode: int, wall_sec: float,
                  *, approved_skipped_layout_ids: Optional[List[int]] = None,
                  approved_physx_abandoned_layout_ids: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """One record per evaluated episode from the official ``_result.json``.

    ``score`` is RoboDojo's per-episode progress in [0, 1] (1.0 on success); the
    official task score is its mean × 100. Unstable layouts are skipped by the
    official client and never appear in ``details``.
    """
    details = result.get("details") or {}
    items = sorted(details.items(), key=lambda kv: int(kv[0]))
    n_eps = len(items)
    common = {
        "benchmark": "robodojo",
        "task_suite": args.task_name,
        "task_id": 0,
        "task_description": args.task_name.replace("_", " "),
        "env_cfg_type": args.env_cfg_type,
        "seed": int(args.seed),
        "run_id": args.run_id,
        "returncode": int(returncode),
        "official_success_rate": result.get("success_rate"),
        "official_score": result.get("score"),
        "n_episodes": n_eps,
        "episode_time_sec": float(wall_sec) / n_eps if n_eps else float(wall_sec),
    }
    records = []
    offset = int(getattr(args, "episode_offset", 0) or 0)
    wanted = [int(i) for i in (getattr(args, "layout_ids", None) or [])]
    fallback = [int(i) for i in (getattr(args, "layout_fallback_ids", None) or [])]
    allowed = wanted + [i for i in fallback if i not in set(wanted)]
    if allowed and int(returncode) == 0:
        # Authorization is supplied by the normal evidence seam or validated resident
        # transaction, never by arbitrary fields in an input result JSON.
        approved = set(approved_skipped_layout_ids or [])
        approved_abandoned = set(approved_physx_abandoned_layout_ids or [])
        done = {int(detail.get("layout_id")) for _, detail in items}
        # The official client walks the main ids first and refills an abandoned seed from
        # the fallback pool. Pair the i-th missing main id with the i-th used fallback id,
        # so a refill occupies the slot its predecessor would have had; a later missing id
        # with no refill left is the only one recorded as skipped.
        main_missing = [layout for layout in wanted if layout not in done]
        used_fallback = [layout for layout in allowed if layout not in set(wanted) and layout in done]
        for position, layout in enumerate(main_missing):
            if position < len(used_fallback):
                continue
            if layout in approved_abandoned or layout in approved:
                reason = "physx_abandoned" if layout in approved_abandoned else "unstable_layout"
                records.append({
                    **common,
                    "episode_idx": offset + wanted.index(layout),
                    "episode_id": f"robodojo/{args.task_name}/seed{args.seed}/layout{layout:04d}",
                    "layout_id": layout,
                    "success": 0,
                    "score": None,
                    "skipped": True,
                    "skip_category": reason,
                    "failure_reason": reason,
                })
        replacement_slot = {
            used: wanted.index(missing)
            for missing, used in zip(main_missing, used_fallback)
        }
    else:
        replacement_slot = {}
    for index, detail in items:
        success = int(bool(detail.get("success")))
        layout = int(detail["layout_id"]) if allowed else detail.get("layout_id")
        if allowed:
            slot = wanted.index(layout) if layout in set(wanted) else replacement_slot.get(layout, len(wanted))
            episode_idx = offset + slot
        else:
            episode_idx = offset + int(index)
        episode_id = (
            f"robodojo/{args.task_name}/seed{args.seed}/layout{layout:04d}" if allowed
            else f"robodojo/{args.task_name}/seed{args.seed}/ep{episode_idx:04d}")
        records.append(
            {
                **common,
                "episode_idx": episode_idx,
                "episode_id": episode_id,
                "layout_id": detail.get("layout_id"),
                "success": success,
                "score": float(detail.get("score", float(success))),
                "failure_reason": None if success else "not_successful",
            }
        )
    return records


def _normal_integer(value: Any) -> int:
    """Official JSON ids/counts are nonnegative integers, not bools or floats."""
    if type(value) is not int or value < 0:
        raise ValueError(f"expected nonnegative integer, got {value!r}")
    return value


def _normal_json_object(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate JSON key {key!r}")
        data[key] = value
    return data


def _normal_artifact(args: argparse.Namespace, path: pathlib.Path, text: str) -> Dict[str, Any]:
    """Validate original identity and structure before recovery can hide corruption."""
    data = json.loads(text, object_pairs_hook=_normal_json_object)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: artifact must be a mapping")
    root = pathlib.Path(args.robodojo_root).resolve()
    identity = {
        "run_id": args.run_id, "task_name": args.task_name,
        "policy_name": plugin_name(args), "config_name": args.env_cfg_type,
        "env_cfg_type": args.env_cfg_type, "eval_seed": args.seed,
        "seed": args.seed, "additional_info": args.additional_info,
    }
    for key, expected in identity.items():
        if key in data and (type(data[key]) is not type(expected) or data[key] != expected):
            raise ValueError(f"{path}: mismatched {key}")
    if "save_dir" in data:
        saved = pathlib.Path(data["save_dir"])
        if (root / saved).resolve() != result_dir(args).resolve():
            raise ValueError(f"{path}: mismatched save_dir")
    wanted = set(int(i) for i in (args.layout_ids or []))
    allowed = wanted | set(int(i) for i in (getattr(args, "layout_fallback_ids", None) or []))
    if "layout_ids" in data:
        ids = [_normal_integer(i) for i in data["layout_ids"]]
        if len(ids) != len(set(ids)) or set(ids) != allowed:
            raise ValueError(f"{path}: mismatched planned layouts")
    for key in ("success_nums", "fail_nums", "unstable_nums", "restart_count"):
        if key in data:
            _normal_integer(data[key])  # Well-formed metadata is still not completion proof.
    for key, limit in (("success_rate", 1.0), ("score", 100.0), ("total_score", float("inf"))):
        if key in data:
            value = data[key]
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or not 0 <= value <= limit):
                raise ValueError(f"{path}: invalid {key}")
    details = data.get("details", {})
    if not isinstance(details, dict):
        raise ValueError(f"{path}: details must be a mapping")
    layouts = []
    for index, detail in details.items():
        if not isinstance(index, str) or not index.isdecimal():
            raise ValueError(f"{path}: invalid detail index")
        if not isinstance(detail, dict):
            raise ValueError(f"{path}: detail must be a mapping")
        layout = _normal_integer(detail["layout_id"])
        if layout in layouts or (allowed and layout not in allowed):
            raise ValueError(f"{path}: duplicate or unplanned layout {layout}")
        layouts.append(layout)
        if type(detail.get("success")) not in (bool, int) or detail["success"] not in (0, 1):
            raise ValueError(f"{path}: invalid success")
        score = detail["score"]
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"{path}: invalid detail score")
    for key in ("completed_layout_ids", "abandoned_layout_ids"):
        if key in data:
            if not isinstance(data[key], list):
                raise ValueError(f"{path}: {key} must be a list")
            ids = [_normal_integer(i) for i in data[key]]
            if len(ids) != len(set(ids)):
                raise ValueError(f"{path}: duplicate {key}")
            if key == "completed_layout_ids" and set(ids) != set(layouts):
                raise ValueError(f"{path}: completed ids disagree with details")
    return data


def _normal_evidence(args: argparse.Namespace, log_text: str,
                     artifacts: Dict[pathlib.Path, str]) -> Dict[str, Any]:
    """Pure CPU evidence seam: exact official completion path and last invocation S/F/U.

    Raw JSON metadata never authorizes skips. Invocation boundaries are the official
    resume, bash restart and self-exec messages; counts before them cannot leak forward.
    Full real detail coverage may complete with unknown counts, but missing work cannot.
    """
    source = result_dir(args)
    manifest = (source.parent / f"_resume_{args.run_id}.json").resolve()
    root = pathlib.Path(args.robodojo_root).resolve()
    errors = []
    payload, details, indices = {}, {}, {}
    for path, text in artifacts.items():
        try:
            if path.resolve() not in (manifest, (source / "_result.json").resolve()):
                raise ValueError(f"{path}: unexpected artifact path")
            data = _normal_artifact(args, path, text)
            for detail in data.get("details", {}).values():
                layout = detail["layout_id"]
                if layout in details and details[layout] != detail:
                    raise ValueError(f"{path}: conflicting detail for layout {layout}")
            details.update({d["layout_id"]: d for d in data.get("details", {}).values()})
            indices.update({d["layout_id"]: index for index, d in data.get("details", {}).items()})
            # Do not propagate internal flags or JSON counts into completion decisions.
            payload.update({k: data[k] for k in ("success_rate", "score", "eval_time") if k in data})
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            errors.append(f"{path}: {exc}")
    payload["details"] = {
        str(i) if args.layout_ids else indices[layout]: d
        for i, (layout, d) in enumerate(sorted(details.items()))}
    counts = final_counts = None
    completed_line = count_line = final_count_line = None
    invocation_matches = True
    malformed_counts = final_malformed_counts = False
    count_pattern = re.compile(r"Success nums: (\d+), Fail nums: (\d+), Unstable nums: (\d+)")
    completion_prefix = "[main] removed resume manifest "
    completion_suffix = " (eval completed)"
    for number, line in enumerate(log_text.splitlines(), 1):
        if (line.startswith("[main] resuming from manifest ")
                or line.startswith("[eval_policy] ROBODOJO_RUN_ID=")
                or line.startswith("[eval_policy] python exited rc=")
                or line.startswith("[FATAL] os.execv self-restart with run_id=")
                or line.startswith("[FATAL] PhysX requested shell-level restart:")
                or line.startswith("[FATAL] in-process restart cap reached")):
            counts = final_counts = None
            completed_line = count_line = final_count_line = None
            malformed_counts = final_malformed_counts = False
            invocation_matches = True
            if line.startswith("[main] resuming from manifest "):
                path_text = line[len("[main] resuming from manifest "):].partition(" (success=")[0]
                invocation_matches = (root / path_text).resolve() == manifest
        match = count_pattern.fullmatch(line)
        if match:
            counts = dict(zip(("success_nums", "fail_nums", "unstable_nums"),
                              (int(value) for value in match.groups())))
            count_line = number
            malformed_counts = False
        elif line.startswith("Success nums: "):
            counts = None
            count_line = number
            malformed_counts = True
        if line.startswith(completion_prefix) and line.endswith(completion_suffix):
            logged = pathlib.Path(line[len(completion_prefix):-len(completion_suffix)])
            completed_line = number if invocation_matches and (root / logged).resolve() == manifest else None
            final_counts = counts if completed_line else None
            final_count_line = count_line if completed_line else None
            final_malformed_counts = malformed_counts if completed_line else False
            counts = count_line = None
    wanted = set(int(i) for i in (args.layout_ids or []))
    missing = wanted - set(details)
    if completed_line is None:
        errors.append(f"matching official completion missing: {manifest}")
    if final_malformed_counts:
        errors.append("malformed official final counts")
    if final_counts is not None:
        successes = sum(bool(d["success"]) for d in details.values())
        if (final_counts["success_nums"] != successes
                or final_counts["fail_nums"] != len(details) - successes
                or (wanted and final_counts["unstable_nums"] != len(missing))):
            errors.append("official final S/F/U disagree with real details/planned coverage")
    elif missing:
        errors.append(f"official final counts unknown; missing layouts {sorted(missing)}")
    if not wanted and not result_complete(args, payload):
        errors.append("official real detail coverage incomplete")
    completed = not errors
    return {
        "result": payload, "official_final_counts": final_counts,
        "approved_skipped_layout_ids": sorted(missing) if completed else [],
        "completed": completed, "error": "; ".join(errors),
        "manifest_path": str(manifest), "completion_line": completed_line,
        "count_line": final_count_line,
    }


def _normal_result(args: argparse.Namespace, sim_log: pathlib.Path) -> Dict[str, Any]:
    """Read only the original current-run artifacts; preserve validated partial details."""
    source = result_dir(args)
    artifacts, errors = {}, []
    for path in (source.parent / f"_resume_{args.run_id}.json", source / "_result.json"):
        if path.exists():
            try:
                artifacts[path] = path.read_text(encoding="utf-8")
            except OSError as exc:
                errors.append(f"{path}: {exc}")
    try:
        text = sim_log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    evidence = _normal_evidence(args, text, artifacts)
    if errors:
        evidence.update(completed=False, approved_skipped_layout_ids=[],
                        error="; ".join(errors + [evidence["error"]]))
    return evidence


def _collect_artifacts(args: argparse.Namespace, source: pathlib.Path) -> Dict[str, Any]:
    target = pathlib.Path(args.output_dir) / "artifacts" / "robodojo" / args.task_name / f"seed{args.seed}"
    target.mkdir(parents=True, exist_ok=True)
    artifacts: Dict[str, Any] = {"official_result_dir": str(source)}
    result_json = source / "_result.json"
    if result_json.is_file():
        shutil.copy2(result_json, target / "_result.json")
        artifacts["result_json"] = str(target / "_result.json")
    # Videos stay where the official client wrote them; only their paths are recorded.
    artifacts["videos"] = sorted(str(p) for p in source.glob("*.mp4"))
    return artifacts


# Official ``eval_policy.sh`` client invocation; replaced verbatim by the driver call in the
# per-group copy (see ``kit_eval_policy_script``). Matched exactly so a change to the official
# script fails loudly instead of silently running something else.
EVAL_POLICY_CLIENT_BLOCK = """  python -u src/eval_client/main.py \\
    --task_name "$task_name" \\
    --env_cfg_type "$env_cfg_type" \\
    --num_envs "$num_envs" \\
    --enable_cameras \\
    --kit_args "$KIT_ARGS" \\
    --device_id "$device_id" \\
    --policy_name "$policy_name" \\
    --port "$port" \\
    --protocol "$protocol" \\
    --policy_server_url "$policy_server_url" \\
    --additional_info "$additional_info" \\
    --seed "$seed" \\
    --host "$host" \\
    --headless \\
    "${extra_args[@]}" \\
    "$@"
"""


def _sim_config_num_envs(args: argparse.Namespace) -> int:
    """``scene.num_envs`` of this env config's sim yaml -- what ``eval_policy.sh`` reads."""
    root = pathlib.Path(args.robodojo_root).resolve()
    env_cfg_path = root / "env_cfg" / f"{args.env_cfg_type}.yml"
    env_cfg = yaml.safe_load(env_cfg_path.read_text(encoding="utf-8")) or {}
    sim_name = (env_cfg.get("config") or {}).get("sim")
    if not sim_name:
        return 1
    sim_path = root / "env_cfg" / "sim" / f"{sim_name}.yml"
    sim = yaml.safe_load(sim_path.read_text(encoding="utf-8")) or {}
    return max(1, int((sim.get("scene") or {}).get("num_envs", 1)))


def kit_num_envs(args: argparse.Namespace) -> int:
    """Envs one unit may run in the shared Kit process.

    ``benchmark.num_envs`` (0 = the sim config's own count, which is what the official script
    passes) capped by the unit's episode count, exactly like ``eval_policy_script``; the
    official ``main()`` then forces 1 when the plugin is not ``eval_batch``.
    """
    num_envs = int(getattr(args, "num_envs", 0) or 0)
    if num_envs <= 0:
        num_envs = _sim_config_num_envs(args)
    eval_num = int(getattr(args, "eval_num", 0) or 0)
    if eval_num:
        num_envs = min(num_envs, eval_num)
    return max(1, num_envs)


def kit_eval_policy_script(args: argparse.Namespace, queue_path: pathlib.Path) -> pathlib.Path:
    """A per-group copy of ``eval_policy.sh`` whose client invocation is the Kit driver.

    Reusing the official script (rather than building the sim command ourselves) keeps the
    pieces that matter for a group: ``CUDA_VISIBLE_DEVICES`` from ``device_id``, the
    ``root_dir``/config sanity checks, and above all the bash retry loop, which restarts the
    client on rc 99/134/139 -- the driver exits with the same code after a PhysX fatal so
    that loop restarts the *whole group* against a fresh Kit (finished units are skipped by
    their markers, unfinished ones resume from their own manifest).

    Two verbatim lines change, like ``eval_policy_script``: the project root (the copy lives
    outside the checkout) and the client invocation. Both are matched exactly; if the official
    script changes this fails instead of silently running something else.
    """
    official = pathlib.Path(args.robodojo_root).resolve() / "scripts" / "eval_policy.sh"
    text = official.read_text(encoding="utf-8")
    if _EVAL_POLICY_ROOT_LINE not in text:
        raise RuntimeError(f"{official} changed; cannot point it at the checkout (expected project-root line)")
    if text.count(EVAL_POLICY_CLIENT_BLOCK) != 1:
        raise RuntimeError(f"{official} changed; cannot swap in the Kit driver (client invocation not found once)")
    driver = pathlib.Path(robodojo_kit_driver.__file__).resolve()
    replacement = (
        f'  python -u "{driver}" \\\n'
        f'    --queue "{queue_path}" \\\n'
        f'    --robodojo-root "{pathlib.Path(args.robodojo_root).resolve()}"\n'
    )
    text = text.replace(_EVAL_POLICY_ROOT_LINE, f'PROJECT_ROOT="{official.parent.parent}"', 1)
    text = text.replace(EVAL_POLICY_CLIENT_BLOCK, replacement, 1)
    copy = pathlib.Path(args.output_dir) / "eval_policy_kit.sh"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(text, encoding="utf-8")
    return copy


def _kit_unit_args(
    args: argparse.Namespace,
    spec: Dict[str, Any],
    index: int,
    output_dir: pathlib.Path,
) -> argparse.Namespace:
    """One unit's view of the group config: own task/layouts, run id, output dir and port."""
    unit_args = copy.deepcopy(args)
    unit_args.task_name = str(spec.get("task_name") or "")
    if not unit_args.task_name:
        raise ValueError(f"kit unit {index}: task_name is required")
    layout_ids = [int(i) for i in (spec.get("layout_ids") or [])]
    unit_args.layout_ids = layout_ids or None
    unit_args.episode_offset = int(spec.get("episode_offset") or 0)
    unit_args.eval_num = int(spec.get("eval_num") or 0) or None
    # One unit per official run: its result dir, resume manifest and dedupe key.
    unit_args.run_id = f"{args.run_id}_u{index}"
    unit_args.output_dir = str(output_dir / "units" / f"u{index}")
    unit_args.kit_units = None
    unit_args.policy_server_port = _free_port()
    pathlib.Path(unit_args.output_dir).mkdir(parents=True, exist_ok=True)
    return unit_args


def _kit_queue_entry(unit_args: argparse.Namespace, index: int) -> Dict[str, Any]:
    """The queue record the driver reads for one unit (validated by ``normalize_unit``)."""
    port = int(unit_args.policy_server_port)
    return robodojo_kit_driver.normalize_unit(
        {
            "task_name": unit_args.task_name,
            "layout_ids": list(unit_args.layout_ids or []),
            "eval_num": int(unit_args.eval_num or 0),
            "run_id": unit_args.run_id,
            "seed": int(unit_args.seed),
            "additional_info": unit_args.additional_info,
            "device_id": int(unit_args.device_id),
            "port": port,
            "host": "127.0.0.1",
            "protocol": "ws",
            "policy_server_url": f"ws://127.0.0.1:{port}",
            "env_cfg_type": unit_args.env_cfg_type,
            "num_envs": kit_num_envs(unit_args),
            "policy_name": plugin_name(unit_args),
            "output_dir": unit_args.output_dir,
        },
        index,
    )


def _wait_kit_sim(sim_proc: subprocess.Popen, sim_log: pathlib.Path, deadline: Optional[float]) -> int:
    """Wait for the group's sim process, applying the runner's timeout/hang rules.

    Same policy as the one-unit path: a wall-clock budget, a zenity crash dialog that stops
    making progress, and Kit that never finishes shutting down all end the process. A group
    runs several units in that one process, so a hang costs the whole group -- its markers
    say which units finished.
    """
    hang: Dict[str, float] = {}
    shutdown: Dict[str, float] = {}
    startup: Dict[str, Any] = {"t0": time.time(), "pos": 0, "progressed": False}
    while True:
        try:
            return int(sim_proc.wait(timeout=15))
        except subprocess.TimeoutExpired:
            pass
        if deadline is not None and time.time() > deadline:
            print("[loongforge runner] TIMEOUT: stopping the kit group", file=sys.stderr, flush=True)
            _stop_process_group(sim_proc)
            return 124
        if _startup_hung(sim_log, startup):
            print(
                f"[loongforge runner] HUNG: no step progress for {STARTUP_HANG_SEC:.0f} s since dispatch; stopping the kit group",
                file=sys.stderr,
                flush=True,
            )
            _stop_process_group(sim_proc)
            return 137
        if _zenity_hung(sim_log, hang):
            print("[loongforge runner] HUNG: no step progress after a zenity crash dialog", file=sys.stderr, flush=True)
            _stop_process_group(sim_proc)
            return 137
        if _shutdown_hung(sim_log, shutdown):
            print("[loongforge runner] SHUTDOWN HANG: stopping the kit group", file=sys.stderr, flush=True)
            _stop_process_group(sim_proc)
            return 137


def run_kit_group(args: argparse.Namespace, unit_specs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run several units in ONE Isaac Sim process (``benchmark.kit_group_units > 1``).

    Mirrors ``run_evaluation`` for everything the coordinator sees: each unit keeps its own
    ``run_id`` (official result dir, resume manifest), output directory and ``results.jsonl``,
    and the same rows are also appended to the group's ``results.jsonl`` so coverage and
    aggregation are unchanged. Each unit gets its own XPolicyLab policy server because the
    deploy config carries that unit's task/seed/layouts.
    """
    robodojo_root = pathlib.Path(args.robodojo_root).resolve()
    check_robodojo_root(robodojo_root, args.env_cfg_type)
    # A group has no single task: each unit carries its own (``benchmark.kit_units``), so the
    # group only needs a label for its own run id and summary.
    group_task = args.task_name or "+".join(sorted({str(spec.get("task_name") or "") for spec in unit_specs}))
    if not group_task:
        raise ValueError("a kit group needs at least one task name")
    # The official ``eval_policy.sh`` validates ``--task_name`` before it runs anything; the
    # group passes this label through (the driver overrides it per unit from the queue).
    args.task_name = group_task
    if args.device_id is None:
        raise ValueError("run.device_id (or run.cuda_visible_devices) is required for the sim client")
    if not args.loongforge_root:
        args.loongforge_root = str(pathlib.Path(__file__).resolve().parents[5])
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.policy_server_port:
        args.policy_server_port = _free_port()
    if not args.run_id:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        args.run_id = f"lf_{group_task}_s{args.seed}_{stamp}_{os.getpid()}"
    if not args.additional_info:
        args.additional_info = f"ckpt_name={pathlib.Path(args.policy_ckpt_path).name or 'loongforge'},action_type=joint"

    ensure_plugin(robodojo_root, batch=bool(getattr(args, "eval_batch", False)))

    unit_args: List[argparse.Namespace] = []
    for index, spec in enumerate(unit_specs):
        unit = _kit_unit_args(args, spec, index, output_dir)
        # The layout restriction must exist before the sim starts: the official client reads
        # it when it builds the env, and one unit abandons every other layout of its task.
        write_layout_restriction(unit)
        block = pathlib.Path(unit.output_dir)
        write_policy_deploy_config(unit, block / "xpolicylab_deploy.yml")
        unit_args.append(unit)

    units = [_kit_queue_entry(unit, index) for index, unit in enumerate(unit_args)]
    robodojo_kit_driver.check_homogeneous(units)
    if getattr(args, "restart", False):
        # ``run.restart: true`` starts the units over, so no unit may inherit a marker from an
        # earlier launch. A plain re-run (coordinator retry / resume) keeps them, which is what
        # makes the driver skip the units that already finished.
        for unit in units:
            robodojo_kit_driver.marker_path(unit).unlink(missing_ok=True)
    queue_path = output_dir / "kit_queue.json"
    queue_path.write_text(json.dumps(units, indent=2), encoding="utf-8")
    print(
        f"[loongforge runner] kit group: {len(units)} unit(s) in one sim process "
        f"({', '.join(unit['task_name'] for unit in units)}); queue {queue_path}",
        flush=True,
    )

    sim_log = output_dir / "kit_group_official_eval.log"
    policy_procs: List[subprocess.Popen] = []
    sim_proc: Optional[subprocess.Popen] = None
    start = time.time()
    returncode = 1
    try:
        for unit, entry in zip(unit_args, units):
            block = pathlib.Path(unit.output_dir)
            policy_procs.append(
                start_policy_server(unit, block / "xpolicylab_deploy.yml", block / "xpolicylab_policy_server.log")
            )
        for unit, proc in zip(unit_args, policy_procs):
            _wait_port("127.0.0.1", int(unit.policy_server_port), float(args.policy_server_start_timeout_sec), proc)

        env = sim_client_env(args)
        # The driver also gets these on its command line; the environment keeps a manually
        # launched driver (and the official ``ROBODOJO_RUN_ID`` default) consistent.
        env[robodojo_kit_driver.QUEUE_ENV] = str(queue_path)
        env[robodojo_kit_driver.POLICY_NAME_ENV] = plugin_name(args)
        env["ROBODOJO_ROOT"] = str(robodojo_root)
        command = build_sim_command(args, kit_eval_policy_script(args, queue_path))
        with sim_log.open("w", encoding="utf-8") as log_file:
            log_file.write("COMMAND: " + " ".join(command) + "\n")
            log_file.write("KIT_QUEUE: " + str(queue_path) + "\n")
            log_file.write("PYTHONPATH: " + env["PYTHONPATH"] + "\n")
            log_file.flush()
            sim_proc = subprocess.Popen(
                command,
                cwd=str(robodojo_root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            deadline = start + args.timeout_sec if args.timeout_sec and args.timeout_sec > 0 else None
            returncode = _wait_kit_sim(sim_proc, sim_log, deadline)
    finally:
        _stop_process_group(sim_proc, grace_sec=5.0)
        for proc in policy_procs:
            _stop_process_group(proc)

    # Per-unit records in the existing format. A unit without its marker did not finish
    # (whatever the exit code says), so its rows carry a non-zero returncode and the
    # coordinator's coverage repair re-runs exactly that unit.
    unit_summaries: List[Dict[str, Any]] = []
    n_episodes = n_skipped = successes = 0
    for unit, unit_args_item in zip(units, unit_args):
        marker = robodojo_kit_driver.read_marker(unit)
        unit_rc = 0 if marker is not None else (int(returncode) if int(returncode) != 0 else 1)
        wall_sec = float(marker.get("wall_sec") or 0.0) if marker else time.time() - start
        source = result_dir(unit_args_item)
        artifacts = _collect_artifacts(unit_args_item, source)
        result: Dict[str, Any] = {}
        if artifacts.get("result_json"):
            result = json.loads(pathlib.Path(artifacts["result_json"]).read_text(encoding="utf-8"))
        if not result or not result_complete(unit_args_item, result):
            unit_rc = unit_rc or 1
            marker = None
        if unit_rc:
            returncode = returncode or unit_rc
        records = build_records(unit_args_item, result, unit_rc, wall_sec)
        block = pathlib.Path(unit_args_item.output_dir)
        for record in records:
            append_jsonl(block / "results.jsonl", record)
            append_jsonl(output_dir / "results.jsonl", record)
        evaluated = [record for record in records if not record.get("skipped")]
        if evaluated:
            write_summary_csv(block / "summary.csv", evaluated)
            write_suite_summary_csv(block / "suite_summary.csv", evaluated)
        unit_successes = sum(1 for record in evaluated if record.get("success"))
        summary = {
            "benchmark": "robodojo",
            "task_name": unit_args_item.task_name,
            "seed": int(unit_args_item.seed),
            "run_id": unit_args_item.run_id,
            "returncode": int(unit_rc),
            "completed": marker is not None,
            "wall_sec": round(float(wall_sec), 1),
            "layout_ids": list(unit_args_item.layout_ids or []),
            "n_episodes": len(evaluated),
            "n_skipped_unstable": len(records) - len(evaluated),
            "success_rate": result.get("success_rate"),
            "score": result.get("score"),
            "output_dir": str(block),
            "artifacts": {k: v for k, v in artifacts.items() if k != "videos"},
            "n_videos": len(artifacts.get("videos", [])),
        }
        (block / "robodojo_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        unit_summaries.append(summary)
        n_episodes += len(evaluated)
        n_skipped += len(records) - len(evaluated)
        successes += unit_successes
        if marker is None:
            with sim_log.open("a", encoding="utf-8") as handle:
                handle.write(
                    f"\n[loongforge runner] kit unit {unit['index']} ({unit_args_item.run_id}) left no marker; "
                    f"counting it as failed (sim rc={returncode})\n"
                )

    scores = [float(summary["score"]) for summary in unit_summaries if summary.get("score") is not None]
    summary = {
        "benchmark": "robodojo",
        "task_name": group_task,
        "seed": int(args.seed),
        "returncode": int(returncode),
        "kit_group": True,
        "n_units": len(units),
        "n_units_completed": sum(1 for item in unit_summaries if item["completed"]),
        "n_episodes": n_episodes,
        "n_skipped_unstable": n_skipped,
        "successes": successes,
        "success_rate": (successes / n_episodes) if n_episodes else None,
        # RoboDojo scores each unit separately; the group reports their mean, the per-unit
        # official scores stay in each unit's robodojo_summary.json.
        "score": (sum(scores) / len(scores)) if scores else None,
        "elapsed_sec": round(time.time() - start, 1),
        "output_dir": str(output_dir),
        "units": unit_summaries,
    }
    (output_dir / "robodojo_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


class ResidentKitSession:
    """One owned Isaac subprocess per slot, invalidated on any failed transaction."""

    def __init__(self, directory: pathlib.Path, cancel_event: Optional[threading.Event] = None):
        self.directory = pathlib.Path(directory)
        self.cancel_event = cancel_event or threading.Event()
        self.process = None
        self.ipc = None
        self.log = None
        self.first = None
        self.active_args = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Persisted ready/progress files stay in the unit cwd; sweep owned groups."""
        _stop_process_group(self.process, grace_sec=0.2)
        self.process = None
        if self.log is not None:
            self.log.close()
            self.log = None
        self.first = None

    def transact(self, args: argparse.Namespace, entry: Dict[str, Any], timeout_sec: float,
                 policy_process: Optional[subprocess.Popen] = None) -> int:
        deadline = time.monotonic() + timeout_sec if timeout_sec > 0 else float("inf")
        if self.first is not None and any(
            entry[k] != self.first[k] for k in robodojo_kit_driver.HOMOGENEOUS_FIELDS
        ):
            self.close()
        if self.process is not None and self.process.poll() is not None:
            self.close()
        if self.cancel_event.is_set():
            return 143
        if self.process is None:
            self.ipc = self.directory / uuid.uuid4().hex
            self.ipc.mkdir(parents=True, exist_ok=True)
            env = sim_client_env(args)
            env["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
            env.update({str(k): str(v) for k, v in (args.sim_env or {}).items()})
            env["PYTHONPATH"] = f"{args.kit_unit_output_dir}:{env['PYTHONPATH']}"
            self.log = (self.ipc / "official.log").open("a")
            command = [args.robodojo_python, "-u", str(pathlib.Path(robodojo_kit_driver.__file__).resolve()),
                       "--resident", str(self.ipc), "--robodojo-root", args.robodojo_root]
            self.process = subprocess.Popen(
                command, cwd=args.kit_unit_output_dir, env=env, stdin=subprocess.DEVNULL,
                stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
            self.first = entry
        log_path = self.ipc / "official.log"
        try:
            start_pos = log_path.stat().st_size if log_path.is_file() else 0
        except OSError:
            start_pos = 0
        request_id = uuid.uuid4().hex
        self.active_args = args
        robodojo_kit_driver.atomic_json(self.ipc / "request.json",
                                    {"request_id": request_id, "unit": entry})
        shutdown = {}
        hang = {}
        startup: Dict[str, Any] = {"t0": time.time(), "pos": start_pos, "progressed": False}
        last_probe = 0.0
        try:
            while True:
                if policy_process is not None and policy_process.poll() is not None:
                    self.close()
                    return 1
                if self.cancel_event.is_set() or time.monotonic() >= deadline:
                    self.close()
                    return 143 if self.cancel_event.is_set() else 124
                reply_path = self.ipc / "reply.json"
                if reply_path.is_file():
                    reply = json.loads(reply_path.read_text())
                    reply_path.unlink()
                    if reply.get("request_id") != request_id:
                        continue  # late/foreign replies can never complete this transaction
                    rc = int(reply["returncode"])
                    if rc:
                        self.close()
                    return rc
                if self.process.poll() is not None:
                    rc = self.process.returncode or 1
                    self.close()
                    return rc
                now = time.monotonic()
                if now - last_probe >= 1.0:
                    last_probe = now
                    if _startup_hung(log_path, startup):
                        print(
                            f"[loongforge runner] HUNG: no step progress for {STARTUP_HANG_SEC:.0f} s since unit dispatch; stopping resident kit",
                            file=sys.stderr,
                            flush=True,
                        )
                        self.close()
                        return 137
                    if _shutdown_hung(log_path, shutdown) or _zenity_hung(log_path, hang):
                        self.close()
                        return 137
                time.sleep(0.02)
        except BaseException:
            self.close()
            raise
        finally:
            self.active_args = None


def _prepare_resident_unit(args: argparse.Namespace) -> None:
    """Writable unit overlay: official checkout stays entirely read-only."""
    root = pathlib.Path(args.robodojo_root).resolve()
    block = pathlib.Path(args.kit_unit_output_dir).resolve()
    block.mkdir(parents=True, exist_ok=True)
    for name in ("Assets", "env_cfg", "task"):
        link = block / name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(root / name, target_is_directory=True)
    xpolicy = block / "XPolicyLab"
    policy = xpolicy / "policy"
    package = policy / plugin_name(args)
    package.mkdir(parents=True, exist_ok=True)
    for directory in (xpolicy, policy):
        (directory / "__init__.py").write_text(
            "from pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n")
    for name, content in _plugin_files(plugin_name(args), bool(args.eval_batch)).items():
        (package / name).write_text(content)
    # Startup sees the overlay for import lookup, while assets keep their original root.
    args.run_id = args.kit_unit_run_id
    args.policy_server_port = _free_port()
    write_layout_restriction(args)


def _read_resident_artifact(path: pathlib.Path, wanted: set) -> Dict[str, Any]:
    """Reject corrupt source data before either coverage checks or recovery merges."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: artifact must be a mapping")
    for key in ("success_nums", "fail_nums", "unstable_nums"):
        if key in data and (
                not math.isfinite(float(data[key])) or int(data[key]) < 0):
            raise ValueError(f"{path}: {key} must be finite and nonnegative")
    details = data.get("details", {})
    if not isinstance(details, dict):
        raise ValueError(f"{path}: details must be a mapping")
    layouts = []
    for detail in details.values():
        if not isinstance(detail, dict):
            raise ValueError(f"{path}: detail must be a mapping")
        if not math.isfinite(float(detail["layout_id"])):
            raise ValueError(f"{path}: layout_id must be finite")
        layouts.append(int(detail["layout_id"]))
        if not math.isfinite(float(detail.get("score", float(bool(detail.get("success")))))):
            raise ValueError(f"{path}: score must be finite")
    if len(layouts) != len(set(layouts)) or (wanted and not set(layouts) <= wanted):
        raise ValueError(f"{path}: duplicate or unplanned layout")
    return data


def _resident_result(args: argparse.Namespace) -> Dict[str, Any]:
    """Recover real details from result AND original manifest, deduped by layout."""
    source = result_dir(args)
    payload = {}
    details = {}
    wanted = set(int(i) for i in (args.layout_ids or []))
    for path in (source.parent / f"_resume_{args.run_id}.json", source / "_result.json"):
        try:
            data = _read_resident_artifact(path, wanted)
        except (OSError, KeyError, TypeError, ValueError, OverflowError):
            # Failure is reported separately; recover only the other valid source.
            continue
        payload.update(data)
        for detail in (data.get("details") or {}).values():
            if isinstance(detail, dict) and "layout_id" in detail:
                details[int(detail["layout_id"])] = detail
    payload["details"] = {str(n): detail for n, (layout, detail) in enumerate(sorted(details.items()))
                          if not wanted or layout in wanted}
    marker_args = copy.copy(args)
    marker_args.output_dir = args.kit_unit_output_dir
    payload["_official_completed"] = robodojo_kit_driver.read_marker(
        _kit_queue_entry(marker_args, 0)) is not None
    return payload


def _resident_artifacts_valid(args: argparse.Namespace) -> bool:
    """Validate each original artifact before merging may hide duplicates/extra layouts."""
    source = result_dir(args)
    wanted = set(int(i) for i in (args.layout_ids or []))
    for path in (source.parent / f"_resume_{args.run_id}.json", source / "_result.json"):
        if not path.exists():
            continue
        try:
            _read_resident_artifact(path, wanted)
        except (OSError, KeyError, TypeError, ValueError, OverflowError):
            return False
    return True


def run_resident_unit(args: argparse.Namespace, session: ResidentKitSession) -> Dict[str, Any]:
    """Public runner transaction: fresh policy bridge, reused Kit, validated stable results."""
    check_robodojo_root(pathlib.Path(args.robodojo_root), args.env_cfg_type)
    _prepare_resident_unit(args)
    block = pathlib.Path(args.kit_unit_output_dir)
    worker = pathlib.Path(args.output_dir)
    worker.mkdir(parents=True, exist_ok=True)
    entry_args = copy.deepcopy(args)
    entry_args.output_dir = str(block)
    entry = _kit_queue_entry(entry_args, 0)
    start = time.monotonic()
    deadline = start + float(args.timeout_sec) if args.timeout_sec and args.timeout_sec > 0 else float("inf")
    rc = 0
    error = ""
    policy = None
    try:
        if not _resident_artifacts_valid(args):
            raise ValueError("resident artifacts contain duplicate, extra or malformed layouts")
        if robodojo_kit_driver.read_marker(entry) is None or not result_complete(args, _resident_result(args)):
            robodojo_kit_driver.marker_path(entry).unlink(missing_ok=True)
            manifest = result_dir(args).parent / f"_resume_{args.run_id}.json"
            if manifest.is_file() and args.layout_ids:
                state = json.loads(manifest.read_text())
                completed_ids = {int(detail["layout_id"])
                                 for detail in (state.get("details") or {}).values()}
                pending_ids = set(int(i) for i in args.layout_ids) - completed_ids
                # PhysX abandonment is attempt-local. Keep layouts outside the
                # original unit restricted, but release owed layouts for retry.
                state["abandoned_layout_ids"] = [
                    int(i) for i in state.get("abandoned_layout_ids", [])
                    if int(i) not in pending_ids]
                # Official unstable_nums is cumulative across attempts; reset before
                # retrying pending_ids so a layout that passes on retry does not leave
                # a stale unstable_nums > len(missing) mismatch.
                state["unstable_nums"] = 0
                robodojo_kit_driver.atomic_json(manifest, state)
            deploy = block / "xpolicylab_deploy.yml"
            write_policy_deploy_config(args, deploy)
            policy = start_policy_server(args, deploy, block / "policy.log")
            _wait_port("127.0.0.1", args.policy_server_port,
                       min(float(args.policy_server_start_timeout_sec), deadline - time.monotonic()),
                       policy, cancel_event=session.cancel_event)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("resident unit deadline reached during policy startup")
            rc = session.transact(args, entry, remaining if deadline != float("inf") else 0,
                                  policy_process=policy)
    except InterruptedError as exc:
        session.close()
        rc = 143
        error = str(exc)
    except TimeoutError as exc:
        session.close()
        rc = 124
        error = str(exc)
    except Exception as exc:
        session.close()
        rc = 1
        error = f"{type(exc).__name__}: {exc}"
    finally:
        _stop_process_group(policy, grace_sec=0.2)
    result = _resident_result(args)
    # If every reset was unstable, official main completes without run_eval()
    # and therefore without _result.json. Only its persisted completion counts.
    all_skipped = bool(args.layout_ids) and not result.get("details") and result_complete(args, result)
    completed = robodojo_kit_driver.read_marker(entry) is not None and (
        ((result_dir(args) / "_result.json").is_file() or all_skipped)
        and _resident_artifacts_valid(args)
        and result_complete(args, result))
    if not completed:
        rc = rc or 1
        error = error or "official completion marker/result coverage missing"
        robodojo_kit_driver.marker_path(entry).unlink(missing_ok=True)
        session.close()
    # Partial results are real episodes, never synthetic skipped rows. Their stable
    # layout ids survive migration and get refreshed with the final unit's result.
    done_ids = {int(d["layout_id"]) for d in result.get("details", {}).values()}
    abandoned = _authoritative_physx_abandoned(args, result) if completed else []
    approved = sorted(set(args.layout_ids or []) - done_ids - set(abandoned)) if completed else []
    records = build_records(args, result, rc, time.monotonic() - start,
                            approved_skipped_layout_ids=approved,
                            approved_physx_abandoned_layout_ids=abandoned)
    for record in records:
        layout = int(record["layout_id"])
        record["episode_id"] = f"robodojo/{args.task_name}/seed{args.seed}/layout{layout:04d}"
        if args.layout_ids:
            record["episode_idx"] = args.episode_offset + list(args.layout_ids).index(layout)
    text = "".join(json.dumps(row) + "\n" for row in records)
    for target in (block, worker):
        (target / "results.jsonl").write_text(text)
    # Keep original manifest for audit/resume even when official main deleted it.
    manifest = result_dir(args).parent / f"_resume_{args.run_id}.json"
    if manifest.exists():
        shutil.copy2(manifest, block / "official_manifest.json")
    summary = {"returncode": rc, "completed": completed, "run_id": args.run_id,
               "n_episodes": len(records), "output_dir": str(block), "error": error}
    for target in (block, worker):
        (target / "robodojo_summary.json").write_text(json.dumps(summary))
    return summary


def run_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    """Evaluate one (task, layout seed) through the official RoboDojo sim client."""
    if getattr(args, "kit_unit_output_dir", ""):
        with ResidentKitSession(pathlib.Path(args.output_dir) / "session") as session:
            return run_resident_unit(args, session)
    kit_units = getattr(args, "kit_units", None)
    if kit_units and len(kit_units) > 1:
        # ``benchmark.kit_group_units > 1``: the plan packed several units into this shard.
        return run_kit_group(args, kit_units)
    robodojo_root = pathlib.Path(args.robodojo_root).resolve()
    check_robodojo_root(robodojo_root, args.env_cfg_type)
    if not args.task_name:
        raise ValueError("benchmark.task_name is required")
    if args.device_id is None:
        raise ValueError("run.device_id (or run.cuda_visible_devices) is required for the sim client")
    if not args.loongforge_root:
        args.loongforge_root = str(pathlib.Path(__file__).resolve().parents[5])
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.policy_server_port:
        args.policy_server_port = _free_port()
    if not args.run_id:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        args.run_id = f"lf_{args.task_name}_s{args.seed}_{stamp}_{os.getpid()}"
    if not args.additional_info:
        args.additional_info = f"ckpt_name={pathlib.Path(args.policy_ckpt_path).name or 'loongforge'},action_type=joint"

    ensure_plugin(robodojo_root, batch=bool(getattr(args, "eval_batch", False)))
    deploy_cfg_path = output_dir / "xpolicylab_deploy.yml"

    policy_log = output_dir / "xpolicylab_policy_server.log"
    sim_log = output_dir / f"{args.task_name}_seed{args.seed}_official_eval.log"
    policy_proc: Optional[subprocess.Popen] = None
    sim_proc: Optional[subprocess.Popen] = None
    start = time.time()
    returncode = 1
    error = ""
    restriction = None
    restriction_state = None
    try:
        # A reused worker log must not supply completion evidence for a new attempt.
        sim_log.write_text("", encoding="utf-8")
        restriction = write_layout_restriction(args)
        if restriction is not None:
            restriction_state = json.loads(restriction.read_text())
        write_policy_deploy_config(args, deploy_cfg_path)
        policy_proc = start_policy_server(args, deploy_cfg_path, policy_log)
        _wait_port("127.0.0.1", int(args.policy_server_port), float(args.policy_server_start_timeout_sec), policy_proc)

        env = sim_client_env(args)
        command = build_sim_command(args)
        with sim_log.open("w", encoding="utf-8") as log_file:
            log_file.write("COMMAND: " + " ".join(command) + "\n")
            log_file.write("PYTHONPATH: " + env["PYTHONPATH"] + "\n")
            log_file.flush()
            sim_proc = subprocess.Popen(
                command,
                cwd=str(robodojo_root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            deadline = start + args.timeout_sec if args.timeout_sec and args.timeout_sec > 0 else None
            hang: Dict[str, float] = {}
            shutdown: Dict[str, float] = {}
            startup: Dict[str, Any] = {"t0": time.time(), "pos": 0, "progressed": False}
            while True:
                try:
                    returncode = sim_proc.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if deadline is not None and time.time() > deadline:
                    log_file.write(f"\nTIMEOUT after {args.timeout_sec} seconds\n")
                    log_file.flush()
                    _stop_process_group(sim_proc)
                    returncode = 124
                    break
                if _startup_hung(sim_log, startup):
                    log_file.write(
                        f"\nHUNG: no step progress for {STARTUP_HANG_SEC:.0f} s since launch; stopping\n"
                    )
                    log_file.flush()
                    _stop_process_group(sim_proc)
                    returncode = 137
                    break
                if _zenity_hung(sim_log, hang):
                    log_file.write(
                        f"\nHUNG: no step progress for {ZENITY_HANG_SEC:.0f} s after a zenity crash-dialog attempt; stopping\n"
                    )
                    log_file.flush()
                    _stop_process_group(sim_proc)
                    returncode = 137
                    break
                if _shutdown_hung(sim_log, shutdown):
                    log_file.write(
                        f"\nSHUTDOWN HANG: still running {SHUTDOWN_HANG_SEC:.0f} s after Kit shutdown; stopping\n"
                    )
                    log_file.flush()
                    _stop_process_group(sim_proc)
                    # Unstable resets need not write a result. Use exactly the same
                    # identity/count/coverage evidence as the normal return path.
                    returncode = 0 if _normal_result(args, sim_log)["completed"] else 137
                    break
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        returncode = 1
    finally:
        _stop_process_group(sim_proc, grace_sec=5.0)
        _stop_process_group(policy_proc)

    source = result_dir(args)
    artifacts = _collect_artifacts(args, source)
    evidence = _normal_result(args, sim_log)
    if restriction_state is not None and restriction.exists():
        try:
            # Official persistence drops bootstrap-only fields, even on a crash.
            # Restore the unit contract without touching its original progress/counts.
            state = _normal_artifact(args, restriction, restriction.read_text())
            state["layout_ids"] = restriction_state["layout_ids"]
            robodojo_kit_driver.atomic_json(restriction, state)
        except (OSError, KeyError, TypeError, ValueError, OverflowError):
            # The evidence seam already reports this invalid original artifact.
            # Never repair corrupt data by overwriting it with a bootstrap state.
            pass
    if restriction_state is not None and not restriction.exists():
        # Official completion deletes the resume file even for PhysX-abandoned
        # work. Retain the original unit contract and validated real progress,
        # as resident mode does, so same-run retries cannot replay or change units.
        state = restriction_state
        details = evidence["result"]["details"]
        state.update(details=details,
                     completed_layout_ids=sorted(d["layout_id"] for d in details.values()),
                     success_nums=sum(bool(d["success"]) for d in details.values()),
                     fail_nums=sum(not d["success"] for d in details.values()),
                     total_score=sum(d["score"] for d in details.values()))
        counts = evidence["official_final_counts"]
        if counts is None:
            state.pop("unstable_nums", None)  # Unknown final counts stay unknown.
        else:
            state["unstable_nums"] = counts["unstable_nums"]
        robodojo_kit_driver.atomic_json(restriction, state)
    completed = int(returncode) == 0 and evidence["completed"]
    if not completed:
        returncode = returncode or 1
        error = error or evidence["error"] or f"official client exited {returncode}"
        with sim_log.open("a", encoding="utf-8") as handle:
            handle.write(f"\n[loongforge runner] incomplete: {error}\n")
    result = evidence["result"]
    records = build_records(args, result, returncode, time.time() - start,
                            approved_skipped_layout_ids=evidence["approved_skipped_layout_ids"] if completed else [])
    # Each attempt replaces worker output; the coordinator unions stable identities
    # across workers/repair units. Never append stale coverage from a previous attempt.
    (output_dir / "results.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    evaluated = [record for record in records if not record.get("skipped")]
    if evaluated:
        write_summary_csv(output_dir / "summary.csv", evaluated)
        write_suite_summary_csv(output_dir / "suite_summary.csv", evaluated)
    summary = {
        "benchmark": "robodojo",
        "task_name": args.task_name,
        "seed": int(args.seed),
        "returncode": int(returncode),
        "completed": completed,
        "error": error,
        "official_final_counts": evidence["official_final_counts"],
        "completion_evidence": {k: evidence[k] for k in ("manifest_path", "completion_line", "count_line")},
        "planned_layout_ids": list(args.layout_ids or []),
        "n_episodes": len(evaluated),
        "n_skipped_unstable": len(records) - len(evaluated),
        "success_rate": result.get("success_rate"),
        "score": result.get("score"),
        "output_dir": str(output_dir),
        "artifacts": {k: v for k, v in artifacts.items() if k != "videos"},
        "n_videos": len(artifacts.get("videos", [])),
    }
    (output_dir / "robodojo_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
