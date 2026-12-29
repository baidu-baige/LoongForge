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
   :class:`~loongforge.evaluation.embodied.bridges.robodojo_policy.RoboDojoPolicyModel`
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

With ``benchmark.kit_group_units > 1``, each coordinator slot keeps an Isaac Sim process
and pulls one shard at a time from the live queue. Every shard keeps its own resume state.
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
import warnings
from typing import Any, Dict, List, Optional

import yaml

from loongforge.evaluation.embodied.metrics.results import write_suite_summary_csv, write_summary_csv
from loongforge.evaluation.embodied.orchestrator.runners.robodojo import kit_driver as robodojo_kit_driver
from loongforge.evaluation.embodied.orchestrator.runners.robodojo import layout_refill

PLUGIN_NAME = "LoongForge"
BATCH_PLUGIN_NAME = "LoongForgeBatch"  # eval_batch: true (several envs per Isaac Sim process)
# Read by the generated plugin's deploy.py in the sim process (benchmark.skip_intra_chunk_obs,
# deprecated alias benchmark.chunk_start_obs_only): it takes an observation only at chunk start.
CHUNK_START_OBS_ONLY_ENV = "LOONGFORGE_ROBODOJO_CHUNK_START_OBS_ONLY"
# Internal-only render-sync stride env var; deploy.py defaults internally to 1 and
# this runner does not expose it as a user YAML option.
CHUNK_OBS_RENDER_STRIDE_ENV = "LOONGFORGE_ROBODOJO_CHUNK_OBS_RENDER_STRIDE"
# Bridges whose policy needs every 25-Hz in-chunk observation for temporal history conditioning.
_PER_STEP_HISTORY_BRIDGES = frozenset({"vpp2_ee16"})
# benchmark.sim_patches: patches applied inside the RoboDojo sim process.
# The hardware-independent set is on by default: it changes no call order and no episode
# result, and its fingerprint check refuses to run against an unexpected RoboDojo version.
# ``sim_patches: []`` in the config disables them. The names go in an env var and the
# bootstrap directory on PYTHONPATH, so the RoboDojo checkout and the official command line
# stay untouched.
SIM_PATCHES_ENV = "LOONGFORGE_ROBODOJO_SIM_PATCHES"
DEFAULT_SIM_PATCHES = ("joint_state_nocopy", "usd_ui_listeners_off", "usd_extra_listeners_off")
_SIM_PATCH_BOOTSTRAP = pathlib.Path(__file__).resolve().parent / "robodojo" / "sim_patches" / "bootstrap"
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
                             "(benchmark.fallback_layout_ids from the planner)")
    parser.add_argument("--episode-offset", type=int, default=0,
                        help="index of this unit's first episode within the task")
    parser.add_argument("--batch-parallel", action="store_true",
                        help="with --eval-batch: send the envs' chunk requests concurrently")
    parser.add_argument("--skip-intra-chunk-obs", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="with --eval-batch: observe only at chunk start (default: on with "
                             "--eval-batch; --no-skip-intra-chunk-obs restores per-step observations)")
    parser.add_argument("--chunk-start-obs-only", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="deprecated alias for --skip-intra-chunk-obs")
    parser.add_argument("--sim-patches", type=json.loads, default=None,
                        help="patch names applied inside the RoboDojo sim process; "
                             f"default: {list(DEFAULT_SIM_PATCHES)}, [] disables")
    parser.add_argument("--accept-physx-abandoned", action="store_true",
                        help="explicitly classify official PhysX-abandoned layouts as physx_abandoned instead of failing coverage")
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
        (benchmark, "sim_patches", "sim_patches"),
        (benchmark, "layout_ids", "layout_ids"),
        (benchmark, "fallback_layout_ids", "layout_fallback_ids"),
        (benchmark, "episode_offset", "episode_offset"),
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
        (run, "layout_pool_path", "layout_pool_path"),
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
            from loongforge.evaluation.embodied.bridges.robodojo_policy import chunk_lengths_from_model

            first, rest = chunk_lengths_from_model(model)
            args.first_chunk_len = args.first_chunk_len or first
            args.chunk_len = args.chunk_len or rest
    if args.device_id is None and run.get("cuda_visible_devices") is not None:
        args.device_id = int(str(run["cuda_visible_devices"]).split(",")[0])
    if not args.policy_python:
        args.policy_python = getattr(args, "server_python", "") or sys.executable
    yaml_skip = benchmark.get("skip_intra_chunk_obs")
    yaml_legacy = benchmark.get("chunk_start_obs_only")
    cli_skip = getattr(args, "skip_intra_chunk_obs", None)
    cli_legacy = getattr(args, "chunk_start_obs_only", None)
    skip_val = yaml_skip if yaml_skip is not None else cli_skip
    legacy_val = yaml_legacy if yaml_legacy is not None else cli_legacy
    if legacy_val is not None:
        warnings.warn(
            "benchmark.chunk_start_obs_only is deprecated; use benchmark.skip_intra_chunk_obs instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if skip_val is not None and bool(skip_val) != bool(legacy_val):
            raise ValueError(
                "Conflicting values for benchmark.skip_intra_chunk_obs and deprecated alias "
                "benchmark.chunk_start_obs_only"
            )
        if skip_val is None:
            skip_val = bool(legacy_val)
    needs_per_step_obs = getattr(args, "action_bridge", "") in _PER_STEP_HISTORY_BRIDGES
    if skip_val is None:
        # Only the batched loop has in-chunk observations to drop; follow eval_batch unless
        # configured otherwise or the bridge requires per-step history observations.
        skip_val = bool(getattr(args, "eval_batch", False)) and not needs_per_step_obs
    else:
        skip_val = bool(skip_val)
    args.skip_intra_chunk_obs = skip_val
    args.chunk_start_obs_only = skip_val
    if args.skip_intra_chunk_obs and not getattr(args, "eval_batch", False):
        # Only the batched loop has in-chunk observations to drop.
        raise ValueError(
            "benchmark.skip_intra_chunk_obs (deprecated alias: benchmark.chunk_start_obs_only) "
            "needs benchmark.eval_batch"
        )
    if args.skip_intra_chunk_obs and needs_per_step_obs:
        raise ValueError(
            "benchmark.skip_intra_chunk_obs (deprecated alias: benchmark.chunk_start_obs_only) "
            f"cannot be enabled for action_bridge={args.action_bridge!r}: "
            "per-step 25-Hz observation history is required"
        )
    if getattr(args, "action_bridge", "") == "vpp2_ee16":
        if getattr(args, "sim_patches", None) is None:
            args.sim_patches = []
        if args.first_chunk_len is None:
            args.first_chunk_len = 24
        if args.chunk_len is None:
            args.chunk_len = 24
        if int(args.first_chunk_len) != 24 or int(args.chunk_len) != 24:
            raise ValueError(
                "vpp2_ee16 requires first_chunk_len=24 and chunk_len=24, "
                f"got first_chunk_len={args.first_chunk_len!r}, chunk_len={args.chunk_len!r}"
            )
    return args


_GENERATED_BY = "generated by loongforge.evaluation.embodied.orchestrator.runners.robodojo_runner"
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
            "from loongforge.evaluation.embodied.bridges.robodojo_policy import RoboDojoPolicyModel as Model\n\n"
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
            tmp = path.with_name(f".{filename}.tmp.{os.getpid()}")
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, path)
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
    extra = {str(key): str(value) for key, value in (args.sim_env or {}).items()}
    extra_paths = extra.pop("PYTHONPATH", "")
    env.update(extra)
    if extra_paths:
        env["PYTHONPATH"] = f"{env['PYTHONPATH']}:{extra_paths}"
    env["ROBODOJO_RUN_ID"] = args.run_id
    if args.eval_num:
        env["EVAL_NUM"] = str(int(args.eval_num))
    skip_obs = getattr(args, "skip_intra_chunk_obs", None)
    if skip_obs is None:
        skip_obs = getattr(args, "chunk_start_obs_only", False)
    env.pop(CHUNK_START_OBS_ONLY_ENV, None)
    if skip_obs:
        # The generated deploy.py reads it from the environment: the plugin is stdlib-only and
        # has no access to the deploy config.
        env[CHUNK_START_OBS_ONLY_ENV] = "1"
    patches = (list(DEFAULT_SIM_PATCHES) if getattr(args, "sim_patches", None) is None
               else [str(name) for name in args.sim_patches])
    refill = bool(getattr(args, "layout_fallback_ids", None))
    resident = bool(getattr(args, "kit_unit_output_dir", ""))
    if patches or refill or resident:
        if not (_SIM_PATCH_BOOTSTRAP / "sitecustomize.py").is_file():
            raise FileNotFoundError(f"RoboDojo sim bootstrap not found: {_SIM_PATCH_BOOTSTRAP}")
        env["PYTHONPATH"] = f"{_SIM_PATCH_BOOTSTRAP}:{env['PYTHONPATH']}"
    env.pop(SIM_PATCHES_ENV, None)
    env.pop(layout_refill.PLAN_ENV, None)
    if patches:
        env[SIM_PATCHES_ENV] = ",".join(patches)
    if refill or resident:
        env[layout_refill.PLAN_ENV] = str(_layout_plan_path(args)) if refill else ""
    return env


def start_policy_server(args: argparse.Namespace, deploy_cfg_path: pathlib.Path, log_path: pathlib.Path) -> subprocess.Popen:
    """Start the XPolicyLab policy server hosting the LoongForge bridge (CPU only)."""
    robodojo_root = pathlib.Path(args.robodojo_root).resolve()
    env = _base_env(args, args.policy_python)
    if getattr(args, "kit_unit_output_dir", ""):
        env["PYTHONPATH"] = f"{args.kit_unit_output_dir}:{env['PYTHONPATH']}"
    env["CUDA_VISIBLE_DEVICES"] = ""
    if getattr(args, "action_bridge", "") == "vpp2_ee16":
        for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.setdefault(_thread_var, "1")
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


def build_sim_command(args: argparse.Namespace) -> List[str]:
    """Official sim client entry (the RoboDojo script; see ``eval_policy_script``)."""
    robodojo_root = pathlib.Path(args.robodojo_root).resolve()
    return [
        "bash",
        str(eval_policy_script(args)),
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


def _layout_plan_path(args: argparse.Namespace) -> pathlib.Path:
    return result_dir(args).with_name(f"_lf_layout_plan_{args.run_id}.json")


def _manifest_path(args: argparse.Namespace) -> pathlib.Path:
    return result_dir(args).with_name(f"_resume_{args.run_id}.json")


def _layout_plan(args: argparse.Namespace) -> Dict[str, Any]:
    path = _layout_plan_path(args)
    pool = getattr(args, "layout_pool_path", None) or path.with_name(f"_lf_layout_claims_{args.run_id}.json")
    return {
        "run_id": args.run_id, "task_name": args.task_name, "env_cfg_type": args.env_cfg_type,
        "seed": args.seed, "layout_ids": list(args.layout_ids), "episode_offset": args.episode_offset,
        "fallback_layout_ids": getattr(args, "layout_fallback_ids", None),
        "pool": str(pathlib.Path(pool).resolve()),
    }


def _coverage_slots(args: argparse.Namespace, details: Dict[str, Any]) -> Dict[int, int]:
    """Map each actual layout to one slot of the original shard, including partial runs."""
    primary = list(args.layout_ids or [])
    done = {detail["layout_id"] for detail in details.values()}
    missing = [slot for slot, layout in enumerate(primary) if layout not in done]
    eligible = set(getattr(args, "layout_fallback_ids", None) or ())
    spare = [detail["layout_id"] for _, detail in sorted(details.items(), key=lambda kv: int(kv[0]))
             if detail["layout_id"] in eligible]
    slots = {layout: slot for slot, layout in enumerate(primary) if layout in done}
    slots.update(zip(spare, missing))
    return slots


def write_layout_restriction(args: argparse.Namespace) -> Optional[pathlib.Path]:
    """Prepare the official resume data and the immutable LoongForge layout plan."""
    if not getattr(args, "layout_ids", None):
        return None
    wanted = list(args.layout_ids)
    fallback = list(getattr(args, "layout_fallback_ids", None) or [])
    candidate = set(wanted) | set(fallback)
    if len(candidate) != len(wanted) + len(fallback):
        raise ValueError("RoboDojo primary and fallback layout IDs must be distinct")
    available = layout_refill.available_layouts(layout_dir(args), args.task_name)
    missing = sorted(set(candidate) - set(available))
    if missing:
        raise ValueError(f"layout ids {missing} not in {layout_dir(args)}")
    manifest = _manifest_path(args)
    result_path = result_dir(args) / "_result.json"
    plan_path = _layout_plan_path(args)
    plan = _layout_plan(args)
    if plan_path.exists():
        if json.loads(plan_path.read_text(), object_pairs_hook=_normal_json_object) != plan:
            raise ValueError("mismatched planned layouts or pool for existing run_id; use a fresh run_id")
    elif manifest.exists() or result_path.exists():
        known = manifest if manifest.exists() else result_path
        state = _normal_artifact(args, known, known.read_text())
        if "layout_ids" not in state or plan["fallback_layout_ids"] is not None:
            raise ValueError("planned layouts unknown for existing run_id; use a fresh run_id")
    args.eval_num = len(wanted)
    progress, errors = _read_official_artifacts(args, [p for p in (manifest, result_path) if p.exists()])
    if errors:
        raise ValueError("; ".join(errors))
    if not plan_path.exists():
        robodojo_kit_driver.atomic_json(plan_path, plan)
    details = progress["details"]
    successes = sum(bool(d["success"]) for d in details.values())
    done = {d["layout_id"] for d in details.values()}
    # Only exclude unrelated layouts. The SeedManager hook filters filled slots;
    # abandoned-but-unfilled layouts may be retried by this same shard.
    robodojo_kit_driver.atomic_json(manifest, {
        "run_id": args.run_id, "layout_ids": wanted + fallback, "fallback_layout_ids": fallback,
        "success_nums": successes, "fail_nums": len(details) - successes, "unstable_nums": 0,
        "total_score": sum(d["score"] for d in details.values()), "completed_layout_ids": sorted(done),
        "abandoned_layout_ids": sorted(set(available) - candidate),
        "details": details, "restart_count": 0,
    })
    return manifest


def _authoritative_physx_abandoned(args: argparse.Namespace, result: Dict[str, Any]) -> List[int]:
    """Planned layouts explicitly abandoned by official PhysX on a completed unit."""
    if not bool(getattr(args, "accept_physx_abandoned", False)):
        return []
    if result.get("_official_completed") is not True:
        return []
    wanted = set(getattr(args, "layout_ids", None) or [])
    done = {int(item["layout_id"]) for item in (result.get("details") or {}).values()}
    abandoned = {int(i) for i in (result.get("abandoned_layout_ids") or [])}
    return sorted((wanted - done) & abandoned)


def result_complete(args: argparse.Namespace, result: Dict[str, Any]) -> bool:
    """Check that an official result covers the unit's requested episodes."""
    try:
        error, _, _ = _completion_coverage(args, result, result.get("_official_completed") is True, None)
        return not error
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def _completion_coverage(args, result, finished, counts):
    """Validate coverage once, independently of the normal/resident completion signal."""
    details = result["details"]
    primary = list(args.layout_ids or [])
    spares = getattr(args, "layout_fallback_ids", None)
    layouts = {detail["layout_id"] for detail in details.values()}
    count = len(details)
    if len(layouts) != count or (primary and not layouts <= set(primary).union(spares or ())):
        return "duplicate or unplanned real layout", [], []
    if not finished:
        return "official completion missing", [], []
    if counts is not None:
        successes = sum(bool(d["success"]) for d in details.values())
        if counts["success_nums"] != successes or counts["fail_nums"] != count - successes:
            return "official final S/F/U disagree with real details/planned coverage", [], []
    if not primary:
        return ("" if count >= max(1, int(args.eval_num or 0)) else "official real detail coverage incomplete"), [], []
    if count == len(primary):
        return "", [], []
    if count > len(primary) or spares is not None:
        return f"official real detail coverage incomplete: {count}/{len(primary)}; fallback exhausted or missing", [], []
    # Legacy explicit no-refill probes can still audit authoritative skipped layouts.
    abandoned = _authoritative_physx_abandoned(args, dict(result, _official_completed=True))
    missing = sorted(set(primary) - layouts - set(abandoned))
    unstable = counts.get("unstable_nums") if counts is not None else result.get("unstable_nums")
    if unstable == len(missing):
        return "", missing, abandoned
    return "official final S/F/U disagree with real details/planned coverage", [], []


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
    slots = _coverage_slots(args, details)
    if wanted and int(returncode) == 0:
        # Authorization is supplied by the normal evidence seam or validated resident
        # transaction, never by arbitrary fields in an input result JSON.
        approved = set(approved_skipped_layout_ids or [])
        approved_abandoned = set(approved_physx_abandoned_layout_ids or [])
        for slot, layout in enumerate(wanted):
            if slot in slots.values():
                continue
            if layout in approved_abandoned or layout in approved:
                reason = "physx_abandoned" if layout in approved_abandoned else "unstable_layout"
                records.append({
                    **common,
                    "episode_idx": offset + slot,
                    "episode_id": f"robodojo/{args.task_name}/seed{args.seed}/layout{layout:04d}",
                    "layout_id": layout,
                    "success": 0,
                    "score": None,
                    "skipped": True,
                    "skip_category": reason,
                    "failure_reason": reason,
                })
    for index, detail in items:
        success = int(bool(detail.get("success")))
        layout = detail.get("layout_id")
        if wanted:
            if layout not in slots:
                continue  # Out-of-budget data was already rejected by the coverage check.
            episode_idx = offset + slots[layout]
        else:
            episode_idx = offset + int(index)
        episode_id = (
            f"robodojo/{args.task_name}/seed{args.seed}/layout{layout:04d}" if wanted
            else f"robodojo/{args.task_name}/seed{args.seed}/ep{episode_idx:04d}")
        records.append(
            {
                **common,
                "episode_idx": episode_idx,
                "episode_id": episode_id,
                "layout_id": detail.get("layout_id"),
                **({"planned_layout_id": wanted[slots[layout]]} if wanted else {}),
                "success": success,
                "score": float(detail.get("score", float(success))),
                "failure_reason": None if success else "not_successful",
            }
        )
    return records


def _coverage_summary(args, result, records):
    real = [row for row in records if not row.get("skipped")]
    primary = list(args.layout_ids or [])
    covered = {row["episode_idx"] - int(args.episode_offset or 0) for row in real}
    layouts = {row["layout_id"] for row in real}
    n_skipped = sum(row.get("skip_category") == "unstable_layout" for row in records)
    return {
        "benchmark": "robodojo", "task_name": args.task_name, "seed": int(args.seed), "run_id": args.run_id,
        "n_episodes": len(real), "n_skipped_unstable": n_skipped,
        "planned_layout_ids": primary, "actual_layout_ids": sorted(i for i in layouts if i is not None),
        "missing_planned_layout_ids": [layout for index, layout in enumerate(primary) if index not in covered],
        "refilled_layout_ids": sorted(layouts - set(primary)) if primary else [],
        "physx_abandoned_layout_ids": sorted((set(primary).union(getattr(args, "layout_fallback_ids", None) or ())
                                              & set(result.get("abandoned_layout_ids", ()))) - layouts),
        "official_unstable_count": result.get("unstable_nums"),
    }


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
    root = pathlib.Path(getattr(args, "kit_unit_output_dir", "") or args.robodojo_root).resolve()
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
        if not isinstance(index, str) or not index.isdecimal() or str(int(index)) != index:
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


def _merge_official_artifacts(args, artifacts):
    """Preserve real details from both protocol files; disagreeing artifacts fail closed."""
    source = result_dir(args)
    manifest = _manifest_path(args).resolve()
    errors = []
    payload, details, indices = {}, {}, {}
    for path, text in artifacts.items():
        try:
            if path.resolve() not in (manifest, (source / "_result.json").resolve()):
                raise ValueError(f"{path}: unexpected artifact path")
            data = _normal_artifact(args, path, text)
            for index, detail in data.get("details", {}).items():
                layout = detail["layout_id"]
                if layout in details and (details[layout] != detail or indices[layout] != index):
                    raise ValueError(f"{path}: conflicting detail for layout {layout}")
            details.update({d["layout_id"]: d for d in data.get("details", {}).values()})
            indices.update({d["layout_id"]: index for index, d in data.get("details", {}).items()})
            payload.update({k: data[k] for k in ("success_rate", "score", "eval_time") if k in data})
            if path.resolve() == manifest:
                payload.update({k: data[k] for k in (
                    "success_nums", "fail_nums", "unstable_nums", "abandoned_layout_ids") if k in data})
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            errors.append(f"{path}: {exc}")
    if len(set(indices.values())) != len(indices):
        errors.append("official detail indices disagree across artifacts")
    payload["details"] = {indices[layout]: detail for layout, detail in details.items()}
    return payload, errors


def _read_official_artifacts(args, paths):
    artifacts, errors = {}, []
    for path in paths:
        try:
            artifacts[path] = path.read_text(encoding="utf-8")
        except OSError as exc:
            errors.append(f"{path}: {exc}")
    payload, invalid = _merge_official_artifacts(args, artifacts)
    return payload, errors + invalid


def _normal_evidence(args: argparse.Namespace, log_text: str,
                     artifacts: Dict[pathlib.Path, str]) -> Dict[str, Any]:
    """The ordinary client proves completion with the final invocation's official log."""
    manifest = _manifest_path(args).resolve()
    root = pathlib.Path(args.robodojo_root).resolve()
    payload, errors = _merge_official_artifacts(args, artifacts)
    counts = final_counts = None
    completed_line = count_line = final_count_line = None
    invocation_matches = True
    malformed_counts = final_malformed_counts = False
    count_pattern = re.compile(r"Success nums: (\d+), Fail nums: (\d+), Unstable nums: (\d+)")
    abandoned_pattern = re.compile(r"^\[PhysX\] broken envs=\[.*?\] -> abandon seeds=(\[[\d, ]*\]);")
    abandoned = set(payload.get("abandoned_layout_ids", []))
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
        physx = abandoned_pattern.match(line)
        if physx and invocation_matches and completed_line is None:
            abandoned.update(json.loads(physx.group(1)))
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
    payload["abandoned_layout_ids"] = sorted(abandoned)
    if completed_line is None:
        errors.append(f"matching official completion missing: {manifest}")
    if final_malformed_counts:
        errors.append("malformed official final counts")
    # A retained resume file is not authoritative evidence of this invocation's unstable count.
    payload.pop("unstable_nums", None)
    error, unstable, physx = _completion_coverage(args, payload, completed_line is not None, final_counts)
    if final_counts is not None:
        payload["unstable_nums"] = final_counts["unstable_nums"]
    if error and completed_line is not None:
        errors.append(error)
    completed = not errors
    return {
        "result": payload, "official_final_counts": final_counts,
        "approved_skipped_layout_ids": unstable if completed else [],
        "approved_physx_abandoned_layout_ids": physx if completed else [],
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


def _keep_resume_progress(args: argparse.Namespace, manifest: pathlib.Path, initial: str) -> None:
    """A full official resume can delete the manifest without writing a new result file."""
    if manifest.exists():
        return
    state = json.loads(initial)
    if not state["details"]:
        return
    result_path = result_dir(args) / "_result.json"
    result, errors = _read_official_artifacts(args, [result_path] if result_path.exists() else [])
    if not errors and any(key not in result["details"] for key in state["details"]):
        robodojo_kit_driver.atomic_json(manifest, state)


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


def _kit_queue_entry(unit_args: argparse.Namespace, index: int) -> Dict[str, Any]:
    """Build the normalized unit payload for a resident Kit request."""
    port = int(unit_args.policy_server_port)
    return robodojo_kit_driver.normalize_unit(
        {
            "task_name": unit_args.task_name,
            "layout_ids": list(unit_args.layout_ids or []),
            "fallback_layout_ids": getattr(unit_args, "layout_fallback_ids", None) or [],
            "layout_plan": str(_layout_plan_path(unit_args)) if getattr(unit_args, "layout_fallback_ids", None) else "",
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
            env["CUDA_VISIBLE_DEVICES"] = str((args.sim_env or {}).get("CUDA_VISIBLE_DEVICES", args.device_id))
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


def _resident_evidence(args, entry):
    """Resident Kit pairs the same artifacts with its correlated completion marker."""
    paths = (_manifest_path(args), result_dir(args) / "_result.json")
    result, invalid = _read_official_artifacts(args, [path for path in paths if path.exists()])
    marked = robodojo_kit_driver.read_marker(entry) is not None
    if marked and args.layout_ids:
        try:
            stored = json.loads(_layout_plan_path(args).read_text(), object_pairs_hook=_normal_json_object)
            if stored != _layout_plan(args):
                raise ValueError("mismatched planned layouts or pool for existing run_id; use a fresh run_id")
        except (OSError, ValueError) as exc:
            invalid.append(f"invalid resident completion plan: {exc}")
    fields = ("success_nums", "fail_nums", "unstable_nums")
    counts = {key: result[key] for key in fields} if marked and all(key in result for key in fields) else None
    if marked and args.layout_ids and counts is None:
        invalid.append("resident completion lacks the authoritative official manifest counters")
    error, unstable, physx = _completion_coverage(args, result, marked, counts)
    return result, invalid, error, unstable, physx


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
        _, invalid, unfinished, _, _ = _resident_evidence(args, entry)
        if invalid:
            raise ValueError("; ".join(invalid))
        if unfinished:
            robodojo_kit_driver.marker_path(entry).unlink(missing_ok=True)
            write_layout_restriction(args)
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
    result, invalid, coverage_error, approved, abandoned = _resident_evidence(args, entry)
    completed = not (rc or invalid or coverage_error)
    if not completed:
        rc = rc or 1
        error = error or "; ".join(invalid + ([coverage_error] if coverage_error else []))
        robodojo_kit_driver.marker_path(entry).unlink(missing_ok=True)
        session.close()
    records = build_records(args, result, rc, time.monotonic() - start,
                            approved_skipped_layout_ids=approved,
                            approved_physx_abandoned_layout_ids=abandoned)
    text = "".join(json.dumps(row) + "\n" for row in records)
    for target in (block, worker):
        (target / "results.jsonl").write_text(text)
    # Keep original manifest for audit/resume even when official main deleted it.
    manifest = _manifest_path(args)
    if manifest.exists():
        shutil.copy2(manifest, block / "official_manifest.json")
    summary = _coverage_summary(args, result, records) | {
        "returncode": rc, "completed": completed, "output_dir": str(block), "error": error}
    for target in (block, worker):
        (target / "robodojo_summary.json").write_text(json.dumps(summary))
    return summary


def run_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    """Evaluate one (task, layout seed) through the official RoboDojo sim client."""
    if getattr(args, "kit_unit_output_dir", ""):
        with ResidentKitSession(pathlib.Path(args.output_dir) / "session") as session:
            return run_resident_unit(args, session)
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
        action_type = "ee" if getattr(args, "action_bridge", "") == "vpp2_ee16" else "joint"
        args.additional_info = f"ckpt_name={pathlib.Path(args.policy_ckpt_path).name or 'loongforge'},action_type={action_type}"

    ensure_plugin(robodojo_root, batch=bool(getattr(args, "eval_batch", False)))
    deploy_cfg_path = output_dir / "xpolicylab_deploy.yml"

    policy_log = output_dir / "xpolicylab_policy_server.log"
    sim_log = output_dir / f"{args.task_name}_seed{args.seed}_official_eval.log"
    policy_proc: Optional[subprocess.Popen] = None
    sim_proc: Optional[subprocess.Popen] = None
    start = time.time()
    returncode = 1
    error = ""
    manifest = initial_resume = None
    try:
        # A reused worker log must not supply completion evidence for a new attempt.
        sim_log.write_text("", encoding="utf-8")
        manifest = write_layout_restriction(args)
        if manifest is not None:
            initial_resume = manifest.read_text(encoding="utf-8")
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
                    if manifest is not None and initial_resume is not None:
                        _keep_resume_progress(args, manifest, initial_resume)
                    returncode = 0 if _normal_result(args, sim_log)["completed"] else 137
                    break
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        returncode = 1
    finally:
        _stop_process_group(sim_proc, grace_sec=5.0)
        _stop_process_group(policy_proc)

    if manifest is not None and initial_resume is not None:
        _keep_resume_progress(args, manifest, initial_resume)
    source = result_dir(args)
    artifacts = _collect_artifacts(args, source)
    evidence = _normal_result(args, sim_log)
    completed = int(returncode) == 0 and evidence["completed"]
    if not completed:
        returncode = returncode or 1
        error = error or evidence["error"] or f"official client exited {returncode}"
        with sim_log.open("a", encoding="utf-8") as handle:
            handle.write(f"\n[loongforge runner] incomplete: {error}\n")
    result = evidence["result"]
    records = build_records(args, result, returncode, time.time() - start,
                            approved_skipped_layout_ids=evidence["approved_skipped_layout_ids"] if completed else [],
                            approved_physx_abandoned_layout_ids=(
                                evidence["approved_physx_abandoned_layout_ids"] if completed else []))
    # Each attempt replaces worker output; the coordinator unions stable identities
    # across workers/repair units. Never append stale coverage from a previous attempt.
    (output_dir / "results.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    evaluated = [record for record in records if not record.get("skipped")]
    if evaluated:
        write_summary_csv(output_dir / "summary.csv", evaluated)
        write_suite_summary_csv(output_dir / "suite_summary.csv", evaluated)
    summary = _coverage_summary(args, result, records) | {
        "returncode": int(returncode),
        "completed": completed,
        "error": error,
        "official_final_counts": evidence["official_final_counts"],
        "completion_evidence": {k: evidence[k] for k in ("manifest_path", "completion_line", "count_line")},
        "success_rate": result.get("success_rate"),
        "score": result.get("score"),
        "output_dir": str(output_dir),
        "artifacts": {k: v for k, v in artifacts.items() if k != "videos"},
        "n_videos": len(artifacts.get("videos", [])),
    }
    (output_dir / "robodojo_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
