# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Coordinator: one command drives a G-server x N-sim evaluation with dynamic dispatch.

A config is *coordinated* when it carries ``coordinator`` / ``servers`` / ``pools``
sections; ``run.py`` dispatches such configs here. The coordinator:

1. starts one policy server per GPU (from ``servers[0].gpus``),
2. asks the benchmark family's planner (``planning.py``) for the shards,
3. runs a **bounded pool** of ``len(server_gpus) * pool.n_sims_per_server``
   concurrent unit processes, pulling the next shard from a global queue as one
   finishes -- so a fast slot picks up the next unit instead of idling (this is
   what flattens the long tail; a static one-shard-per-slot launch does not),
   pinning each worker's CUDA device for GPU simulators (``co_locate`` or
   ``separate``; see ``pools.gpu_sim``), and
4. aggregates the per-unit results and checks coverage.

Each unit is an ordinary ``orchestrator.run`` subprocess pointed at a shared
server via ``server.external_url``. Failed units are retried once, and shards
that come up short are re-run (up to ``MAX_REPAIR_ROUNDS``) instead of aborting.
"""

from __future__ import annotations

import copy
import hashlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from loongforge.embodied.eval.orchestrator.config import (
    apply_config,
    normalise_external_urls,
    parse_external_url,
)
from loongforge.embodied.eval.orchestrator.server_manager import (
    build_argparser as build_server_argparser,
    start_server,
    wait_healthz,
)
from loongforge.embodied.eval.orchestrator.planning import (
    Shard,
    benchmark_family,
    kit_group_units,
    plan_shards,
    shard_kit_units,
)
from loongforge.embodied.eval.transport.client import PolicyClient
from loongforge.embodied.eval.orchestrator.validation import (
    format_report,
    read_records_by_unit,
    short_shards,
    validate,
)

PORT_STRIDE = 20
DEFAULT_PORT_BASE = 6000  # outside the kernel ephemeral range (10000-61000), see docs §4
GPU_SIM_FAMILIES = {"robotwin", "simplerenv", "maniskill", "robodojo", "robolab"}
PLACEMENT_MODES = {"co_locate", "separate"}
UNITS_PER_SLOT = 4  # shards per worker slot: slack so fast slots can steal work
DEFAULT_MAX_RETRIES = 2  # episode-level infra retries (episode_error / timeouts) per unit
MAX_REPAIR_ROUNDS = 3  # auto re-dispatch rounds for episodes the plan asked for but that never ran
WATCHDOG_INTERVAL_SEC = 15.0  # how often the coordinator checks its servers are alive
WATCHDOG_RESTART_TIMEOUT_SEC = 600.0  # cap on waiting for a restarted server to get healthy
WATCHDOG_PROBE_INTERVAL_SEC = 60.0  # how often a live server is probed with a real ping
WATCHDOG_UNHEALTHY_LIMIT = 2  # consecutive failed probes before a hung server is restarted
MAX_SERVER_RESTARTS = 3  # a server that keeps dying is not worth restarting forever
PROBE_CONNECT_TIMEOUT_SEC = 3.0  # the probe must never stall the watchdog for long
PROBE_PING_TIMEOUT_SEC = 15.0  # a ping only waits behind ~N queued inferences (~1s at N=16)
# PolicyClient pops these while connecting (a proxy breaks a local websocket); the
# probe runs inside the coordinator, so put them back afterwards.
_PROXY_ENV_KEYS = ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")
UNIT_TIMEOUT_SLACK_SEC = 300  # head-room over the episode budget before a unit is killed
POLICY_TIMEOUT_SAFETY = 2.0  # queue wait is (N-1) x service; keep 2x head-room
MAX_ATTEMPTS = 2  # a failed unit is re-queued once before it is reported as failed
# A unit that runs out of replacement candidates exits with this code (see
# ``robotwin_runner.EXIT_GAVE_UP``). Re-launching it cannot help: the candidate
# list is a pure function of the shard's offset, so a fresh process walks the
# same seeds and fails the same way. Report it and let the repair round pick it
# up instead of burning a second launch.
GAVE_UP_RETURNCODE = 3


def _server_env(index: int, gpu: int) -> Dict[str, str]:
    """Env overrides for one server: its GPU, plus a per-server timing sink.

    Calibration enables server timing for the whole coordinator; without the
    suffix every server would write the same file and clobber the counters.
    """
    env = {"CUDA_VISIBLE_DEVICES": str(gpu)}
    timing_base = os.environ.get("LOONGFORGE_EVAL_TIMING_PATH")
    if timing_base:
        env["LOONGFORGE_EVAL_TIMING_PATH"] = f"{timing_base}.server{index}"
    return env


def _external_urls(config: Dict[str, Any]) -> List[str]:
    """Return the resident policy server URLs, or ``[]`` when we own the servers.

    In this mode the coordinator never starts, watches or terminates a server:
    the service outlives every calibration point that connects to it.
    """
    return normalise_external_urls(config)


def _shard_config(
    config: Dict[str, Any],
    shard: Shard,
    external_url: str,
    output_dir: str,
    gpu: int | None = None,
    pin_gpu: bool = False,
    worker_index: int | None = None,
) -> Dict[str, Any]:
    """Build one unit's config: a copy of the base, minus coordinator, plus this shard's patch.

    Benchmark-agnostic -- the planner already expressed the slice as config overrides.
    ``pin_gpu`` injects the worker's CUDA device for GPU simulators; without it a
    SAPIEN-based benchmark silently lands every worker on GPU 0.
    ``worker_index`` makes ``run.ckpt_setting`` unique: RoboTwin names its official
    result directory by ``(ckpt_setting, second)``, so concurrent workers would
    otherwise overwrite each other's ``_result.txt``.
    """
    shard_cfg = copy.deepcopy(config)
    for key in ("coordinator", "servers", "pools"):
        shard_cfg.pop(key, None)
    for section, values in (shard.get("overrides") or {}).items():
        shard_cfg.setdefault(section, {}).update(values)
    benchmark = shard_cfg.setdefault("benchmark", {})
    for key in ("suites", "suite_overrides"):  # coordinator-only keys
        benchmark.pop(key, None)
    run_cfg = shard_cfg.setdefault("run", {})
    run_cfg["output_dir"] = output_dir
    run_cfg["timestamped_output"] = False  # deterministic path so the coordinator can aggregate
    if worker_index is not None:
        base_setting = str(run_cfg.get("ckpt_setting") or "unit")
        run_cfg["ckpt_setting"] = f"{base_setting}_w{worker_index}"
    if str(benchmark.get("name") or "").lower() == "robodojo" and kit_group_units(shard_cfg) > 1:
        identity = {
            "original_shard_id": shard.get("original_id") or shard["id"],
            "task": benchmark.get("task_name"),
            "seed": int(benchmark.get("seed") or 0),
            "env": benchmark.get("env_cfg_type") or "arx_x5",
            "layouts": sorted(set(benchmark.get("layout_ids") or [])),
            "eval_num": int(benchmark.get("eval_num") or shard.get("expected") or 0),
        }
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
        run_cfg["kit_unit_run_id"] = f"{run_cfg.get('run_id') or 'lf_robodojo'}_{digest}"
        run_cfg["kit_unit_output_dir"] = str(Path(output_dir).parent / "kit_units" / f"unit_{digest}")
        benchmark["original_unit_id"] = identity["original_shard_id"]
    elif worker_index is not None and benchmark_family(shard_cfg) == "robodojo":
        # ROBODOJO_RUN_ID names the official result and resume files: one per unit.
        run_cfg["run_id"] = f"{run_cfg.get('run_id') or 'lf_robodojo'}_w{worker_index}"
    if pin_gpu and gpu is not None:
        run_cfg["cuda_visible_devices"] = str(gpu)
    # Retry infra-level episode failures (episode_error / timeouts / server_unreachable) by
    # default: a transient sim<->server disconnect must not be scored as a model failure.
    # Model failures (not_successful_within_max_steps) are never retried.
    run_cfg.setdefault("max_retries", DEFAULT_MAX_RETRIES)
    server_cfg = shard_cfg.setdefault("server", {})
    server_cfg["external_url"] = external_url
    if external_url:
        # Some runners (e.g. RoboTwin) build their client from server.host/server.port
        # and ignore external_url, so derive both from the URL the coordinator assigned.
        parsed = urlparse(external_url)
        if parsed.hostname:
            server_cfg["host"] = parsed.hostname
        if parsed.port:
            server_cfg["port"] = parsed.port
    # external_url=None means "no policy server" (offline expert-check scan):
    # the worker never builds a client, so host/port stay untouched -- and the
    # unit must not start one either (a scan needs no model at all).
    if not external_url and (shard_cfg.get("benchmark") or {}).get("offline_expert_check_scan"):
        server_cfg["disabled"] = True
    return shard_cfg


def _aggregate(output_dir: Path, n_units: int) -> Dict[str, Any]:
    """Merge worker_*/results.jsonl into one deduped summary."""
    seen: Dict[str, bool] = {}
    for i in range(n_units):
        path = output_dir / f"worker_{i}" / "results.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "episode_id" in record and not record.get("skipped"):
                # ``skipped``: a layout the official client dropped as unstable (RoboDojo
                # units); it counts for coverage, not for the success rate.
                seen[str(record["episode_id"])] = bool(record.get("success"))
    total = len(seen)
    successes = sum(seen.values())
    return {"n_episodes": total, "successes": successes, "success_rate": (successes / total) if total else None}


def _warn_policy_timeout(config: Dict[str, Any], n_per_server: int) -> None:
    """Warn when the per-call timeout is below the queue-wait floor.

    A server serialises requests, so the last of N sims waits about ``(N-1) * t_service``
    per step. If ``timeouts.policy_call_ms`` is below ``N * service_ms * safety`` the
    units hit spurious ``policy_timeout`` failures that look like model failures.
    ``timeouts.service_ms`` is the mean per-request service time from the calibration
    report (``service_mean_ms``); without it the check is skipped.
    """
    timeouts = config.get("timeouts") or {}
    service_ms = timeouts.get("service_ms")
    timeout_ms = timeouts.get("policy_call_ms")
    if not service_ms or not timeout_ms:
        return
    floor_ms = n_per_server * float(service_ms) * POLICY_TIMEOUT_SAFETY
    if float(timeout_ms) < floor_ms:
        print(
            f"[coordinator] WARNING: timeouts.policy_call_ms={timeout_ms}ms is below the queue-wait floor "
            f"{floor_ms:.0f}ms (N={n_per_server} x service={service_ms}ms x {POLICY_TIMEOUT_SAFETY}) -- "
            "units will hit spurious policy_timeout failures; raise it",
            file=sys.stderr,
            flush=True,
        )


def _resolve_pool(config: Dict[str, Any]) -> tuple[str, Dict[str, Any], bool]:
    """Return (pool_name, pool_config, is_gpu_sim) for this benchmark family.

    A pool written under the other family's key is invisible to the lookup below,
    so say so instead of letting it fall through to ``N=1``: a LIBERO config
    copied from a RoboTwin template (``pools.gpu_sim``) then just runs slow.
    """
    pools = config.get("pools") or {}
    is_gpu_sim = benchmark_family(config) in GPU_SIM_FAMILIES
    name, other = ("gpu_sim", "cpu_sim") if is_gpu_sim else ("cpu_sim", "gpu_sim")
    pool = pools.get(name) or {}
    if not pool and pools.get(other):
        print(
            f"[coordinator] pools.{other} is set but this benchmark family reads pools.{name}; "
            f"ignoring pools.{other} (N falls back to coordinator.n_workers or 1)",
            flush=True,
        )
    return name, pool, is_gpu_sim


def _resolve_placement(config: Dict[str, Any]) -> tuple[List[int], int, List[int], str, bool]:
    """Resolve (server_gpus, n_sims_per_server, sim_gpus, placement, is_gpu_sim).

    Backwards compatible: without a pool section the worker count falls back to
    ``coordinator.n_workers`` and sims are co-located with their server.
    """
    servers = config.get("servers") or []
    coordinator = config.get("coordinator") or {}
    server_gpus = (servers[0].get("gpus") if servers else None) or coordinator.get("gpus") or [0]
    server_gpus = [int(g) for g in server_gpus]

    pools = config.get("pools") or {}
    _pool_name, pool, is_gpu_sim = _resolve_pool(config)
    n_per_server = (
        pool.get("n_sims_per_server")
        or (pools.get("cpu_sim") or {}).get("n_sims_per_server")
        or coordinator.get("n_workers")
        or 1
    )
    n_per_server = max(1, int(n_per_server))

    mode = str(pool.get("placement") or config.get("placement") or "co_locate")
    if mode not in PLACEMENT_MODES:
        raise ValueError(f"placement must be one of {sorted(PLACEMENT_MODES)}, got {mode!r}")

    if mode == "co_locate" or not is_gpu_sim:
        sim_gpus = list(server_gpus)
    else:
        sim_gpus = [int(g) for g in (pool.get("sim_gpus") or config.get("sim_gpus") or [])]
        if not sim_gpus:
            raise ValueError("placement='separate' requires pools.gpu_sim.sim_gpus (the GPUs that host sims)")
        overlap = sorted(set(sim_gpus) & set(server_gpus))
        if overlap:
            raise ValueError(f"placement='separate' but these GPUs host both a server and sims: {overlap}")
    return server_gpus, n_per_server, sim_gpus, mode, is_gpu_sim


def _build_slots(
    server_gpus: List[int], n_per_server: int, sim_gpus: List[int], mode: str, urls: List[str]
) -> List[tuple[str, int]]:
    """One (server_url, sim_gpu) pair per worker slot.

    ``co_locate`` pins a server's workers to that server's GPU; ``separate``
    spreads all workers over ``sim_gpus`` while keeping the server URLs paired
    round-robin.

    Slots are laid out **sim-layer major** (one slot per GPU, then the next
    layer) rather than grouped by GPU. ``_run_batch`` pops free slots from the
    end of the list, so this ordering makes the first ``len(urls)`` dispatches
    land on distinct GPUs: a job with fewer units than slots still spreads
    across every card instead of packing onto the highest-numbered ones. For a
    full load (units >= slots) the slot *set* is unchanged, so throughput is
    identical.
    """
    slots: List[tuple[str, int]] = []
    for layer in range(n_per_server):
        for index, url in enumerate(urls):
            gpu = server_gpus[index] if mode == "co_locate" else sim_gpus[(layer * len(urls) + index) % len(sim_gpus)]
            slots.append((url, gpu))
    return slots


def _validate_gpu_resources(
    config: Dict[str, Any], n_per_server: int, is_gpu_sim: bool, placement: str = "co_locate"
) -> None:
    """Fail fast when the requested sim count cannot fit next to the model.

    Only runs when the config provides the hardware facts; the numbers come
    from the calibration report (``resources.gpu_sim``). With ``separate``
    placement the sims and the model live on different cards, so the model is
    checked against ``server_vram_total_mb`` on its own instead of being added
    to every sim card's budget.
    """
    if not is_gpu_sim:
        return
    resources = (config.get("resources") or {}).get("gpu_sim") or {}
    vram_total = resources.get("vram_total_mb")
    vram_per_sim = resources.get("vram_per_sim_mb")
    vram_model = resources.get("vram_model_mb")
    if vram_model is None and resources.get("vram_model_gb") is not None:
        vram_model = float(resources["vram_model_gb"]) * 1024
    if not (vram_total and vram_per_sim):
        return
    need = n_per_server * float(vram_per_sim)
    separate = placement == "separate"
    if not separate and vram_model is not None:
        need += float(vram_model)
    if need > float(vram_total):
        raise ValueError(
            f"GPU-sim placement needs {need:.0f} MiB per sim card "
            f"(N={n_per_server} x {vram_per_sim} MiB"
            f"{'' if separate else f' + model {vram_model:.0f} MiB'}) "
            f"but resources.gpu_sim.vram_total_mb is {vram_total}"
        )
    server_total = resources.get("server_vram_total_mb")
    if separate and vram_model is not None and server_total and float(vram_model) > float(server_total):
        raise ValueError(
            f"the resident model needs {float(vram_model):.0f} MiB but "
            f"resources.gpu_sim.server_vram_total_mb is {server_total}"
        )



def _assert_ports_free(ports: List[int]) -> None:
    """Fail fast when a service or health port is already taken.

    Binding is the only reliable test: a killed server can leave its socket
    behind with no visible owner (the listener then shows up as ``*:PORT`` in
    ``ss`` but no pid), and the run would otherwise spend the whole server
    startup budget before reporting "Policy server exited before healthy: 1".
    ``SO_REUSEADDR`` is kept so TIME_WAIT sockets do not count as conflicts.
    """
    conflicts: List[int] = []
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                # Bind every interface: the policy server listens on 0.0.0.0 even
                # when server.host is 127.0.0.1.
                sock.bind(("", int(port)))
            except OSError:
                conflicts.append(int(port))
    if conflicts:
        raise SystemExit(
            f"these ports are already in use: {conflicts} (first requested {ports[0]}); "
            "stop the process holding them or raise LOONFORGE_COORD_PORT_BASE"
        )


def _launch_unit(
    config: Dict[str, Any],
    shard: tuple,
    index: int,
    external_url: str,
    output_dir: Path,
    tmp: Path,
    gpu: int | None = None,
    pin_gpu: bool = False,
    sim_gpu: int | None = None,
) -> subprocess.Popen:
    """Launch one unit as an ``orchestrator.run`` subprocess pointed at its server."""
    shard_cfg = _shard_config(
        config, shard, external_url, str(output_dir / f"worker_{index}"),
        gpu=gpu, pin_gpu=pin_gpu, worker_index=index,
    )
    cfg_path = tmp / f"unit_{index}.json"
    cfg_path.write_text(json.dumps(shard_cfg), encoding="utf-8")
    # Resume runs refuse a missing output_dir (typo protection). A resumed plan can
    # assign a new worker index, so create the directory before the unit starts.
    (output_dir / f"worker_{index}").mkdir(parents=True, exist_ok=True)
    log = open(output_dir / f"worker_{index}.log", "a", buffering=1)
    env = dict(os.environ)
    if sim_gpu is not None:
        # CPU-sim families render with MuJoCo/EGL (LIBERO) on a GPU the policy
        # server does not own; without a pin every worker lands on device 0.
        env["CUDA_VISIBLE_DEVICES"] = str(sim_gpu)
        env["MUJOCO_EGL_DEVICE_ID"] = str(sim_gpu)
    if env.get("LOONGFORGE_EVAL_TIMING", "").strip().lower() in {"1", "true", "yes", "on"}:
        # One client-timing file per unit: the unit is short-lived, so its
        # samples can be merged into exact per-point percentiles afterwards.
        # The server-side path must not be reused -- it is cumulative and shared.
        env["LOONGFORGE_EVAL_TIMING_PATH"] = str(output_dir / f"worker_{index}" / "client_timing.json")
        env.setdefault("LOONGFORGE_EVAL_TIMING_FLUSH_EVERY", "1")
    return subprocess.Popen(
        [sys.executable, "-m", "loongforge.embodied.eval.orchestrator.run", "--config", str(cfg_path)],
        stdout=log,
        stderr=subprocess.STDOUT,
        # Own session/process group: the unit wrapper spawns the benchmark
        # subprocess, so killing only the wrapper (what a plain ``proc.kill()``
        # does) leaves the sim running for ever. ``_kill_tree`` signals the group.
        start_new_session=True,
        env=env,
    )


def _repair_shards(
    shard: Dict[str, Any],
    chunk: int,
    slots: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """Split a short shard into ``chunk``-episode units for the repair rounds.

    A repair round runs when most slots are idle, so re-dispatching the whole
    shard makes the tail as long as one unit no matter how many slots are free.
    Cutting it up lets the survivors run side by side; episodes that did run are
    re-run too, but they are deduped by ``episode_id`` and cost far less than a
    serial tail. The shard id is kept on purpose: ``short_shards`` unions the
    records of every unit that carries it.

    ``slots`` limits the round to the slots that produced nothing (see
    ``_missing_slots``); each becomes a one-episode unit tagged with
    ``repair_slot`` so the next round can tell the slots apart. Without it the
    whole shard is re-split, which is the safe over-approximation used for
    benchmarks whose slot ids cannot be recovered from the records.
    """
    count = int(shard.get("expected") or 0)
    patch = ((shard.get("overrides") or {}).get("benchmark") or {})
    if "kit_units" in patch:                        # RoboDojo Kit group
        # Several units in one sim process: re-run the group whole. Each unit keeps its own
        # run_id and resume manifest, so the re-run resumes instead of repeating, and
        # splitting the group here would need a new sim process per member anyway.
        return [shard]
    if "layout_ids" in patch:                       # RoboDojo: explicit layout ids
        return _repair_robodojo_shards(shard, chunk, slots)
    if "offline_expert_check_offset" in patch:      # RoboTwin consume: cache index
        offset_key, count_key = "offline_expert_check_offset", "test_num"
    elif "episode_offset" in patch:                 # LIBERO episode shard
        offset_key, count_key = "episode_offset", "episodes_per_task"
    elif "start_seed" in patch:                     # RoboTwin without a cache
        offset_key, count_key = "start_seed", "test_num"
    else:
        return [shard]
    if slots:
        out: List[Dict[str, Any]] = []
        for slot in slots:
            sub = copy.deepcopy(shard)
            b = sub["overrides"]["benchmark"]
            b[offset_key] = int(b[offset_key]) + int(slot)
            if count_key in b:
                b[count_key] = 1
            b["repair_slot"] = int(slot)
            sub["expected"] = 1
            out.append(sub)
        return out
    if chunk <= 0 or count <= chunk:
        return [shard]
    out = []
    for start in range(0, count, chunk):
        take = min(chunk, count - start)
        sub = copy.deepcopy(shard)
        b = sub["overrides"]["benchmark"]
        b[offset_key] = int(b[offset_key]) + start
        if count_key in b:
            b[count_key] = take
        sub["expected"] = take
        out.append(sub)
    return out


def _repair_robodojo_shards(
    shard: Dict[str, Any],
    chunk: int,
    slots: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """Split a short RoboDojo unit by layout id, not by an offset + count.

    A RoboDojo unit names its layouts (``layout_ids``) and the index of its first episode in
    the task (``episode_offset``); shifting the offset the way the other benchmarks do would
    re-run a different layout. ``slots`` are positions in ``layout_ids``, so each becomes a
    one-layout unit that evaluates exactly the episode the records are missing.
    """
    ids = [int(i) for i in (((shard.get("overrides") or {}).get("benchmark") or {})["layout_ids"])]
    offset = int((((shard.get("overrides") or {}).get("benchmark") or {})).get("episode_offset") or 0)
    if slots:
        positions = [[slot] for slot in slots if 0 <= int(slot) < len(ids)]
    elif chunk > 0 and len(ids) > chunk:
        positions = [list(range(start, min(start + chunk, len(ids)))) for start in range(0, len(ids), chunk)]
    else:
        return [shard]
    out: List[Dict[str, Any]] = []
    for group in positions:
        sub = copy.deepcopy(shard)
        benchmark = sub["overrides"]["benchmark"]
        benchmark["layout_ids"] = [ids[position] for position in group]
        benchmark["episode_offset"] = offset + group[0]
        benchmark["eval_num"] = len(group)
        if slots:
            benchmark["repair_slot"] = int(group[0])
        sub["expected"] = len(group)
        out.append(sub)
    return out


def _attempt_key(shard: Dict[str, Any]) -> Tuple[Any, str, int]:
    """Identify one unit slot across launches, so retries can advance the salt.

    Units that re-run the same slot must not retry the same replacement seeds;
    the counter is keyed by the shard id *and* the unit's own offset, so a main
    unit and its one-episode repair units keep separate histories.
    """
    patch = ((shard.get("overrides") or {}).get("benchmark") or {})
    for key in ("offline_expert_check_offset", "episode_offset", "start_seed"):
        if key in patch:
            return (shard.get("id"), key, int(patch[key]))
    return (shard.get("id"), "", 0)


def _missing_slots(
    shard_id: str,
    expected: int,
    launched_shards: List[Dict[str, Any]],
    records_by_unit: List[List[Dict[str, Any]]],
) -> Optional[List[int]]:
    """Slots a short shard still owes, or None when they cannot be recovered.

    ``episode_idx`` is the slot inside its unit, so a main-phase unit says which
    slots ran; repair units carry ``repair_slot`` because their records use
    their own one-episode numbering. Only RoboTwin's consume mode is covered --
    its slot ids are cache indices. Elsewhere the caller falls back to
    re-splitting the whole shard, which is always safe (the overlap is deduped
    by ``episode_id``).

    A unit that only *repeated* an episode another slot already produced does
    not cover its slot: the duplicate is deduped and the shard stays short.
    Main units claim their ids first, then repair units claim what is left.
    """
    main_slots: Dict[int, set] = {}
    repairs: List[tuple[int, set]] = []
    derived = False
    for shard, records in zip(launched_shards, records_by_unit):
        if shard.get("id") != shard_id:
            continue
        patch = (shard.get("overrides") or {}).get("benchmark") or {}
        ids = {str(r["episode_id"]) for r in records if r.get("episode_id") is not None}
        if "repair_slot" in patch:
            derived = True
            repairs.append((int(patch["repair_slot"]), ids))
            continue
        if "layout_ids" in patch:
            # A RoboDojo unit numbers its episodes from episode_offset, so the slot is the
            # position inside the unit. A layout recorded as skipped (unstable scene) covers
            # its slot: re-running it would fail the same check again.
            derived = True
            unit_offset = int(patch.get("episode_offset") or 0)
            for record in records:
                idx = record.get("episode_idx")
                episode_id = record.get("episode_id")
                if idx is not None and episode_id is not None:
                    main_slots.setdefault(int(idx) - unit_offset, set()).add(str(episode_id))
            continue
        if "offline_expert_check_offset" not in patch:
            return None
        derived = True
        for record in records:
            idx = record.get("episode_idx")
            episode_id = record.get("episode_id")
            if idx is not None and episode_id is not None:
                main_slots.setdefault(int(idx), set()).add(str(episode_id))
    if not derived:
        return None
    claimed: Dict[str, int] = {}
    covered = set()
    for slot, ids in main_slots.items():
        for episode_id in ids:
            claimed.setdefault(episode_id, slot)
        if ids:
            covered.add(slot)
    for slot, ids in repairs:
        fresh = {episode_id for episode_id in ids if episode_id not in claimed}
        if fresh:
            covered.add(slot)
            for episode_id in fresh:
                claimed[episode_id] = slot
    return sorted(set(range(int(expected))) - covered) or None


def _unit_timeout_sec(config: Dict[str, Any], shards: List[tuple]) -> float:
    """Wall-clock budget for one unit.

    A unit runs ``episodes_per_task`` episodes of one task, so its budget is that
    many ``per_episode_sec`` timeouts plus connection setup and slack. This is a
    backstop against a unit that hangs in native code (where the runner's SIGALRM
    cannot fire) -- without it ``_await_slot`` would block forever. Override with
    ``run.unit_timeout_sec``.
    """
    explicit = float((config.get("run") or {}).get("unit_timeout_sec") or 0)
    if explicit > 0:
        return explicit
    per_episode = float((config.get("timeouts") or {}).get("per_episode_sec") or 1800)
    connect = float((config.get("server") or {}).get("connect_timeout_sec") or 60)
    max_episodes = max((int(shard["expected"]) for shard in shards), default=1)
    return max_episodes * per_episode + connect + UNIT_TIMEOUT_SLACK_SEC


def _await_slot(
    pool: Dict[subprocess.Popen, tuple],
    started_at: Dict[int, float],
    timeout_sec: float,
    max_wait_sec: Optional[float] = None,
) -> Tuple[Optional[subprocess.Popen], bool]:
    """Block until a unit finishes or blows its wall-clock budget.

    Returns ``(proc, timed_out)``; a timed-out unit is killed here so its slot frees
    and it goes through the usual retry/repair path. With ``max_wait_sec`` it gives up
    after that long and returns ``(None, False)``, so a caller that is only waiting for
    a launch window (``launch_stagger_sec``) can dispatch instead.

    The kill goes through ``_terminate`` (SIGTERM first, then SIGKILL) rather than
    ``_kill_tree`` so the unit process can run its ``finally`` teardown: a runner
    that writes temporary files gets a chance to clean up, and one that restores a
    shared file gets a chance to restore it. A SIGKILL here would leave whatever it
    was writing half-finished, permanently.
    """
    give_up = time.time() + max_wait_sec if max_wait_sec is not None else None
    while True:
        if give_up is not None and time.time() >= give_up:
            return None, False
        for proc in list(pool):
            if proc.poll() is not None:
                return proc, False
        if timeout_sec > 0:
            now = time.time()
            for proc, (_, index) in list(pool.items()):
                if now - started_at[index] > timeout_sec:
                    print(f"[coordinator] unit {index} exceeded {timeout_sec:.0f}s; killing it", flush=True)
                    _terminate(proc)
                    return proc, True
        time.sleep(1)


def _kill_tree(proc: subprocess.Popen, timeout: float = 30) -> None:
    """Kill a unit and everything it spawned.

    A unit is ``orchestrator.run`` wrapping the benchmark subprocess, so killing
    the wrapper alone leaves the sim (a grandchild) alive -- observed as sims
    still burning a core 11 h after the run had exited. Units are launched with
    ``start_new_session=True``, which makes the whole tree one process group we
    can signal at once.
    """
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        proc.kill()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pass


def _terminate(proc: subprocess.Popen, timeout: float = 30) -> None:
    """Terminate a process group, escalating to SIGKILL if it does not exit."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)


def _publish_idle_exit(config: Dict[str, Any], output_dir: Path) -> None:
    """Tell a resident group that this run finished every unit it planned.

    Reached only after the dispatch loop drained the global queue, the repair
    rounds closed the coverage gaps and no unit is still in flight -- the same
    condition the non-resident path uses to tear its own servers down. The
    services count these markers and retire together once ``idle_exit.runs`` of
    them exist, so a single idle service never takes the group down mid-sweep.
    Only a resident pool has services to retire, so nothing is published when
    the coordinator owns its servers.
    """
    spec = (config.get("server") or {}).get("idle_exit") or {}
    runs = int(spec.get("runs") or 0)
    if not runs or not _external_urls(config):
        return
    directory = Path(str(spec.get("dir") or "/tmp/loongforge_idle")) / str(spec.get("group") or "")
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / f"run_{hashlib.sha1(str(output_dir).encode('utf-8')).hexdigest()[:12]}.done"
    marker.write_text(json.dumps({"output_dir": str(output_dir)}), encoding="utf-8")
    print(f"[coordinator] idle-exit: published {marker}", flush=True)


def _install_sigterm_cleanup() -> Optional[Callable]:
    """Make SIGTERM raise SystemExit so ``run``'s ``finally`` teardown executes.

    The default disposition kills the process outright, skipping ``finally`` --
    which is how a ``kill`` of the coordinator once left eight policy servers
    and a live sim behind. Returns the previous handler so the caller can
    restore it, or ``None`` when the handler could not be installed (not the
    main thread).
    """
    if threading.current_thread() is not threading.main_thread():
        return None

    def _handler(signum, frame):  # noqa: ANN001 - signal handler signature
        raise SystemExit(128 + signum)

    try:
        return signal.signal(signal.SIGTERM, _handler)
    except (ValueError, OSError):
        return None


class _ServerWatchdog(threading.Thread):
    """Restart a policy server that has died, in place (same port).

    Units connect through ``server.external_url``, so they cannot restart the
    server they depend on -- only its owner (the coordinator) can. Restarting on
    the *same* port keeps every unit's URL valid, so in-flight units just
    reconnect on their next retry.
    """

    def __init__(
        self,
        servers: List[tuple],
        gpus: List[int],
        interval_sec: float = WATCHDOG_INTERVAL_SEC,
        probe_interval_sec: float = WATCHDOG_PROBE_INTERVAL_SEC,
        ping_timeout_sec: float = PROBE_PING_TIMEOUT_SEC,
    ) -> None:
        super().__init__(daemon=True, name="server-watchdog")
        self._servers = servers  # list of (proc, args); replaced in place on restart
        self._gpus = gpus
        self._interval = interval_sec
        self._probe_interval = probe_interval_sec
        # A ping queues behind the inferences already in flight, so the budget has
        # to grow with N; the default is the historical constant.
        self._ping_timeout_sec = float(ping_timeout_sec or PROBE_PING_TIMEOUT_SEC)
        self._stop_event = threading.Event()  # NB: not ``_stop`` -- Thread reserves that name
        self._unhealthy: Dict[int, int] = {}
        self._last_probe: Dict[int, float] = {}
        self._restart_attempts: Dict[int, int] = {}
        self.given_up: set = set()
        self.restarts = 0

    def stop(self) -> None:
        """Run stop."""
        self._stop_event.set()

    def run(self) -> None:
        """Poll each server: restart a dead process, and a live-but-hung one."""
        while not self._stop_event.wait(self._interval):
            now = time.time()
            for index, (proc, args) in enumerate(self._servers):
                if proc.poll() is not None:
                    self._unhealthy[index] = 0
                    self._restart(index)
                    continue
                # A live process is not necessarily a *serving* one: the healthz endpoint
                # is a separate thread, so it stays green even if the policy loop is
                # wedged. Only a real request proves liveness.
                if now - self._last_probe.get(index, 0.0) < self._probe_interval:
                    continue
                self._last_probe[index] = now
                if self._alive(args):
                    self._unhealthy[index] = 0
                    continue
                self._unhealthy[index] = self._unhealthy.get(index, 0) + 1
                if self._unhealthy[index] >= WATCHDOG_UNHEALTHY_LIMIT:
                    self._unhealthy[index] = 0
                    self._restart(index)

    def _alive(self, args: Any) -> bool:
        """A bounded ping round-trip against a live server."""
        saved = {key: os.environ[key] for key in _PROXY_ENV_KEYS if key in os.environ}
        client = None
        try:
            client = PolicyClient(host=args.host, port=args.port, timeout=PROBE_CONNECT_TIMEOUT_SEC)
            client.ping(timeout=self._ping_timeout_sec)
            return True
        except Exception:
            return False
        finally:
            os.environ.update(saved)  # PolicyClient pops these; restore them
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

    def _restart(self, index: int) -> None:
        """Run _restart."""
        if self._stop_event.is_set() or index in self.given_up:
            return
        self._restart_attempts[index] = self._restart_attempts.get(index, 0) + 1
        if self._restart_attempts[index] > MAX_SERVER_RESTARTS:
            # A server that cannot come back (bad GPU, CUDA OOM, broken ckpt) is not
            # worth reloading forever -- stop, say so, and let the run report it.
            self.given_up.add(index)
            print(
                f"[watchdog] server {index} failed to come back {MAX_SERVER_RESTARTS} times; giving up "
                "-- this run needs a human",
                file=sys.stderr,
                flush=True,
            )
            return
        old_proc, args = self._servers[index]
        if old_proc.poll() is None:
            # Hung, not dead: it still holds the port, so it has to go before we can
            # rebind -- otherwise every restart fails with "address already in use".
            print(f"[watchdog] server {index} is hung; terminating it before restart", flush=True)
            _terminate(old_proc)
        print(f"[watchdog] server {index} died; restarting on port {args.port}", flush=True)
        try:
            proc = start_server(args, _server_env(index, self._gpus[index]))
            wait_healthz(
                f"http://{args.host}:{args.health_port}/healthz",
                min(args.server_start_timeout_sec, WATCHDOG_RESTART_TIMEOUT_SEC),
                proc,
            )
        except Exception as exc:  # a failed restart is retried on the next tick
            print(f"[watchdog] restart of server {index} failed: {exc}", flush=True)
            return
        if self._stop_event.is_set():
            # We were shut down while this restart was in flight: the run's cleanup
            # has already terminated the old servers, so terminate this one too
            # rather than leaking a process that would hold a GPU.
            _terminate(proc)
            return
        self._servers[index] = (proc, args)
        self.restarts += 1
        print(f"[watchdog] server {index} back up (pid={proc.pid})", flush=True)


def _robodojo_completion(output_dir: Path, index: int) -> Optional[bool]:
    """Only an existing mapping with a boolean completed field changes the contract."""
    path = output_dir / f"worker_{index}" / "robodojo_summary.json"
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(summary, dict) and type(summary.get("completed")) is bool:
        return summary["completed"]
    return None


def _unit_completed(output_dir: Path, index: int, expected: int) -> bool:
    """True when a unit already wrote the episodes the plan asked for.

    Some official evaluators exit non-zero for a *model* failure (e.g. RoboTwin
    prints ``Fail!``) even though every episode ran and was recorded. Re-running
    such a unit wastes a full episode budget and produces duplicate records.
    """
    if _robodojo_completion(output_dir, index) is False:
        return False
    path = output_dir / f"worker_{index}" / "results.jsonl"
    if not path.exists():
        return False
    seen = set()
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "episode_id" in record:
            seen.add(str(record["episode_id"]))
    return len(seen) >= max(1, int(expected or 1))


def _normal_completion_failed_shards(
    output_dir: Path, shards: List[Shard], records: List[List[Dict[str, Any]]],
) -> List[str]:
    """Keep transaction rejection distinct from real episode/model results.

    A later successful original-unit transaction can replace a full rejected result.
    Successful one-layout repairs can settle only the missing work of a real partial
    result; they cannot use that partial's old failure as a permanent round veto.
    """
    completed_layouts: Dict[str, set] = {}
    completed_units = set()
    rejected = []
    for index, (shard, rows) in enumerate(zip(shards, records)):
        status = _robodojo_completion(output_dir, index)
        if status is None:
            continue
        patch = (shard.get("overrides") or {}).get("benchmark") or {}
        wanted = set(patch.get("layout_ids") or [])
        layouts = {row["layout_id"] for row in rows if row.get("layout_id") is not None}
        if status is True and _unit_completed(output_dir, index, shard.get("expected") or 1):
            completed_layouts.setdefault(shard["id"], set()).update(layouts)
            if not wanted:
                completed_units.add(shard["id"])
        elif status is False:
            # A partial has real, reusable episodes; only its owed layouts need repair.
            # Full coverage with a rejected completion needs a successful transaction
            # over that same planned work, not a count-only coverage exemption.
            owed = wanted - layouts
            rejected.append((shard["id"], owed or wanted))
    return sorted({
        sid for sid, owed in rejected
        if sid not in completed_units
        and (not owed or not owed <= completed_layouts.get(sid, set()))
    })



def _run_batch(
    config: Dict[str, Any],
    shards: List[tuple],
    indices: List[int],
    slots: List[tuple[str, int]],
    output_dir: Path,
    tmp: Path,
    timeout_sec: float = 0.0,
    pin_gpu: bool = False,
    on_launch: Optional[Callable[[subprocess.Popen], None]] = None,
    launch_attempts: Optional[Dict[Tuple[Any, str, int], int]] = None,
    stagger_sec: float = 0.0,
    retry_first: bool = False,
) -> Tuple[Dict[int, int], List[int]]:
    """Run ``indices`` (into ``shards``) through a bounded pool fed by a global queue.

    ``slots`` pairs each worker slot with its server URL and sim GPU. A unit that
    exits non-zero -- or that blows its ``timeout_sec`` budget -- is re-queued
    once, then reported as failed; a unit that exited after exhausting its
    replacement candidates (``GAVE_UP_RETURNCODE``) is not re-queued, because the
    candidate list depends only on the shard and a fresh process would repeat it.
    ``launch_attempts`` counts launches per slot so ``benchmark.retry_attempt``
    advances across retries and repair rounds. Returns
    ``(returncodes_by_index, failed_indices)``.
    """
    returncodes: Dict[int, int] = {}
    failures: List[int] = []
    pending = list(indices)
    free_slots = list(range(len(slots)))
    attempts: Dict[int, int] = {}
    started_at: Dict[int, float] = {}
    pool: Dict[subprocess.Popen, tuple] = {}
    last_launch: Dict[Any, float] = {}
    while pending or pool:
        while pending and free_slots:
            # ``launch_stagger_sec``: at most one launch per sim GPU in that window. Isaac Sim
            # processes starting on the same card at the same moment crash (curobo CUDA-graph
            # capture errors, then a hung crash dialog); other GPUs are unaffected.
            ready = [s for s in reversed(free_slots)
                     if time.time() - last_launch.get(slots[s][1], float("-inf")) >= stagger_sec]
            if not ready:
                break
            slot = ready[0]
            free_slots.remove(slot)
            index = pending.pop(0)
            url, gpu = slots[slot]
            last_launch[gpu] = time.time()
            started_at[index] = time.time()
            if launch_attempts is not None:
                key = _attempt_key(shards[index])
                patch = shards[index].setdefault("overrides", {}).setdefault("benchmark", {})
                patch["retry_attempt"] = int(launch_attempts.get(key, 0))
                launch_attempts[key] = patch["retry_attempt"] + 1
            if pin_gpu:
                proc = _launch_unit(
                    config, shards[index], index, url, output_dir, tmp, gpu=gpu, pin_gpu=True
                )
            else:
                proc = _launch_unit(config, shards[index], index, url, output_dir, tmp, sim_gpu=gpu)
            if on_launch is not None:
                on_launch(proc)
            pool[proc] = (slot, index)
        if pending and free_slots:  # only the stagger window is holding a launch back
            wait = min(last_launch.get(slots[s][1], 0.0) + stagger_sec for s in free_slots) - time.time()
            if not pool:
                time.sleep(max(0.0, wait))
                continue
            finished, timed_out = _await_slot(pool, started_at, timeout_sec, max_wait_sec=max(0.0, wait))
            if finished is None:
                continue
        else:
            finished, timed_out = _await_slot(pool, started_at, timeout_sec)
        slot, index = pool.pop(finished)
        free_slots.append(slot)
        returncodes[index] = finished.returncode
        expected = int((shards[index] or {}).get("expected") or 1)
        completed = _unit_completed(output_dir, index, expected)
        rejected = _robodojo_completion(output_dir, index) is False
        if rejected:
            returncodes[index] = finished.returncode or 1
        if (finished.returncode != 0 or timed_out or rejected) and not completed:
            if finished.returncode == GAVE_UP_RETURNCODE:
                failures.append(index)
                continue
            attempts[index] = attempts.get(index, 0) + 1
            if attempts[index] < MAX_ATTEMPTS:
                # A re-queued unit reuses the same output dir; LIBERO/CALVIN's
                # guard would refuse it unless we ask to resume the partial run.
                shards[index].setdefault("overrides", {}).setdefault("run", {})["resume"] = True
                # re-queue once; a fresh unit may just be a flaky sim. ``retry_first`` puts it at
                # the head of the queue: under LPT order a late retry of a long unit is the tail.
                if retry_first:
                    pending.insert(0, index)
                else:
                    pending.append(index)
            else:
                failures.append(index)
        # A unit that wrote every expected episode is done even when the
        # benchmark's own exit code is non-zero (model failure, not infra).
    return returncodes, failures


def _run_kit_batch(
    config: Dict[str, Any], shards: List[Shard], indices: List[int],
    slots: List[tuple[str, int]], output_dir: Path, tmp: Path,
    timeout_sec: float = 0.0, stagger_sec: float = 0.0,
) -> Tuple[Dict[int, int], List[int]]:
    """Global original-unit queue; each slot owns one resident and one transaction.

    The main loop consumes individual completions immediately. A failed unit goes
    to the head before any untouched unit, while other slots keep running. Repair
    is bounded here, not deferred until every other resident has drained.
    """
    from loongforge.embodied.eval.orchestrator.runners import robodojo_runner as runner

    pending = deque(indices)
    free = deque(range(len(slots)))
    attempts = {}
    attempts_by_gpu = {}
    attempts_by_slot = {}
    returncodes = {}
    cancel = threading.Event()
    sessions = [runner.ResidentKitSession(output_dir / "kit_sessions" / f"slot_{i}", cancel)
                for i in range(len(slots))]
    pool = {}
    last_launch = {}
    max_attempts = MAX_ATTEMPTS + MAX_REPAIR_ROUNDS
    event_path = output_dir / "kit_dispatch.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)

    def event(kind, index, slot, **extra):
        with event_path.open("a") as handle:
            handle.write(json.dumps({"event": kind, "unit_id": shards[index]["id"],
                                     "index": index, "slot": slot, "time": time.time(),
                                     **extra}) + "\n")

    def execute(index, slot):
        url, gpu = slots[slot]
        cfg = _shard_config(config, shards[index], url, str(output_dir / f"worker_{index}"),
                            gpu=gpu, pin_gpu=True, worker_index=index)
        args = runner._apply_config(runner.build_argparser().parse_args([]), cfg)
        args.timeout_sec = min(float(args.timeout_sec or timeout_sec), timeout_sec) if timeout_sec > 0 else args.timeout_sec
        return runner.run_resident_unit(args, sessions[slot])

    executor = ThreadPoolExecutor(max_workers=max(1, len(slots)), thread_name_prefix="kit-slot")
    try:
        while pending or pool:
            while pending and free:
                eligible = [s for s in free if time.monotonic() - last_launch.get(slots[s][1], -float("inf"))
                            >= stagger_sec]
                if not eligible:
                    break
                index = pending[0]
                gpu_attempts = attempts_by_gpu.get(index, {})
                slot_attempts = attempts_by_slot.get(index, {})
                # A free alternative GPU takes priority on retry; never wait for
                # busy alternatives or alter the original unit's retry budget.
                ready = min(eligible, key=lambda s: (
                    gpu_attempts.get(slots[s][1], 0), slot_attempts.get(s, 0),
                ))
                free.remove(ready)
                index = pending.popleft()
                attempt = attempts.get(index, 0)
                attempts[index] = attempt + 1
                gpu_attempts = attempts_by_gpu.setdefault(index, {})
                slot_attempts = attempts_by_slot.setdefault(index, {})
                gpu_attempts[slots[ready][1]] = gpu_attempts.get(slots[ready][1], 0) + 1
                slot_attempts[ready] = slot_attempts.get(ready, 0) + 1
                last_launch[slots[ready][1]] = time.monotonic()
                event("launch", index, ready, attempt=attempt)
                pool[executor.submit(execute, index, ready)] = (index, ready)
            if not pool:
                cancel.wait(0.02)
                continue
            completed, _ = wait(pool, timeout=0.02, return_when=FIRST_COMPLETED)
            for future in completed:
                index, slot = pool.pop(future)
                free.appendleft(slot)
                try:
                    summary = future.result()
                except Exception as exc:
                    sessions[slot].close()
                    summary = {"returncode": 1, "completed": False, "error": str(exc)}
                rc = int(summary.get("returncode") or 0)
                if not summary.get("completed"):
                    rc = rc or 1
                returncodes[index] = rc
                event("finish", index, slot, returncode=rc, error=summary.get("error") or "")
                if rc and attempts[index] < max_attempts:
                    pending.appendleft(index)
                    event("retry", index, slot, attempt=attempts[index])
    finally:
        cancel.set()
        executor.shutdown(wait=True, cancel_futures=True)
        for session in sessions:
            session.close()
    return returncodes, sorted(index for index, rc in returncodes.items() if rc)


def run(config: Dict[str, Any], config_path: str = "") -> Dict[str, Any]:
    """Run a coordinated (G server : G x N worker) evaluation with dynamic dispatch."""
    server_gpus, n_per_server, sim_gpus, placement, is_gpu_sim = _resolve_placement(config)
    concurrency = max(1, len(server_gpus) * n_per_server)
    _validate_gpu_resources(config, n_per_server, is_gpu_sim, placement)
    plan = plan_shards(config, concurrency)
    resident = benchmark_family(config) == "robodojo" and kit_group_units(config) > 1
    kit_groups = [shard for shard in plan if shard_kit_units(shard)]
    if kit_groups:
        print(
            f"[coordinator] kit groups: {len(kit_groups)} sim process(es) run "
            f"{sum(len(shard_kit_units(shard)) for shard in kit_groups)} RoboDojo unit(s) back to back",
            flush=True,
        )
    expected_by_shard = {shard["id"]: int(shard["expected"]) for shard in plan}
    shards_by_id = {shard["id"]: shard for shard in plan}

    output_dir = Path(str((config.get("run") or {}).get("output_dir") or "/tmp/vla_eval"))
    output_dir.mkdir(parents=True, exist_ok=True)
    finished = output_dir / "coordinator_result.json"
    if finished.exists() and not (config.get("run") or {}).get("resume"):
        raise SystemExit(
            f"{finished} already exists -- refusing to overwrite a finished run. "
            "Use a fresh run.output_dir, or set run.resume: true to continue it."
        )
    _warn_policy_timeout(config, n_per_server)

    base_args = apply_config(build_server_argparser().parse_args([]), config)
    base_args.config = config_path

    # Offline expert-check scan needs no policy at all: skip starting servers
    # (saves the model load of G servers and leaves the GPUs to the sims).
    # Only the TOP-LEVEL config (which carries pools) runs serverless; a unit
    # subprocess inherits the scan key but must still take the normal unit path.
    scan_mode = bool(
        (config.get("benchmark") or {}).get("offline_expert_check_scan")
    ) and bool(config.get("pools"))
    port_base = int(os.environ.get("LOONGFORGE_COORD_PORT_BASE", str(DEFAULT_PORT_BASE)))
    external_urls = [] if scan_mode else _external_urls(config)
    servers = []
    if not scan_mode and not external_urls:
        _assert_ports_free(
            [port_base + PORT_STRIDE * index + offset
             for index in range(len(server_gpus)) for offset in (0, 1)]
        )
    for index, gpu in ([] if scan_mode or external_urls else enumerate(server_gpus)):
        port = port_base + PORT_STRIDE * index
        health_port = port + 1
        server_log = str(output_dir / f"policy_server_{index}.log")
        # The policy server reads its port from the config file, so a per-server
        # config is the only way to give each server its own port (``--port`` is
        # not a CLI flag of ``loongforge_server``).
        server_cfg = copy.deepcopy(config)
        server_cfg.setdefault("server", {})
        server_cfg["server"]["port"] = port
        server_cfg["server"]["health_port"] = health_port
        server_cfg["server"]["log"] = server_log
        server_cfg_path = output_dir / f"server_{index}.json"
        server_cfg_path.write_text(json.dumps(server_cfg), encoding="utf-8")

        server_args = copy.copy(base_args)
        server_args.config = str(server_cfg_path)
        server_args.port = port
        server_args.health_port = health_port
        server_args.server_log = server_log
        servers.append((start_server(server_args, _server_env(index, gpu)), server_args))
    if external_urls:
        # Resident servers: the addresses are given, so there is nothing to bind
        # and nothing to own. ``server_gpus`` still describes where they live (and
        # how many there are), which is what pairs slots with sim GPUs.
        urls = list(external_urls)
        remote = sorted({parse_external_url(url)[0] for url in urls} - {"127.0.0.1", "localhost", "::1"})
        if remote:
            # The RPC and health endpoints have no authentication, and a resident
            # service stays up far longer than a sweep: say so once.
            print(
                f"[coordinator] WARNING: resident services on {remote} have no authentication "
                "-- bind them to 127.0.0.1 unless the network is trusted",
                file=sys.stderr,
                flush=True,
            )
    else:
        urls = [f"ws://{args.host}:{args.port}" for _, args in servers]
    if scan_mode:
        # One (no-server) slot per sim slot, pinned to the sim GPU.
        slots = [(None, gpu) for gpu in sim_gpus for _ in range(n_per_server)]
    else:
        slots = _build_slots(server_gpus, n_per_server, sim_gpus, placement, urls)

    unit_timeout = _unit_timeout_sec(config, plan)
    # Repair rounds run with idle slots, so a smaller unit is cheaper there.
    repair_chunk = int((config.get("run") or {}).get("repair_episodes_per_chunk") or 1)
    all_shards: List[Shard] = list(plan)
    failed_units: List[int] = []
    repair_rounds = 0
    # watchdog knobs (mainly so a test can shrink the intervals)
    coordinator_cfg = config.get("coordinator") or {}
    watchdog = _ServerWatchdog(  # started once the servers are healthy
        servers,
        server_gpus,
        interval_sec=float(coordinator_cfg.get("watchdog_interval_sec") or WATCHDOG_INTERVAL_SEC),
        probe_interval_sec=float(coordinator_cfg.get("watchdog_probe_interval_sec") or WATCHDOG_PROBE_INTERVAL_SEC),
        ping_timeout_sec=float(coordinator_cfg.get("probe_ping_timeout_sec") or PROBE_PING_TIMEOUT_SEC),
    )
    max_repair_rounds = int(coordinator_cfg.get("max_repair_rounds") or MAX_REPAIR_ROUNDS)
    watchdog_started = False
    # ``launch_stagger_sec``: seconds between two unit launches on the same sim GPU.
    # ``retry_first``: a re-queued unit goes to the head of the queue instead of the tail.
    stagger_sec = float(coordinator_cfg.get("launch_stagger_sec") or 0.0)
    retry_first = bool(coordinator_cfg.get("retry_first", False))
    unit_procs: List[subprocess.Popen] = []
    started = time.time()
    previous_sigterm = _install_sigterm_cleanup()
    try:
        for proc, args in servers:
            wait_healthz(f"http://{args.host}:{args.health_port}/healthz", args.server_start_timeout_sec, proc)
        for url in external_urls:
            # Fail fast when a resident service is not up. It is not ours, so a
            # failed probe must never trigger a restart -- the operator owns its
            # lifecycle (and the health port follows the server port + 1, the
            # same convention ``start_server`` uses).
            host, port = parse_external_url(url)
            wait_healthz(
                f"http://{host}:{port + 1}/healthz",
                base_args.server_start_timeout_sec,
                None,
            )
        started = time.time()  # worker wall only (exclude model load)
        if servers:
            watchdog.start()
            watchdog_started = True

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # One counter per unit slot: the worker turns it into a candidate-seed
            # salt, so a retry walks seeds the previous launch never tried.
            launch_attempts: Dict[Tuple[Any, str, int], int] = {}
            if resident:
                _, failed_units = _run_kit_batch(
                    config, all_shards, list(range(len(all_shards))), slots, output_dir, tmp,
                    unit_timeout, stagger_sec=stagger_sec)
            else:
                _, failed_units = _run_batch(
                    config, all_shards, list(range(len(all_shards))), slots, output_dir, tmp, unit_timeout,
                    pin_gpu=is_gpu_sim, on_launch=unit_procs.append, launch_attempts=launch_attempts,
                    stagger_sec=stagger_sec, retry_first=retry_first,
                )
            # Coverage gate: re-run the shards that came up short rather than aborting.
            # A re-run lands in a fresh worker dir, so the overlap is deduped by
            # ``episode_id`` (and a runner with resume only redoes what is missing).
            # Only a still-incomplete run after max_repair_rounds needs a human.
            for _ in range(0 if resident else max_repair_rounds):
                records = read_records_by_unit(output_dir, len(all_shards))
                launched = [shard["id"] for shard in all_shards]
                short = short_shards(expected_by_shard, launched, records)
                if not short:
                    break
                first = len(all_shards)
                for shard_id in short:
                    shard = shards_by_id[shard_id]
                    slots_missing = _missing_slots(
                        shard_id, int(shard.get("expected") or 0), all_shards, records
                    )
                    all_shards.extend(_repair_shards(shard, repair_chunk, slots=slots_missing))
                _, extra_failed = _run_batch(
                    config, all_shards, list(range(first, len(all_shards))), slots, output_dir, tmp,
                    unit_timeout, pin_gpu=is_gpu_sim, on_launch=unit_procs.append,
                    launch_attempts=launch_attempts, stagger_sec=stagger_sec,
                    retry_first=retry_first,
                )
                failed_units.extend(extra_failed)
                repair_rounds += 1
    finally:
        # Whatever the exit path (exception, SIGTERM, incomplete repair), no unit
        # tree may outlive the coordinator: an orphaned sim keeps a GPU and a core
        # busy with nobody reading its output.
        for proc in unit_procs:
            _kill_tree(proc)
        watchdog.stop()
        try:
            # Only join if it was actually started: joining a never-started thread raises,
            # and that exception would skip the server teardown below (leaking GPUs).
            if watchdog_started:
                watchdog.join(timeout=WATCHDOG_INTERVAL_SEC + 5)
        finally:
            for proc, _ in servers:
                _terminate(proc)
            if previous_sigterm is not None:
                signal.signal(signal.SIGTERM, previous_sigterm)

    launched_ids = [shard["id"] for shard in all_shards]
    records = read_records_by_unit(output_dir, len(all_shards))
    validation = validate(expected_by_shard, launched_ids, records)
    if benchmark_family(config) == "robodojo" and not resident:
        completion_failed = _normal_completion_failed_shards(output_dir, all_shards, records)
        validation["completion_failed_shards"] = completion_failed
        if completion_failed:
            validation["ok"] = False
    if resident and failed_units:
        validation["ok"] = False  # complete rows cannot replace a missing completion transaction
    print(f"[coordinator] {format_report(validation)}", flush=True)
    _publish_idle_exit(config, output_dir)
    if validation["unexpected"]:
        print(
            f"[coordinator] note: {validation['unexpected']} episode(s) ran outside the planned seed range "
            "(replacements for skipped unstable seeds)",
            flush=True,
        )
    if not validation["ok"]:
        print(
            f"[coordinator] WARNING: coverage still incomplete after {repair_rounds} repair round(s) "
            "-- this run needs a human; the score is partial",
            file=sys.stderr,
            flush=True,
        )
    elif validation["infra_failed"]:
        print(
            f"[coordinator] WARNING: {validation['infra_failed']} episode(s) failed at the infra level "
            "(they did not really run) -- the score understates the model; see validation.failures",
            file=sys.stderr,
            flush=True,
        )
    # Persist the plan + launch order so ``python -m ...validation`` can re-check offline.
    (output_dir / "plan.json").write_text(json.dumps({"shards": plan, "launched": launched_ids}), encoding="utf-8")
    result = {
        "benchmark": (config.get("benchmark") or {}).get("suites")
        or (config.get("benchmark") or {}).get("suite")
        or (config.get("benchmark") or {}).get("name"),
        "gpus": server_gpus,
        "sim_gpus": sim_gpus,
        "placement": placement,
        "external_urls": external_urls,
        "n_sims_per_server": n_per_server,
        "concurrency": concurrency,
        "n_units": len(plan),
        "n_units_launched": len(all_shards),
        "repair_rounds": repair_rounds,
        "unit_timeout_sec": unit_timeout,
        "failed_units": failed_units,
        "server_restarts": watchdog.restarts,
        "servers_given_up": sorted(watchdog.given_up),
        "elapsed_sec": round(time.time() - started, 1),
        "output_dir": str(output_dir),
        "validation": validation,
        "summary": _aggregate(output_dir, len(all_shards)),
    }
    (output_dir / "coordinator_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
