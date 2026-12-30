# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Formal calibration entry: sweep N, build the report, pick a fallback N.

CPU-sim (LIBERO / CALVIN) and GPU-sim (RoboTwin / SimplerEnv / ManiSkill) share
the same command:

    python -m loongforge.evaluation.embodied.orchestrator.calibration.calibrate --config run.yaml --n 1,2,4,8 --gpus 0,1,2,3,4,5,6,7

- **CPU-sim**: one coordinator per N, each pinned to its own GPU, launched in
  parallel; N is the per-server worker count.
- **GPU-sim**: N = sims per server, and every point uses all ``--gpus`` (one
  server per GPU). Points run **sequentially** because each one needs the whole
  GPU set; each point records per-GPU peak memory.

Both modes collect throughput, server busy fraction and service time into the
report produced by ``report.py``, derive a fallback N (the smallest
N reaching >=95% of the best throughput), validate it and cache it keyed by
(model, benchmark, gpu).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence

from loongforge.evaluation.embodied.orchestrator.config import normalise_external_urls
from loongforge.evaluation.embodied.orchestrator.calibration.config import (
    calibration_key,
    save_calibration,
    validate_parallel_config,
)
from loongforge.evaluation.embodied.orchestrator.calibration.report import build_report, render_markdown
from loongforge.evaluation.embodied.orchestrator.planning import benchmark_family

GPU_SIM_FAMILIES = {"robotwin", "simplerenv", "maniskill", "robocasa365", "vlabench"}
DEFAULT_PORT_BASE = 6000


def is_gpu_sim(config: Dict[str, Any]) -> bool:
    """True for SAPIEN-family benchmarks (sims consume GPU memory)."""
    return benchmark_family(config) in GPU_SIM_FAMILIES


def fallback_n(rows: Sequence[Dict[str, Any]], plateau_frac: float = 0.95) -> Any:
    """Smallest N whose throughput is >= ``plateau_frac`` of the best measured."""
    best = max((r.get("throughput_ep_per_min") or 0.0) for r in rows) if rows else 0.0
    if not best:
        return None
    for row in sorted(rows, key=lambda r: r["N"]):
        if (row.get("throughput_ep_per_min") or 0.0) >= plateau_frac * best:
            return row["N"]
    return None


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _read_timing(path: Path) -> Dict[str, Any]:
    """Aggregate one point's server timing files.

    With multiple servers the coordinator writes ``<path>.server<i>`` per server
    (otherwise they would clobber each other); a single server falls back to the
    plain path.
    """
    files = sorted(path.parent.glob(f"{path.name}.server*")) if path.parent.exists() else []
    if not files and path.exists():
        files = [path]
    count = 0
    weighted = 0.0
    max_ms = 0.0
    for timing_file in files:
        data = _read_json(timing_file)
        n = data.get("count") or 0
        mean = data.get("mean") or 0.0
        count += n
        weighted += n * mean
        max_ms = max(max_ms, float(data.get("max") or 0.0))
    if not files:
        return {}
    return {
        "count": count or None,
        "mean": (weighted / count) if count else None,
        "max": max_ms or None,
        "servers": len(files),
    }


def _resident_urls(config: Dict[str, Any]) -> List[str]:
    """The resident policy servers this sweep reuses (empty when we own them)."""
    return normalise_external_urls(config)


def _resident_timing_paths(config: Dict[str, Any], n_urls: int) -> List[str]:
    """Where each resident server writes its cumulative timing summary.

    A resident service is started by the operator, so calibration cannot inject
    ``LOONGFORGE_EVAL_TIMING_PATH`` per sweep point the way it does for a server
    it owns. ``calibrate.resident_timing_path`` names the file(s) instead: a list
    with one entry per service, or a single path -- optionally containing
    ``{index}`` -- for a pool that numbers its files the same way.
    """
    raw = (config.get("calibrate") or {}).get("resident_timing_path")
    if not raw:
        return []
    if isinstance(raw, str):
        raw = [raw]
    paths = []
    for index, item in enumerate(raw):
        text = str(item).replace("{index}", str(index))
        if n_urls > 1 and len(raw) == 1 and "{index}" not in str(item):
            text = f"{text}.server{index}" if index else text
        paths.append(text)
    return [path for path in paths if path]


def _snapshot_timing(path: Path) -> Dict[str, Any]:
    """Read one cumulative timing summary (``{}`` when timing is off/absent)."""
    data = _read_json(path)
    return data if data.get("count") else {}


def _diff_timing(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    """Turn two cumulative snapshots into this sweep point's own summary.

    ``count`` and ``mean`` are additive, so the window is recoverable exactly.
    The percentiles are cumulative and cannot be differenced -- they stay out of
    the result and the report shows ``n/a``. ``max`` is left out for the same
    reason: the cumulative maximum is only an upper bound for the window, so
    reporting it as the point's max would overstate the tail.
    A non-positive delta means the service restarted (or was swapped) mid-point:
    the samples cannot be attributed, so report nothing rather than a negative.
    """
    c0, c1 = float(before.get("count") or 0), float(after.get("count") or 0)
    delta = c1 - c0
    if delta <= 0:
        return {}
    m0, m1 = float(before.get("mean") or 0.0), float(after.get("mean") or 0.0)
    return {"count": int(delta), "mean": (c1 * m1 - c0 * m0) / delta}


def _point_timing_files(paths: Sequence[str], index: int, gpu_sim: bool) -> List[Path]:
    """The timing files one sweep point is responsible for.

    CPU-sim points each own one card, so a point only reads the file of the
    service it talks to; a GPU-sim point spans the whole pool and reads them all.
    """
    if not paths:
        return []
    if gpu_sim or len(paths) == 1:
        return [Path(path) for path in paths]
    return [Path(paths[index % len(paths)])]


@contextmanager
def _timing_window(
    paths: Sequence[str], index: int, gpu_sim: bool, out: Path
) -> Iterator[Dict[str, Any]]:
    """Snapshot the resident services around one point, then write ``timing.json``.

    ``out`` is the sweep point's own directory (``<root>/N<n>``). The derived
    file uses the plain name so ``_read_timing`` picks it up through its
    single-server fallback, which keeps ``_sweep_rows`` and ``report.py``
    unchanged. Without a configured path (or with timing off) nothing is written
    and the service-side metrics stay ``n/a``.
    """
    files = _point_timing_files(paths, index, gpu_sim)
    before = {path: _snapshot_timing(path) for path in files} if files else {}
    summary: Dict[str, Any] = {}
    try:
        yield summary
    finally:
        if before:
            after = {path: _snapshot_timing(path) for path in files}
            count = 0
            weighted = 0.0
            for path in files:
                delta = _diff_timing(before[path], after[path])
                if not delta:
                    continue
                count += delta["count"]
                weighted += delta["count"] * delta["mean"]
            if count:
                summary.update({
                    "count": count,
                    "mean": weighted / count,
                    "servers": len(files),
                })
            target = out / "timing.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _client_timing(out: Path) -> Dict[str, Any]:
    """Merge the client round-trip samples of one sweep point's units.

    Every unit is its own process, so the samples are already isolated per
    point and the percentiles are exact -- unlike the resident server's
    cumulative summary, which can only be differenced for count and mean.
    """
    from loongforge.evaluation.embodied.transport.client import merge_client_samples

    # The coordinator writes its units under ``<point>/out/worker_<i>``; the
    # flatter layout only appears in older dumps.
    paths = sorted(
        list(out.glob("out/worker_*/client_timing.json")) + list(out.glob("worker_*/client_timing.json"))
    )
    summary = merge_client_samples(paths)
    if not summary.get("count"):
        return {}
    summary["units"] = len(paths)
    (out / "client_timing.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _sweep_rows(ns: Sequence[int], root: Path) -> List[Dict[str, Any]]:
    """Collect per-N metrics from each coordinator's result + server timing."""
    rows: List[Dict[str, Any]] = []
    for n in ns:
        result = _read_json(root / f"N{n}" / "out" / "coordinator_result.json")
        timing = _read_timing(root / f"N{n}" / "timing.json")
        client = _read_json(root / f"N{n}" / "client_timing.json")
        peak = _read_json(root / f"N{n}" / "gpu_peak.json")
        elapsed = result.get("elapsed_sec")
        summary = result.get("summary") or {}
        episodes = summary.get("n_episodes")
        requests, mean_ms = timing.get("count"), timing.get("mean")
        # ``requests`` is summed over all servers, so divide by the server count
        # to keep the busy fraction a per-server 0..1 quantity.
        n_servers = max(1, len(result.get("gpus") or []))
        busy = (
            round(requests * mean_ms / 1000.0 / elapsed / n_servers, 3)
            if (requests and mean_ms and elapsed)
            else None
        )
        rows.append({
            "N": n,
            "workers": result.get("concurrency") or result.get("n_workers"),
            "wall_sec": elapsed,
            "episodes": episodes,
            "successes": summary.get("successes"),
            "success_rate": summary.get("success_rate"),
            "requests": requests,
            "throughput_ep_per_min": round(episodes / elapsed * 60, 2) if (episodes and elapsed) else None,
            "server_busy_frac": busy,
            "service_mean_ms": round(mean_ms, 1) if mean_ms else None,
            "client_requests": client.get("count"),
            "client_rtt_mean_ms": round(client["mean"], 1) if client.get("mean") else None,
            "client_rtt_p50_ms": round(client["p50"], 1) if client.get("p50") else None,
            "client_rtt_p95_ms": round(client["p95"], 1) if client.get("p95") else None,
            "client_rtt_p99_ms": round(client["p99"], 1) if client.get("p99") else None,
            "gpu_peak_mb": peak or None,
        })
    return rows


def _gpu_sim_target_episodes(
    cfg: Dict[str, Any], needed: int, current_episodes: int
) -> int:
    """Compute ``episodes_per_task`` for a GPU-sim calibration point.

    For RoboCasa365 under ``per_task`` seeding, raising ``episodes_per_task``
    past the number of pre-dumped scene snapshots on disk crashes the runner at
    the first missing snapshot index; without snapshots, a task cannot split
    across workers at all, so bumping ``episodes_per_task`` adds no parallelism.
    """
    if benchmark_family(cfg) != "robocasa365":
        return max(current_episodes, needed)

    from loongforge.evaluation.embodied.orchestrator.runners.robocasa365.planning import (
        _robocasa365_seed_mode,
        robocasa365_tasks,
    )
    from loongforge.evaluation.embodied.orchestrator.runners.robocasa365.scene_snapshots import (
        load_robocasa365_snapshots,
        robocasa365_snapshot_path,
    )

    benchmark = cfg.get("benchmark") or {}
    tasks = robocasa365_tasks(cfg)
    n_tasks = max(1, len(tasks))
    per_task_needed = max(current_episodes, -(-needed // n_tasks))
    seed_mode = _robocasa365_seed_mode(cfg)
    if seed_mode != "per_task":
        return per_task_needed

    snapshot_dir = str(benchmark.get("scene_snapshot_dir") or "").strip()
    if not snapshot_dir:
        return current_episodes

    split = str(benchmark.get("split") or "pretrain").strip() or "pretrain"
    if benchmark.get("seed") is not None:
        base_seed = int(benchmark["seed"])
    else:
        base_seed = int((cfg.get("run") or {}).get("seed") or 0)
    snap_paths = [
        robocasa365_snapshot_path(snapshot_dir, split, task, base_seed) for task in tasks
    ]
    if not snap_paths or not all(p.is_file() for p in snap_paths):
        return current_episodes
    cap = min(len(load_robocasa365_snapshots(p)[0]) for p in snap_paths)
    return min(per_task_needed, max(1, cap))


def _point_config(
    config: Dict[str, Any],
    n: int,
    index: int,
    root: Path,
    *,
    gpu_sim: bool,
    gpus: Sequence[int],
) -> tuple[Dict[str, Any], Path]:
    """Build one sweep point's coordinator config (fresh output dir, N set)."""
    cfg = copy.deepcopy(config)
    cfg.pop("calibrate", None)
    out = root / f"N{n}"
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)  # coordinator refuses a finished output_dir
    out.mkdir(parents=True, exist_ok=True)

    run_cfg = cfg.setdefault("run", {})
    run_cfg["output_dir"] = str(out / "out")
    run_cfg["timestamped_output"] = False

    server = cfg.setdefault("server", {})
    server["port"] = DEFAULT_PORT_BASE
    server["health_port"] = DEFAULT_PORT_BASE + 1
    server["log"] = str(out / "policy_server.log")

    if gpu_sim:
        cfg.pop("coordinator", None)
        # Keep a template's ``servers`` list: with resident services (and
        # ``placement: separate``) it names where the services live, which is
        # exactly what the coordinator needs to pair slots with sim GPUs.
        if not cfg.get("servers"):
            cfg["servers"] = [{"gpus": [int(g) for g in gpus]}]
        pool = cfg.setdefault("pools", {}).setdefault("gpu_sim", {})
        pool["n_sims_per_server"] = int(n)
        needed = len(gpus) * int(n)
        benchmark = cfg.setdefault("benchmark", {})
        episodes = int(benchmark.get("episodes_per_task") or 1)
        target_episodes = _gpu_sim_target_episodes(cfg, needed, episodes)
        if target_episodes != episodes:
            # Calibration needs one distinct seed per worker slot (capped by snapshots when applicable).
            benchmark["episodes_per_task"] = target_episodes
    else:
        # The coordinator resolves N with the pool first: a template carrying
        # `pools.cpu_sim.n_sims_per_server` would otherwise pin every sweep
        # point to that value and make `--n` a no-op. Merge instead of
        # replacing `coordinator` so the user's other tuning survives.
        cfg.setdefault("pools", {}).setdefault("cpu_sim", {})["n_sims_per_server"] = int(n)
        cfg.setdefault("coordinator", {})["n_workers"] = int(n)
        # Each CPU point runs on its own GPU (its ``CUDA_VISIBLE_DEVICES`` is set
        # by the caller); shrink the server list so a template with ``gpus:
        # [0..7]`` does not start 8 servers per point and re-export physical ids.
        cfg["servers"] = [{"gpus": [int(gpus[index % len(gpus)])]}]

    cfg_path = root / f"N{n}.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    return cfg, cfg_path


class _GpuPeakSampler(threading.Thread):
    """Sample per-GPU memory while one sweep point runs."""

    def __init__(self, gpus: Sequence[int], out_path: Path, interval: float = 0.5) -> None:
        super().__init__(daemon=True)
        self._gpus = list(gpus)
        self._out = out_path
        self._interval = interval
        self._stop_event = threading.Event()
        self._peak: Dict[str, int] = {}

    def run(self) -> None:
        while not self._stop_event.is_set():
            for gpu in self._gpus:
                try:
                    out = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(gpu)],
                        text=True,
                        stderr=subprocess.DEVNULL,
                    )
                    used = int(out.strip().splitlines()[0])
                except Exception:
                    continue
                self._peak[str(gpu)] = max(self._peak.get(str(gpu), 0), used)
            self._stop_event.wait(self._interval)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=2)
        self._out.write_text(json.dumps(self._peak, indent=2), encoding="utf-8")


def _launch(config_path: Path, env: Dict[str, str], log: Any) -> subprocess.Popen:
    log.write(f"=== {config_path} ===\n")
    log.flush()
    return subprocess.Popen(
        [sys.executable, "-m", "loongforge.evaluation.embodied.orchestrator.run", "--config", str(config_path)],
        cwd=str(config_path.parent),
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )


def _timing_env(out: Path) -> Dict[str, str]:
    return {
        "LOONGFORGE_EVAL_TIMING": "1",
        "LOONGFORGE_EVAL_TIMING_PATH": str(out / "timing.json"),
        "LOONGFORGE_EVAL_TIMING_FLUSH_EVERY": "1",
    }


def _run_cpu_sweep(
    config: Dict[str, Any], config_path: str, ns: Sequence[int], gpus: Sequence[int], root: Path
) -> List[int]:
    """One coordinator per N, each pinned to its own GPU, all in parallel."""
    timing_paths = _resident_timing_paths(config, len(_resident_urls(config)))
    procs = []
    with ExitStack() as stack:
        for index, n in enumerate(ns):
            _, cfg_path = _point_config(config, n, index, root, gpu_sim=False, gpus=gpus)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpus[index % len(gpus)])
            env["LOONGFORGE_COORD_PORT_BASE"] = str(DEFAULT_PORT_BASE + 100 * index)
            env.update(_timing_env(root / f"N{n}"))
            log = open(root / f"N{n}.log", "a", buffering=1)
            stack.callback(log.close)
            stack.enter_context(_timing_window(timing_paths, index, False, root / f"N{n}"))
            procs.append(_launch(cfg_path, env, log))
        returncodes = [p.wait() for p in procs]
    return returncodes


def _peak_groups(config: Dict[str, Any], gpus: Sequence[int], gpu_sim: bool) -> Dict[str, List[int]]:
    """Which cards to sample, grouped by what runs on them.

    With ``placement: separate`` the resident model sits on ``servers[].gpus``
    while the sims own ``gpus``, so the two groups have to be reported apart --
    a single flat map would not say which card holds the model.
    """
    groups = {"sim": [int(g) for g in gpus]}
    if not gpu_sim:
        return groups
    pool = (config.get("pools") or {}).get("gpu_sim") or {}
    placement = str(pool.get("placement") or config.get("placement") or "co_locate")
    server_gpus = [int(g) for g in ((config.get("servers") or [{}])[0].get("gpus") or [])]
    if placement == "separate" and server_gpus:
        groups["server"] = server_gpus
    return groups


def _run_gpu_sweep(
    config: Dict[str, Any], config_path: str, ns: Sequence[int], gpus: Sequence[int], root: Path
) -> List[int]:
    """Every point uses all GPUs (one server per GPU), so points run sequentially."""
    timing_paths = _resident_timing_paths(config, len(_resident_urls(config)))
    returncodes: List[int] = []
    for index, n in enumerate(ns):
        _, cfg_path = _point_config(config, n, 0, root, gpu_sim=True, gpus=gpus)
        env = dict(os.environ)
        env.pop("CUDA_VISIBLE_DEVICES", None)  # coordinator assigns one GPU per server
        # Shift the base per point: servers from the previous point may still be in
        # TIME_WAIT, and rebinding the same ports would fail.
        env["LOONGFORGE_COORD_PORT_BASE"] = str(DEFAULT_PORT_BASE + 100 * index)
        env.update(_timing_env(root / f"N{n}"))
        sampler = _GpuPeakSampler(gpus, root / f"N{n}" / "gpu_peak.json")
        sampler.start()
        extra_samplers = [
            _GpuPeakSampler(server_gpus, root / f"N{n}" / "gpu_peak_server.json")
            for name, server_gpus in _peak_groups(config, gpus, True).items()
            if name != "sim"
        ]
        for extra in extra_samplers:
            extra.start()
        log = open(root / f"N{n}.log", "a", buffering=1)
        with _timing_window(timing_paths, index, True, root / f"N{n}"):
            proc = _launch(cfg_path, env, log)
            returncodes.append(proc.wait())
        sampler.stop()
        for extra in extra_samplers:
            extra.stop()
        groups = _peak_groups(config, gpus, True)
        if len(groups) > 1:
            # Fold the per-group files into one nested map so the report can
            # attribute each peak to the cards that produced it.
            merged = {
                name: _read_json(root / f"N{n}" / ("gpu_peak.json" if name == "sim" else f"gpu_peak_{name}.json"))
                for name in groups
            }
            (root / f"N{n}" / "gpu_peak.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
        log.close()
    return returncodes


def run(
    config: Dict[str, Any],
    config_path: str = "",
    ns: Sequence[int] = (1, 2, 4, 8, 16),
    gpus: Sequence[int] | None = None,
    out_dir: str = "",
    sim_gpus: Sequence[int] | None = None,
) -> Dict[str, Any]:
    """Run the N sweep, build the report, and cache a fallback calibrated config."""
    root = Path(out_dir or (config.get("calibrate") or {}).get("out_dir") or "/tmp/vla_calibrate")
    root.mkdir(parents=True, exist_ok=True)
    gpu_sim = is_gpu_sim(config)
    if gpus:
        gpu_list = [int(g) for g in gpus]
    elif gpu_sim:
        gpu_list = [int(g) for g in (config.get("servers") or [{}])[0].get("gpus") or []]
        if not gpu_list:
            raise ValueError("GPU-sim calibration needs --gpus or servers[0].gpus")
    else:
        gpu_list = list(range(len(ns)))
    if sim_gpus:
        # ``placement: separate``: sims own these cards, the resident services
        # stay on ``servers[].gpus``. Only the sim cards are sampled/validated.
        gpu_list = [int(g) for g in sim_gpus]

    returncodes = (
        _run_gpu_sweep(config, config_path, ns, gpu_list, root)
        if gpu_sim
        else _run_cpu_sweep(config, config_path, ns, gpu_list, root)
    )

    # Client samples first: _sweep_rows reads the merged file back per point.
    for n in ns:
        _client_timing(root / f"N{n}")
    rows = _sweep_rows(ns, root)
    pool_name = "gpu_sim" if gpu_sim else "cpu_sim"
    env_facts = dict((config.get("resources") or {}).get(pool_name) or {})
    if gpu_sim:
        env_facts.setdefault("gpu_count", len(gpu_list))
        env_facts.setdefault(
            "placement",
            str((config.get("pools") or {}).get("gpu_sim", {}).get("placement") or "co_locate"),
        )
    report = build_report(rows, _read_timing(root / f"N{ns[0]}" / "timing.json"), env=env_facts)
    report_dir = root / "calibration_report"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (report_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    if env_facts:
        (report_dir / "env.json").write_text(json.dumps(env_facts, indent=2), encoding="utf-8")

    # deterministic fallback: validate + cache it (an agent's decision supersedes).
    n_fallback = fallback_n(rows)
    pool_cfg: Dict[str, Any] = {"n_sims_per_server": n_fallback}
    if gpu_sim:
        pool_cfg["placement"] = env_facts.get("placement", "co_locate")
    calibrated = {"calibrated": {"pools": {pool_name: pool_cfg}}}
    service_ms = next((r.get("service_mean_ms") or 0.0 for r in rows if r.get("N") == n_fallback), 0.0)
    validation = validate_parallel_config(calibrated, env_facts, float(service_ms)) if n_fallback else {"result": "SKIP"}
    key = calibration_key(
        str((config.get("model") or {}).get("name") or "model"),
        str((config.get("benchmark") or {}).get("suite") or "benchmark"),
        "-".join(str(g) for g in gpu_list) if gpu_sim else str(gpu_list[0]),
    )
    urls = _resident_urls(config)
    if urls:
        # A cached N is only valid for the service that produced it: a resident
        # pool with different batching or a different checkpoint would score the
        # same key otherwise.
        digest = hashlib.sha1("|".join(sorted(urls)).encode("utf-8")).hexdigest()[:8]
        key = f"{key}@{digest}"
    if n_fallback:
        save_calibration(str(report_dir / "cache.json"), key, calibrated, report)

    return {
        "returncodes": returncodes,
        "mode": "gpu_sim" if gpu_sim else "cpu_sim",
        "sweep": rows,
        "fallback_n": n_fallback,
        "validation": validation,
        "cache_key": key,
        "report_dir": str(report_dir),
    }


def main() -> None:
    """Run main."""
    parser = argparse.ArgumentParser(
        description="Sweep N, build the calibration report, cache a fallback N (CPU-sim and GPU-sim)."
    )
    parser.add_argument("--config", required=True, help="eval config (model/benchmark/server)")
    parser.add_argument("--n", required=True, help="comma-separated N values, e.g. 1,2,4,8,16,32")
    parser.add_argument(
        "--gpus",
        default="",
        help="comma-separated GPU indices. CPU-sim: one GPU per N; GPU-sim: the sim GPU set.",
    )
    parser.add_argument(
        "--sim-gpus",
        default="",
        help="GPU-sim only: the cards that host sims when pools.gpu_sim.placement is 'separate' "
        "(the resident services stay on servers[].gpus).",
    )
    parser.add_argument("--out", default="", help="output directory for the sweep")
    args = parser.parse_args()

    from loongforge.evaluation.embodied.orchestrator.config import load_config

    config_path = str(Path(args.config).resolve())
    config = load_config(config_path)
    ns = [int(x) for x in args.n.split(",")]
    gpus = [int(x) for x in args.gpus.split(",")] if args.gpus else None
    sim_gpus = [int(x) for x in args.sim_gpus.split(",")] if args.sim_gpus else None
    print(
        json.dumps(
            run(config, config_path, ns, gpus, args.out, sim_gpus),
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
