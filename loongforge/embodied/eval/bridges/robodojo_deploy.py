# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Episode loops executed by RoboDojo's sim client, for both env counts.

RoboDojo resolves ``--policy_name <name>`` to the package
``<RoboDojo>/XPolicyLab/policy/<name>/`` and imports ``deploy`` from it inside the Isaac Sim
process. The robodojo runner therefore **copies this file** into the plugin package it
generates (see ``robodojo_runner.ensure_plugin``) instead of importing it: the sim
environment is RoboDojo's own (``websockets`` 12, no LoongForge install), so the plugin must
stay stdlib-only. Keep it that way — no imports from ``loongforge``.

Both call orders mirror the official policies' ``deploy.py`` exactly; RoboDojo calls the one
that matches the plugin's ``eval_batch``:

- ``eval_one_episode`` (one env per process): one ``get_obs`` before every action, and
  ``is_episode_end`` once more at every chunk end (the outer ``while``). In between,
  ``is_episode_end`` follows the bridge's ``end_check``: after every action ("action",
  LingBot_VA / Pi_05 / X_VLA) or not at all ("chunk", FastWAM, whose remaining actions after
  an episode end are no-ops in ``take_action``). The bridge returns one action per call and
  flags the last action of each model chunk.
- ``eval_one_episode_batch`` (``eval_batch``, several envs per process; FastWAM / X_VLA / Pi_05
  share this loop officially): one batched observation, one ``get_action_batch`` returning each
  running env's chunk, then that chunk executed step by step on all running envs with
  ``is_episode_end`` after every step and a batched observation between steps for the envs
  still running. The bridge returns, per env, the rest of its current chunk.

Env vars the runner sets, all off by default:

- ``LOONGFORGE_ROBODOJO_STAGE_TIMING=<file.jsonl>`` appends one line per episode (or batch) with
  the wall time and call count per stage, and ``LOONGFORGE_NVTX=1`` wraps every stage call in an
  NVTX range named ``robodojo/<stage>`` for Nsight Systems (no NVTX module is imported without
  it). Neither changes the call order. A loop that raises (including cancellation or
  exit) appends instead to the exact path ``<LOONGFORGE_ROBODOJO_STAGE_TIMING>.failed.jsonl``
  (e.g. ``stage_timing.jsonl.failed.jsonl``), with ``completed=false`` and ``error_type``.
  It retains the original episode start and all entered stage calls, including the
  raising call, without adding records to the normal file. Failed telemetry is best-effort
  and never replaces the loop exception. Reset and the initial batch env-count query are
  outside this failure boundary; setup before these functions is not timed. Abrupt process
  termination (e.g. SIGKILL) cannot run the exception handler or stage timer's ``finally``.
- ``LOONGFORGE_ROBODOJO_CHUNK_START_OBS_ONLY=1`` (runner: ``benchmark.chunk_start_obs_only``)
  skips in-chunk ``get_obs_batch`` (GPU->CPU readback, video streaming, deep copy) and
  ``update_obs_batch`` IPC between actions of one chunk in the batched loop. To keep Isaac Sim's
  RTX temporal accumulation (DLAA/GI/reflections) synchronized and prevent stale-frame ghosting
  at the next chunk start, intermediate steps still invoke ``obs_manager.render_for_capture()``
  according to ``LOONGFORGE_ROBODOJO_CHUNK_OBS_RENDER_STRIDE`` (default ``1``, every step),
  ``LOONGFORGE_ROBODOJO_CHUNK_OBS_TAIL_RENDERS`` (default ``0``), and
  ``LOONGFORGE_ROBODOJO_CHUNK_OBS_FLUSH_PASSES`` (default ``0``). Episode end is still checked
  after every action, and the videos keep one frame per chunk.
"""

import json
import os
import time

_TIMING_PATH = os.environ.get("LOONGFORGE_ROBODOJO_STAGE_TIMING", "")
_CHUNK_START_OBS_ONLY = os.environ.get("LOONGFORGE_ROBODOJO_CHUNK_START_OBS_ONLY", "") == "1"
_CHUNK_OBS_RENDER_STRIDE = max(0, int(os.environ.get("LOONGFORGE_ROBODOJO_CHUNK_OBS_RENDER_STRIDE", "1") or "0"))
_CHUNK_OBS_TAIL_RENDERS = max(0, int(os.environ.get("LOONGFORGE_ROBODOJO_CHUNK_OBS_TAIL_RENDERS", "0") or "0"))
_CHUNK_OBS_FLUSH_PASSES = max(0, int(os.environ.get("LOONGFORGE_ROBODOJO_CHUNK_OBS_FLUSH_PASSES", "0") or "0"))


def _load_nvtx():
    """``(push, pop)`` NVTX callables when ``LOONGFORGE_NVTX`` is set, else ``None``."""
    if os.environ.get("LOONGFORGE_NVTX", "").strip().lower() not in {"1", "true", "yes", "on"}:
        return None
    try:
        import nvtx

        return nvtx.push_range, nvtx.pop_range
    except ImportError:
        pass
    try:
        import torch

        return torch.cuda.nvtx.range_push, torch.cuda.nvtx.range_pop
    except ImportError:
        return None


_NVTX = _load_nvtx()


class _StageTimer:
    """Accumulate wall time and call counts per stage of one episode or batch."""

    def __init__(self):
        self.sec = {}
        self.calls = {}

    def timed(self, stage, fn, *args, **kwargs):
        """Call ``fn``, charging its wall time to ``stage`` (and marking it for NVTX)."""
        if _NVTX is not None:
            _NVTX[0](f"robodojo/{stage}")
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            self.sec[stage] = self.sec.get(stage, 0.0) + time.perf_counter() - start
            self.calls[stage] = self.calls.get(stage, 0) + 1
            if _NVTX is not None:
                _NVTX[1]()


def _process_start_epoch():
    """Start time of this process (epoch seconds) from ``/proc``; ``None`` when unavailable."""
    try:
        with open("/proc/self/stat") as handle:
            start_ticks = int(handle.read().rsplit(")", 1)[1].split()[19])
        with open("/proc/stat") as handle:
            btime = next(int(line.split()[1]) for line in handle if line.startswith("btime"))
        return btime + start_ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def _write_timing(timer, start_epoch, start, **extra):
    """Append one ``stage_timing`` line; a no-op unless the timing env var is set."""
    if not _TIMING_PATH:
        return
    record = {
        "pid": os.getpid(),
        "process_start_epoch": _process_start_epoch(),
        "episode_start_epoch": start_epoch,
        "episode_sec": time.perf_counter() - start,
        "stage_sec": timer.sec,
        "stage_calls": timer.calls,
        **extra,
    }
    with open(_TIMING_PATH, "a") as handle:
        handle.write(json.dumps(record) + "\n")


def _write_failed_timing(timer, start_epoch, start, error, **extra):
    """Best-effort append to ``<timing path>.failed.jsonl``, never the normal file."""
    if not _TIMING_PATH:
        return
    try:
        record = {
            "pid": os.getpid(),
            "process_start_epoch": _process_start_epoch(),
            "episode_start_epoch": start_epoch,
            "episode_sec": time.perf_counter() - start,
            "stage_sec": timer.sec,
            "stage_calls": timer.calls,
            "completed": False,
            "error_type": type(error).__name__,
            **extra,
        }
        with open(_TIMING_PATH + ".failed.jsonl", "a") as handle:
            handle.write(json.dumps(record) + "\n")
    except BaseException:
        # Even telemetry cancellation/exit must not mask the original loop failure.
        pass


def eval_one_episode(TASK_ENV, model_client):
    """Run one episode against the LoongForge bridge."""
    timer = _StageTimer()
    start_epoch, start = time.time(), time.perf_counter()
    timer.timed("policy_reset", model_client.call, func_name="reset")

    try:
        while not timer.timed("is_episode_end", TASK_ENV.is_episode_end):
            obs = timer.timed("get_obs", TASK_ENV.get_obs)
            while True:
                out = timer.timed("get_action", model_client.call, func_name="get_action", obs=obs)
                for action in out["actions"]:
                    timer.timed("take_action", TASK_ENV.take_action, action)
                per_action = out.get("end_check", "action") == "action"
                if (per_action and timer.timed("is_episode_end", TASK_ENV.is_episode_end)) or out["chunk_end"]:
                    break
                obs = timer.timed("get_obs", TASK_ENV.get_obs)
    except BaseException as error:
        _write_failed_timing(timer, start_epoch, start, error)
        raise

    _write_timing(timer, start_epoch, start)


def eval_one_episode_batch(TASK_ENV, model_client):
    """Run one batch of episodes (one per running env) against the LoongForge bridge."""
    timer = _StageTimer()
    start_epoch, start = time.time(), time.perf_counter()
    timer.timed("policy_reset", model_client.call, func_name="reset")
    n_envs = len(TASK_ENV.get_running_env_idx_list())

    try:
        while not timer.timed("is_episode_end", TASK_ENV.is_episode_end):
            env_idx_list = TASK_ENV.get_running_env_idx_list()
            obs_list = timer.timed("get_obs", TASK_ENV.get_obs_batch, env_idx_list)
            timer.timed("update_obs", model_client.call, func_name="update_obs_batch", obs=obs_list)
            actions = timer.timed("get_action", model_client.call, func_name="get_action_batch", obs=env_idx_list)

            chunk_size = len(actions[0])
            render_fn = (
                getattr(getattr(TASK_ENV, "obs_manager", None), "render_for_capture", None)
                if _CHUNK_START_OBS_ONLY
                else None
            )
            for action_idx in range(chunk_size):
                current_action_list = [env_actions[action_idx] for env_actions in actions]
                timer.timed("take_action", TASK_ENV.take_action_batch, current_action_list, env_idx_list)
                ended = timer.timed("is_episode_end", TASK_ENV.is_episode_end)
                if ended or action_idx + 1 == chunk_size:
                    if _CHUNK_START_OBS_ONLY and not ended and render_fn is not None and _CHUNK_OBS_FLUSH_PASSES > 0:
                        for _ in range(_CHUNK_OBS_FLUSH_PASSES):
                            timer.timed("flush_render", render_fn)
                    break
                running = set(TASK_ENV.get_running_env_idx_list())
                active_batch_idx = [i for i, env_idx in enumerate(env_idx_list) if env_idx in running]
                actions = [actions[i] for i in active_batch_idx]
                env_idx_list = [env_idx_list[i] for i in active_batch_idx]
                if _CHUNK_START_OBS_ONLY:
                    if render_fn is not None:
                        remaining = chunk_size - 1 - action_idx
                        should_render = (
                            (_CHUNK_OBS_RENDER_STRIDE > 0 and (action_idx + 1) % _CHUNK_OBS_RENDER_STRIDE == 0)
                            or (_CHUNK_OBS_TAIL_RENDERS > 0 and remaining <= _CHUNK_OBS_TAIL_RENDERS)
                        )
                        if should_render:
                            timer.timed("flush_render", render_fn)
                    continue
                obs_list = timer.timed("get_obs", TASK_ENV.get_obs_batch, env_idx_list)
                timer.timed("update_obs", model_client.call, func_name="update_obs_batch", obs=obs_list)
    except BaseException as error:
        _write_failed_timing(
            timer, start_epoch, start, error,
            n_envs=n_envs, chunk_start_obs_only=_CHUNK_START_OBS_ONLY,
        )
        raise

    _write_timing(timer, start_epoch, start, n_envs=n_envs, chunk_start_obs_only=_CHUNK_START_OBS_ONLY)
