# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""RoboCasa365 in-process MuJoCo EGL runner.

Runs one RoboCasa365 task or episode-chunk shard (``episodes_per_task`` episodes
starting at ``episode_offset``, sequentially with ``num_envs=1`` or lockstep with
``num_envs>1``) against a LoongForge policy server over WebSocket.

Supports LoongForge's parallel evaluation acceleration features:
- ``benchmark.episode_offset`` + ``benchmark.scene_snapshot_dir`` for bit-exact
  episode-level sharding under ``per_task`` seeding (and ``per_episode`` seeding).
- ``benchmark.skip_intra_chunk_obs`` to skip unread offscreen camera renders inside
  client-owned action chunks while keeping every policy observation exact.
- ``benchmark.sim_cpu_threads`` to cap OpenMP/BLAS/OpenCV/torch thread pools per
  sim worker when running many concurrent workers per GPU.

All ``robosuite`` / ``robocasa`` / ``gymnasium`` imports are deferred into
runtime functions so the orchestrator can import this module from the policy
server Python environment without requiring MuJoCo or RoboCasa installed there.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import random
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from loongforge.evaluation.embodied.adapters.robocasa365 import (
    ROBOCASA365_DEFAULT_CONTROL_HZ,
    ROBOCASA365_TASK_TO_SPLIT,
    RoboCasa365Adapter,
    get_robocasa365_horizon,
)
from loongforge.evaluation.embodied.metrics.results import (
    append_jsonl,
    write_suite_summary_csv,
    write_summary_csv,
)
from loongforge.evaluation.embodied.orchestrator.config import (
    build_rpc_payload,
    load_config,
    normalise_external_urls,
    parse_external_url,
)
from loongforge.evaluation.embodied.orchestrator.runners.robocasa365 import scene_snapshots
from loongforge.evaluation.embodied.orchestrator.runners.robocasa365.planning import (
    ensure_output_dir_split_consistent,
)
from loongforge.evaluation.embodied.orchestrator.runners import _common
from loongforge.evaluation.embodied.orchestrator.runners.robocasa365.runtime_patches import (
    apply_robocasa365_runtime_patches,
)
from loongforge.evaluation.embodied.transport import PolicyClient

_SCENE_SNAPSHOT_CACHE: Dict[Tuple[str, str, str, int], Tuple[List[Any], List[Any], List[Any]]] = {}


class _CheapImage:
    """Zero-filled camera sensor stand-in used when ``skip_intra_chunk_obs`` is active."""

    def __init__(
        self,
        shape: Tuple[int, ...],
        dtype: Any = np.uint8,
        modality: str = "image",
        name: str = "cheap_image",
    ) -> None:
        self._placeholder = np.zeros(shape, dtype=dtype)
        self.__modality__ = modality
        self.__name__ = name

    def __call__(self, obs_cache: Any = None) -> np.ndarray:
        return self._placeholder


def _apply_sim_cpu_threads(sim_cpu_threads: int) -> None:
    """Cap CPU thread pools for this sim worker when ``sim_cpu_threads > 0``."""
    n = int(sim_cpu_threads or 0)
    if n <= 0:
        return
    val = str(n)
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_MAX_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = val
    cv2_mod = sys.modules.get("cv2")
    if cv2_mod is not None and hasattr(cv2_mod, "setNumThreads"):
        try:
            cv2_mod.setNumThreads(n)
        except Exception:
            pass
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and hasattr(torch_mod, "set_num_threads"):
        try:
            torch_mod.set_num_threads(n)
        except Exception:
            pass


def _image_observables(gym_env: Any) -> List[Tuple[str, Any]]:
    """Return ``(name, observable)`` pairs for robosuite camera image/depth observables."""
    inner = getattr(gym_env, "unwrapped", gym_env)
    k_env = getattr(inner, "env", inner)
    observables = getattr(k_env, "_observables", None)
    if not isinstance(observables, dict):
        return []
    return [
        (name, observable)
        for name, observable in observables.items()
        if str(name).endswith("_image") or str(name).endswith("_depth")
    ]


def _set_camera_rendering(gym_env: Any, enabled: bool) -> None:
    """Swap robosuite camera sensors for zero-cost stand-ins (or restore them).

    Matches ``libero_runner._set_camera_rendering``: assigning ``_sensor``
    directly avoids ``set_sensor()``'s validation render, while keeping the
    observable active on its normal sampling schedule so every step feeding a
    policy request produces the exact camera frame of an unmodified run.
    """
    for name, observable in _image_observables(gym_env):
        real = getattr(observable, "_robocasa365_real_sensor", None)
        if enabled:
            if real is not None:
                observable._sensor = real
                observable._robocasa365_real_sensor = None
        elif real is None:
            shape = getattr(observable, "_data_shape", None)
            if not shape:
                cur = getattr(observable, "_current_observed_value", None)
                shape = tuple(np.asarray(cur).shape) if cur is not None else (256, 256, 3)
            dtype = np.float32 if str(name).endswith("_depth") else np.uint8
            real_sensor = observable._sensor
            observable._robocasa365_real_sensor = real_sensor
            observable._sensor = _CheapImage(
                tuple(shape),
                dtype=dtype,
                modality=str(getattr(real_sensor, "__modality__", "image")),
                name=str(getattr(real_sensor, "__name__", name)),
            )


def _scene_snapshot_states(
    directory: str, split: str, task_name: str, seed: int
) -> Tuple[List[Any], List[Any], List[Any]]:
    """Load and cache pre-reset RNG snapshots for one RoboCasa365 task."""
    key = (str(directory), str(split), str(task_name), int(seed))
    states = _SCENE_SNAPSHOT_CACHE.get(key)
    if states is None:
        path = scene_snapshots.robocasa365_snapshot_path(directory, split, task_name, seed)
        if not path.is_file():
            raise FileNotFoundError(
                f"scene snapshot {path} is missing. Generate it with "
                "`python -m loongforge.evaluation.embodied.orchestrator.runners.robocasa365.scene_snapshots "
                f"--tasks {task_name} --split {split} "
                f"--seed {seed} --episodes <E> --out {directory}` "
                "-- the --seed must match this run's seed."
            )
        states = scene_snapshots.load_robocasa365_snapshots(path)
        _SCENE_SNAPSHOT_CACHE[key] = states
    return states


def _write_standard_outputs(
    output_dir: str,
    records: List[Dict[str, Any]],
    *,
    append_results: bool = True,
) -> None:
    """Write standard JSONL and CSV result files for one evaluation shard."""
    out_dir = pathlib.Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_records = [_common.json_safe(record) for record in records]
    if append_results:
        for safe_record in safe_records:
            append_jsonl(out_dir / "results.jsonl", safe_record)
    write_summary_csv(out_dir / "summary.csv", safe_records)
    write_suite_summary_csv(out_dir / "suite_summary.csv", safe_records)


def _episode_id(task_name: str, split: str, episode_idx: int) -> str:
    """Stable globally unique episode id (task x split x episode_idx)."""
    return f"robocasa365/{split}/{task_name}/ep={episode_idx}"


def _make_gym_env(
    task_name: str,
    split: str,
    seed: Optional[int],
    enable_render: bool,
    cuda_visible_devices: str = "",
) -> Any:
    """Create one ``robocasa/<task_name>`` Gym environment under EGL."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    if cuda_visible_devices and "MUJOCO_EGL_DEVICE_ID" not in os.environ:
        first_gpu = str(cuda_visible_devices).split(",")[0].strip()
        if first_gpu.isdigit():
            os.environ["MUJOCO_EGL_DEVICE_ID"] = first_gpu
    import gymnasium as gym
    import robocasa  # noqa: F401  registers robocasa/* Gym environments
    import robosuite  # noqa: F401

    apply_robocasa365_runtime_patches()
    kwargs: Dict[str, Any] = {
        "split": split,
        "enable_render": bool(enable_render),
    }
    if seed is not None:
        kwargs["seed"] = int(seed)
    return gym.make(f"robocasa/{task_name}", **kwargs)


def _close_env(env: Any) -> None:
    """Safely close a RoboCasaGymEnv (and inner robosuite env) without masking errors."""
    if env is None:
        return
    try:
        inner = getattr(env, "unwrapped", env)
        if hasattr(inner, "env") and hasattr(inner.env, "close"):
            inner.env.close()
        env.close()
    except Exception:
        pass


def _resolve_horizon(args: argparse.Namespace) -> int:
    """Resolve episode step budget (official v1.0.1 horizon unless overridden)."""
    if int(args.max_steps) > 0:
        return int(args.max_steps)
    return get_robocasa365_horizon(args.task_name, fallback_to_pkg=True)


def _step_request_fn(
    *,
    adapter: RoboCasa365Adapter,
    payload_builder: Any,
    client: PolicyClient,
    stepper: _common.EpisodePolicyStepper,
    get_obs_fn: Callable[[], Dict[str, Any]],
    instruction: str,
    task_name: str,
    episode_id: str,
    episode_step: int,
):
    """Build the single-step inference request callable consumed by EpisodePolicyStepper."""

    def _request(_request_step: int) -> Tuple[Dict[str, Any], float]:
        obs = get_obs_fn()
        canonical_obs = adapter.obs_to_canonical(
            obs,
            {
                "instruction": instruction,
                "task_name": task_name,
                "episode_id": episode_id,
                "episode_step": episode_step,
            },
        )
        ctx = {
            "benchmark_name": "robocasa365",
            "task_name": task_name,
            "episode_id": episode_id,
            "episode_step": episode_step,
            "instruction": instruction,
        }
        request_start = time.perf_counter()
        response = client.predict_action(
            **build_rpc_payload(
                payload_builder,
                canonical_obs,
                ctx,
                disable_action_cache=stepper.disable_action_cache,
                return_action_chunk=stepper.return_action_chunk,
            )
        )
        latency_ms = (time.perf_counter() - request_start) * 1000.0
        if not response.get("ok", False):
            raise RuntimeError(f"Policy error: {response}")
        return response["data"], latency_ms

    return _request


def run_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    """Run ``episodes_per_task`` episodes of ``args.task_name`` against a policy server."""
    _apply_sim_cpu_threads(int(getattr(args, "sim_cpu_threads", 0) or 0))

    task_name = str(args.task_name)
    split = str(args.split or "pretrain").strip() or "pretrain"
    ensure_output_dir_split_consistent(args.output_dir, split)
    episodes_per_task = max(1, int(args.episodes_per_task))
    episode_offset = max(0, int(getattr(args, "episode_offset", 0) or 0))
    env_seed_mode = str(getattr(args, "env_seed_mode", "per_task") or "per_task").strip().lower()
    if env_seed_mode not in {"per_task", "per_episode"}:
        raise ValueError(
            f"env_seed_mode must be 'per_task' or 'per_episode', got {env_seed_mode!r}"
        )
    snapshot_dir = str(getattr(args, "scene_snapshot_dir", "") or "").strip()
    if env_seed_mode == "per_task" and episode_offset > 0 and not snapshot_dir:
        raise ValueError(
            f"episode_offset={episode_offset} under env_seed_mode='per_task' requires "
            "benchmark.scene_snapshot_dir so scenes are not replayed across shards."
        )
    num_envs = max(1, int(args.num_envs))
    base_seed = None if (args.seed is None or int(args.seed) < 0) else int(args.seed)
    terminate_on_success = bool(args.terminate_on_success)
    horizon = _resolve_horizon(args)
    task_split = ROBOCASA365_TASK_TO_SPLIT.get(task_name, "custom")

    if base_seed is not None:
        np.random.seed(base_seed)
        random.seed(base_seed)

    adapter = RoboCasa365Adapter(
        task_name=task_name,
        split=split,
        control_hz=int(args.control_hz),
    )
    payload_builder, action_decoder_key, action_decoder = _common.build_policy_stack(args, adapter)

    envs: List[Any] = []
    client: Optional[PolicyClient] = None
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl_path = out_dir / "results.jsonl"
    records: List[Dict[str, Any]] = []
    action_trace: List[Dict[str, Any]] = []
    server_metadata: Dict[str, Any] = {}
    start_time = time.time()

    try:
        client = PolicyClient(host=args.host, port=args.port)
        server_metadata = dict(client.metadata)
        chunk_steps = int(client.metadata.get("chunk_execute_steps") or 0)
        disable_action_cache = bool(
            getattr(args, "disable_action_cache", False)
            or getattr(payload_builder, "disable_action_cache", False)
        )
        return_action_chunk = bool(getattr(args, "return_action_chunk", True))
        skip_intra_obs = (
            bool(getattr(args, "skip_intra_chunk_obs", False))
            and chunk_steps > 1
            and return_action_chunk
            and not disable_action_cache
        )

        effective_num_envs = min(num_envs, episodes_per_task)
        for slot_idx in range(effective_num_envs):
            env_seed = None if base_seed is None else (base_seed + slot_idx)
            envs.append(
                _make_gym_env(
                    task_name=task_name,
                    split=split,
                    seed=env_seed,
                    enable_render=True,
                    cuda_visible_devices=str(getattr(args, "cuda_visible_devices", "") or ""),
                )
            )
        # Re-apply thread cap after cv2/robosuite/mujoco imports inside _make_gym_env.
        _apply_sim_cpu_threads(int(getattr(args, "sim_cpu_threads", 0) or 0))

        next_local_idx = 0
        while next_local_idx < episodes_per_task:
            batch_slots = min(effective_num_envs, episodes_per_task - next_local_idx)
            ep_indices = [episode_offset + next_local_idx + i for i in range(batch_slots)]
            local_indices = [next_local_idx + i for i in range(batch_slots)]
            next_local_idx += batch_slots

            ep_obs: List[Dict[str, Any]] = []
            ep_obs_rendered = [True] * batch_slots
            ep_ids: List[str] = []
            ep_instructions: List[str] = []
            ep_steppers: List[_common.EpisodePolicyStepper] = []
            ep_snapshot_paths: List[Optional[str]] = []
            ep_success = [False] * batch_slots
            ep_done = [False] * batch_slots
            ep_steps = [0] * batch_slots
            ep_t0 = [time.time()] * batch_slots

            for slot_i, ep_idx in enumerate(ep_indices):
                if skip_intra_obs:
                    _set_camera_rendering(envs[slot_i], True)
                snapshot_used: Optional[str] = None
                if env_seed_mode == "per_task" and snapshot_dir:
                    if base_seed is None:
                        raise ValueError("scene_snapshot_dir requires a non-negative seed")
                    env_rngs, np_states, py_states = _scene_snapshot_states(
                        snapshot_dir, split, task_name, base_seed
                    )
                    if ep_idx >= len(env_rngs):
                        raise RuntimeError(
                            f"scene snapshot for robocasa365/{split}/{task_name} has "
                            f"{len(env_rngs)} states but episode_idx={ep_idx} was requested"
                        )
                    scene_snapshots.apply_robocasa365_snapshot(
                        envs[slot_i], env_rngs[ep_idx], np_states[ep_idx], py_states[ep_idx]
                    )
                    snapshot_used = str(
                        scene_snapshots.robocasa365_snapshot_path(
                            snapshot_dir, split, task_name, base_seed
                        )
                    )
                    obs, _info = envs[slot_i].reset()
                elif env_seed_mode == "per_episode" and base_seed is not None:
                    ep_seed = base_seed + ep_idx
                    np.random.seed(ep_seed)
                    random.seed(ep_seed)
                    obs, _info = envs[slot_i].reset(seed=ep_seed)
                else:
                    obs, _info = envs[slot_i].reset()

                ep_id = _episode_id(task_name, split, ep_idx)
                instr = str(obs.get("annotation.human.task_description") or "")
                client.reset(ep_id)
                payload_builder.reset(ep_id)
                action_decoder.reset()
                stepper = _common.EpisodePolicyStepper(
                    chunk_steps=chunk_steps,
                    return_action_chunk=return_action_chunk,
                    disable_action_cache=disable_action_cache,
                    payload_builder=payload_builder,
                )
                ep_obs.append(obs)
                ep_obs_rendered[slot_i] = True
                ep_ids.append(ep_id)
                ep_instructions.append(instr)
                ep_steppers.append(stepper)
                ep_snapshot_paths.append(snapshot_used)
                ep_t0[slot_i] = time.time()

            for step_i in range(horizon):
                if all(ep_done):
                    break
                for slot_i in range(batch_slots):
                    if ep_done[slot_i]:
                        continue

                    def _get_obs(idx: int = slot_i) -> Dict[str, Any]:
                        if skip_intra_obs and not ep_obs_rendered[idx]:
                            _set_camera_rendering(envs[idx], True)
                            inner = getattr(envs[idx], "unwrapped", envs[idx])
                            if (
                                hasattr(inner, "env")
                                and hasattr(inner.env, "_get_observations")
                                and hasattr(inner, "get_observation")
                            ):
                                raw_obs = inner.env._get_observations(force_update=True)
                                ep_obs[idx] = inner.get_observation(raw_obs)
                            ep_obs_rendered[idx] = True
                        return ep_obs[idx]

                    decision = ep_steppers[slot_i].next_action(
                        _step_request_fn(
                            adapter=adapter,
                            payload_builder=payload_builder,
                            client=client,
                            stepper=ep_steppers[slot_i],
                            get_obs_fn=_get_obs,
                            instruction=ep_instructions[slot_i],
                            task_name=task_name,
                            episode_id=ep_ids[slot_i],
                            episode_step=step_i,
                        )
                    )
                    processed = action_decoder(decision.action, {"benchmark_name": "robocasa365"})
                    env_action = adapter.action_from_canonical({"actions": processed[0]})
                    if args.save_trace:
                        action_trace.append(
                            {
                                "episode_idx": ep_indices[slot_i],
                                "step": step_i,
                                "action_12d": np.asarray(processed[0]).tolist(),
                                "inference_latency_ms": decision.inference_latency_ms,
                            }
                        )
                    need_render = (not skip_intra_obs) or ep_steppers[slot_i]._consumer.needs_request(
                        ep_steppers[slot_i].disable_action_cache
                    )
                    if skip_intra_obs:
                        _set_camera_rendering(envs[slot_i], need_render)
                    next_obs, _reward, _terminated, _truncated, info = envs[slot_i].step(env_action)
                    ep_obs[slot_i] = next_obs
                    ep_obs_rendered[slot_i] = need_render
                    ep_steps[slot_i] = step_i + 1
                    step_success = bool(info.get("success", False))
                    if step_success:
                        ep_success[slot_i] = True
                        if terminate_on_success:
                            ep_done[slot_i] = True

            batch_end = time.time()
            for slot_i, ep_idx in enumerate(ep_indices):
                succ = bool(ep_success[slot_i])
                record = {
                    "benchmark": "robocasa365",
                    "task_suite": task_split,
                    "task_id": 0,
                    "episode_idx": ep_idx,
                    "episode_id": ep_ids[slot_i],
                    "task_description": ep_instructions[slot_i],
                    "env_name": task_name,
                    "env_split": split,
                    "task_split": task_split,
                    "robot_setup": "panda_omron",
                    "seed": base_seed,
                    "success": int(succ),
                    "steps": int(ep_steps[slot_i]),
                    "horizon": int(horizon),
                    "failure_reason": None if succ else "not_successful_within_max_steps",
                    "episode_time_sec": batch_end - ep_t0[slot_i],
                    "action_decoder_key": action_decoder_key,
                    "scene_snapshot": ep_snapshot_paths[slot_i],
                    "server_metadata": server_metadata,
                }
                records.append(record)
                if not args.save_trace:
                    append_jsonl(results_jsonl_path, _common.json_safe(record))
                print(
                    f"[robocasa365] {task_name} ep={ep_idx + 1} "
                    f"(shard {local_indices[slot_i] + 1}/{episodes_per_task}) "
                    f"success={int(succ)} steps={int(ep_steps[slot_i])}/{horizon} "
                    f"({record['episode_time_sec']:.1f}s)",
                    flush=True,
                )
    finally:
        if client is not None:
            client.close()
        for env in envs:
            _close_env(env)
        envs.clear()
        gc.collect()

    trace_path = None
    if args.save_trace:
        trace_path = _common.write_trace_json(
            action_trace,
            pathlib.Path(args.output_dir) / "artifacts" / "robocasa365" / task_name / "trace.json",
        )
        for record in records:
            record["trace_path"] = trace_path

    elapsed = time.time() - start_time
    if not records:
        raise RuntimeError(f"RoboCasa365 task {task_name!r} produced no episode results")
    _write_standard_outputs(args.output_dir, records, append_results=bool(args.save_trace))
    return {
        "benchmark": "robocasa365",
        "task_name": task_name,
        "task_suite": task_split,
        "split": split,
        "episodes": len(records),
        "successes": sum(int(r["success"]) for r in records),
        "success_rate": sum(int(r["success"]) for r in records) / len(records),
        "horizon": horizon,
        "episode_ids": [r["episode_id"] for r in records],
        "wall_time_sec": elapsed,
    }


def _apply_config(args: argparse.Namespace, config: Dict[str, Any]) -> argparse.Namespace:
    """Apply YAML config sections to parsed runner arguments."""
    benchmark = config.get("benchmark") or {}
    server = config.get("server") or {}
    run = config.get("run") or {}
    if not isinstance(benchmark, dict) or not isinstance(server, dict) or not isinstance(run, dict):
        raise ValueError("benchmark, server, and run sections must be mappings")

    mapping = [
        (benchmark, "task_name", "task_name"),
        (benchmark, "split", "split"),
        (benchmark, "episodes_per_task", "episodes_per_task"),
        (benchmark, "episode_offset", "episode_offset"),
        (benchmark, "env_seed_mode", "env_seed_mode"),
        (benchmark, "scene_snapshot_dir", "scene_snapshot_dir"),
        (benchmark, "num_envs", "num_envs"),
        (benchmark, "max_steps", "max_steps"),
        (benchmark, "control_hz", "control_hz"),
        (benchmark, "terminate_on_success", "terminate_on_success"),
        (benchmark, "return_action_chunk", "return_action_chunk"),
        (benchmark, "skip_intra_chunk_obs", "skip_intra_chunk_obs"),
        (benchmark, "sim_cpu_threads", "sim_cpu_threads"),
        (server, "host", "host"),
        (server, "port", "port"),
        (server, "random_init", "random_init"),
        (run, "seed", "seed"),
        (run, "output_dir", "output_dir"),
        (run, "cuda_visible_devices", "cuda_visible_devices"),
        (run, "save_trace", "save_trace"),
        (run, "disable_action_cache", "disable_action_cache"),
        (run, "return_action_chunk", "return_action_chunk"),
    ]
    for section, key, attr in mapping:
        value = section.get(key) if isinstance(section, dict) else None
        if value is not None:
            setattr(args, attr, value)
    if benchmark.get("seed") is not None:
        args.seed = int(benchmark["seed"])
    external_urls = normalise_external_urls(config)
    if external_urls:
        args.host, args.port = parse_external_url(external_urls[0])
    return args


def build_argparser() -> argparse.ArgumentParser:
    """Build CLI arguments for the RoboCasa365 runner."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=61080)
    parser.add_argument("--task-name", default="")
    parser.add_argument("--split", default="pretrain", choices=["pretrain", "target", "all"])
    parser.add_argument("--episodes-per-task", type=int, default=50)
    parser.add_argument("--episode-offset", type=int, default=0)
    parser.add_argument("--env-seed-mode", default="per_task", choices=["per_task", "per_episode"])
    parser.add_argument("--scene-snapshot-dir", default="")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--control-hz", type=int, default=ROBOCASA365_DEFAULT_CONTROL_HZ)
    parser.add_argument("--max-steps", type=int, default=0, help="0 = official RoboCasa365 v1.0.1 horizon")
    parser.add_argument("--terminate-on-success", dest="terminate_on_success", action="store_true", default=True)
    parser.add_argument("--no-terminate-on-success", dest="terminate_on_success", action="store_false")
    parser.add_argument("--disable-action-cache", action="store_true")
    parser.add_argument("--return-action-chunk", action="store_true", default=True)
    parser.add_argument("--skip-intra-chunk-obs", dest="skip_intra_chunk_obs", action="store_true", default=False)
    parser.add_argument("--no-skip-intra-chunk-obs", dest="skip_intra_chunk_obs", action="store_false")
    parser.add_argument("--sim-cpu-threads", type=int, default=0)
    parser.add_argument("--cuda-visible-devices", default="")
    parser.add_argument("--save-trace", action="store_true")
    parser.add_argument("--output-dir", default="/tmp/loongforge_eval/robocasa365")
    return parser


def main() -> None:
    """Run a RoboCasa365 task shard from command-line arguments."""
    args = build_argparser().parse_args()
    if args.config:
        args.raw_config = load_config(args.config)
        args = _apply_config(args, args.raw_config)
    _apply_sim_cpu_threads(int(getattr(args, "sim_cpu_threads", 0) or 0))
    result = run_evaluation(args)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
