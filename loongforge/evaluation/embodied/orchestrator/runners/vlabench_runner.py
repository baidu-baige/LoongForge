# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VLABench in-process MuJoCo/dm_control EGL runner.

Runs one VLABench ``(track, task_name)`` shard (``episodes_per_task`` episodes
starting at ``episode_offset``) against a LoongForge policy server over WebSocket.

Parallel evaluation acceleration features:
- Deterministic episode-slice sharding via ``benchmark.episode_offset`` against
  VLABench's pre-generated ``configs/evaluation/tracks/<track>.json`` configs.
- ``benchmark.skip_intra_chunk_obs`` to skip unused MuJoCo camera renders during
  open-loop chunk execution while preserving identical replan observations.
- ``benchmark.selective_rgb_only`` to render only active RGB cameras ``(0, 2, 3)``
  instead of all 4 cameras × (RGB + depth + segmentation).
- ``benchmark.sim_cpu_threads`` to cap OpenMP/BLAS/OpenCV/torch thread pools per
  worker under high concurrency.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import gc
import json
import logging
import os
import pathlib
import random
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from loongforge.evaluation.embodied.adapters.vlabench import (
    DEFAULT_INTENTION_THRESHOLD,
    DEFAULT_SUBSTEP_TOLERANCE,
    VLABENCH_ACTIVE_CAMERA_IDS,
    VLABenchAdapter,
    capture_vlabench_obs,
    decode_action_chunk,
    load_track_episode_configs,
    resolve_task_max_episode_length,
    resolve_vlabench_root,
    step_ee_target,
)
from loongforge.evaluation.embodied.metrics.results import (
    append_jsonl,
    write_suite_summary_csv,
    write_summary_csv,
)
from loongforge.evaluation.embodied.metrics.vlabench_report import (
    format_markdown,
    load_records,
    summarize_vlabench,
)
from loongforge.evaluation.embodied.orchestrator.config import (
    build_rpc_payload,
    load_config,
    normalise_external_urls,
    parse_external_url,
)
from loongforge.evaluation.embodied.orchestrator.runners import _common
from loongforge.evaluation.embodied.orchestrator.runners.vlabench.planning import (
    resolve_vlabench_task_id,
    resolve_vlabench_work_items,
)
from loongforge.evaluation.embodied.transport import PolicyClient

logger = logging.getLogger(__name__)

_LOCAL_FS_OS_ERRORS = (FileNotFoundError, IsADirectoryError, NotADirectoryError, PermissionError)


class PolicyRPCError(RuntimeError):
    """Raised on policy server/transport failures (reset error, disconnect, mismatch)."""


def _is_simulator_physics_error(exc: BaseException) -> bool:
    """Return True only for expected MuJoCo/dm_control physics instabilities."""
    for cls in type(exc).__mro__:
        if cls.__name__ == "PhysicsError" and cls.__module__.startswith("dm_control"):
            return True
    return False


def _is_websocket_exception(exc: BaseException) -> bool:
    for cls in type(exc).__mro__:
        if cls.__name__ in ("ConnectionClosed", "WebSocketException") and cls.__module__.startswith("websockets"):
            return True
    return False


def _rpc_call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke a PolicyClient RPC method and normalize transport/protocol failures to PolicyRPCError."""
    try:
        return fn(*args, **kwargs)
    except PolicyRPCError:
        raise
    except _LOCAL_FS_OS_ERRORS:
        raise
    except (TimeoutError, ConnectionError, OSError, RuntimeError) as exc:
        raise PolicyRPCError(f"Policy RPC call failed: {type(exc).__name__}: {exc}") from exc
    except Exception as exc:
        if _is_websocket_exception(exc):
            raise PolicyRPCError(f"Policy RPC websocket failed: {type(exc).__name__}: {exc}") from exc
        raise


def _resolve_connect_timeout_sec(args: argparse.Namespace) -> float:
    raw = getattr(args, "server_connect_timeout_sec", 300.0)
    if raw is None or float(raw) <= 0.0:
        return 300.0
    return float(raw)


def _resolve_call_timeout_sec(args: argparse.Namespace) -> Optional[float]:
    raw_ms = getattr(args, "policy_call_timeout_ms", 0.0)
    if raw_ms is None or float(raw_ms) <= 0.0:
        return None
    return float(raw_ms) / 1000.0


def _rpc_reset(client: Any, episode_id: str, timeout_sec: Optional[float]) -> Any:
    if timeout_sec is not None and hasattr(client, "request"):
        return _rpc_call(client.request, "reset", {"episode_id": episode_id}, timeout=timeout_sec)
    return _rpc_call(client.reset, episode_id)


def _rpc_infer(client: Any, payload: Dict[str, Any], timeout_sec: Optional[float]) -> Any:
    if timeout_sec is not None and hasattr(client, "request"):
        return _rpc_call(client.request, "infer", payload, timeout=timeout_sec)
    return _rpc_call(client.predict_action, **payload)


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
    try:
        import threadpoolctl

        threadpoolctl.threadpool_limits(limits=n)
    except Exception:
        pass


def _infer_action_mode(args: argparse.Namespace) -> str:
    explicit = str(getattr(args, "action_mode", "") or "").strip().lower()
    if explicit and explicit != "auto":
        return explicit
    raw_cfg = getattr(args, "raw_config", {}) or {}
    model_type = str((raw_cfg.get("model") or {}).get("model_type") or "").strip().lower()
    if model_type == "xvla":
        return "xvla_ee6d"
    if model_type == "pi05":
        return "openpi_delta_ee"
    return "ee_euler"


def _infer_max_substeps(args: argparse.Namespace, action_mode: str) -> int:
    val = int(getattr(args, "max_substeps", 0) or 0)
    if val > 0:
        return val
    return 10 if action_mode == "xvla_ee6d" else 1


def _episode_id(track: str, task_name: str, episode_idx: int) -> str:
    prefix = f"{track}__{task_name}" if track else task_name
    return f"vlabench__{prefix}__ep{episode_idx:04d}"


def _build_episode_record(
    *,
    episode_id: str,
    track: str,
    task_id: int,
    task_name: str,
    episode_idx: int,
    success: bool,
    max_steps: int,
    action_mode: str,
    intention_score: float = 0.0,
    progress_score: float = 0.0,
    steps: int = 0,
    wall_time_sec: float = 0.0,
    render_calls: int = 0,
    policy_calls: int = 0,
    avg_policy_latency_ms: float = 0.0,
    avg_inference_latency_ms: Optional[float] = None,
    failure_reason: Optional[str] = None,
    error: str = "",
) -> Dict[str, Any]:
    """Build a standardized VLABench episode record compatible with ``metrics/results.py``."""
    resolved_suite = track or "custom"
    e2e_ms = float(avg_policy_latency_ms)
    infer_ms = e2e_ms if avg_inference_latency_ms is None else float(avg_inference_latency_ms)
    resolved_failure = None if success else (failure_reason or "not_successful_within_max_steps")
    return {
        "episode_id": episode_id,
        "benchmark": "vlabench",
        "track": resolved_suite,
        "task_suite": resolved_suite,
        "task_id": int(task_id),
        "task_name": task_name,
        "env_name": f"{track}/{task_name}" if track else task_name,
        "episode_idx": int(episode_idx),
        "episode_index": int(episode_idx),
        "success": bool(success),
        "failure_reason": resolved_failure,
        "intention_score": float(intention_score),
        "progress_score": float(progress_score),
        "steps": int(steps),
        "max_steps": int(max_steps),
        "wall_time_sec": float(wall_time_sec),
        "render_calls": int(render_calls),
        "policy_calls": int(policy_calls),
        "avg_inference_latency_ms": infer_ms,
        "avg_e2e_latency_ms": e2e_ms,
        "avg_policy_latency_ms": e2e_ms,
        "action_mode": action_mode,
        "error": str(error),
    }


def _write_standard_outputs(
    output_dir: str,
    records: List[Dict[str, Any]],
    *,
    append_results: bool = True,
    reference_name: str = "",
) -> Dict[str, Any]:
    out_path = pathlib.Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if append_results:
        for rec in records:
            append_jsonl(out_path / "results.jsonl", rec)
    write_summary_csv(out_path / "summary.csv", records)
    write_suite_summary_csv(out_path / "suite_summary.csv", records)
    summary = summarize_vlabench(records, reference_name=reference_name or None)
    (out_path / "vlabench_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_path / "vlabench_report.md").write_text(format_markdown(summary), encoding="utf-8")
    return summary


def run_single_episode(
    env: Any,
    *,
    request_chunk_fn: Callable[[Dict[str, Any], Dict[str, Any]], Tuple[np.ndarray, float]],
    action_mode: str,
    max_steps: int,
    max_substeps: int,
    tolerance: float,
    intention_score_threshold: float,
    skip_intra_chunk_obs: bool = True,
    selective_rgb_only: bool = True,
    save_video: bool = False,
    camera_ids: Tuple[int, ...] = VLABENCH_ACTIVE_CAMERA_IDS,
) -> Dict[str, Any]:
    """Execute one VLABench episode with optional intra-chunk render skipping.

    Exposed as a pure function taking ``env`` and ``request_chunk_fn`` so unit
    tests can verify exact render counts, chunk decoding, and early termination
    without a MuJoCo installation.
    """
    t0 = time.perf_counter()
    robot_frame = np.asarray(env.get_robot_frame_position(), dtype=np.float64).reshape(3)
    action_queue: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    frames_to_save: List[np.ndarray] = []
    latencies_ms: List[float] = []
    render_calls = 0
    policy_calls = 0
    success = False
    step_idx = 0

    use_selective = bool(selective_rgb_only) and not bool(save_video)

    while step_idx < max_steps:
        need_policy = len(action_queue) == 0
        need_obs = need_policy or (not skip_intra_chunk_obs) or bool(save_video)

        canonical: Optional[Dict[str, Any]] = None
        if need_obs:
            canonical, rgb_all = capture_vlabench_obs(
                env,
                selective_rgb_only=use_selective,
                camera_ids=camera_ids,
                robot_frame=robot_frame,
            )
            render_calls += 1
            if save_video and rgb_all is not None:
                frames_to_save.append(rgb_all)

        if need_policy:
            assert canonical is not None
            state_raw = canonical["state_raw"]
            chunk_start_pose6 = np.concatenate(
                [
                    np.asarray(state_raw["ee_pos_rel"], dtype=np.float64).reshape(3),
                    np.asarray(state_raw["ee_euler_xyz"], dtype=np.float64).reshape(3),
                ]
            )
            raw_chunk, latency_ms = request_chunk_fn(
                canonical,
                {
                    "benchmark_name": "vlabench",
                    "action_mode": action_mode,
                    "robot_frame": robot_frame,
                    "chunk_start_pose6": chunk_start_pose6,
                    "step": step_idx,
                },
            )
            policy_calls += 1
            latencies_ms.append(float(latency_ms))
            decoded = decode_action_chunk(
                raw_chunk,
                action_mode=action_mode,
                chunk_start_pose6=chunk_start_pose6,
                robot_frame=robot_frame,
            )
            if not decoded:
                raise PolicyRPCError("Policy returned empty action chunk")
            action_queue.extend(decoded)

        world_pos, target_euler, gripper_state = action_queue.pop(0)
        if step_ee_target(
            env,
            world_pos,
            target_euler,
            gripper_state,
            max_substeps=max_substeps,
            tolerance=tolerance,
        ):
            success = True
            step_idx += 1
            break
        step_idx += 1

    intention_score = float(env.get_intention_score(threshold=intention_score_threshold))
    progress_score = float(env.get_task_progress())
    elapsed = time.perf_counter() - t0
    return {
        "success": bool(success),
        "steps": int(step_idx),
        "intention_score": intention_score,
        "progress_score": progress_score,
        "wall_time_sec": float(elapsed),
        "render_calls": int(render_calls),
        "policy_calls": int(policy_calls),
        "avg_policy_latency_ms": float(sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0,
        "frames": frames_to_save,
    }


def _make_policy_chunk_fn(
    client: PolicyClient,
    payload_builder: Any,
    action_decoder: Any,
    *,
    episode_id: str,
    disable_action_cache: bool,
    return_action_chunk: bool,
    inference_latencies_out: Optional[List[float]] = None,
    call_timeout_sec: Optional[float] = None,
) -> Callable[[Dict[str, Any], Dict[str, Any]], Tuple[np.ndarray, float]]:
    def _request(canonical_obs: Dict[str, Any], ctx: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        rpc_ctx = dict(ctx)
        rpc_ctx.setdefault("episode_id", episode_id)
        rpc_ctx.setdefault("episode_step", int(ctx.get("step", 0)))
        payload = build_rpc_payload(
            payload_builder,
            canonical_obs,
            rpc_ctx,
            disable_action_cache=disable_action_cache,
            return_action_chunk=return_action_chunk,
        )
        response = _rpc_infer(client, payload, call_timeout_sec)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if not isinstance(response, Mapping) or not response.get("ok", False):
            raise PolicyRPCError(f"Policy server error: {response}")
        data = response.get("data") or {}
        if inference_latencies_out is not None and data.get("inference_latency_ms") is not None:
            inference_latencies_out.append(float(data["inference_latency_ms"]))
        if "actions" in data and data["actions"] is not None:
            arr = np.asarray(data["actions"], dtype=np.float64)
        elif "action" in data and data["action"] is not None:
            arr = np.asarray(data["action"], dtype=np.float64)
        else:
            raise PolicyRPCError(f"Policy response missing 'actions'/'action': {list(data.keys())}")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        decoded = np.asarray(action_decoder(arr, ctx), dtype=np.float64)
        if decoded.ndim == 1:
            decoded = decoded.reshape(1, -1)
        return decoded, latency_ms

    return _request


def run_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    """Run one VLABench ``(track, task_name)`` shard against a LoongForge policy server."""
    _apply_sim_cpu_threads(int(getattr(args, "sim_cpu_threads", 0) or 0))
    os.environ.setdefault("MUJOCO_GL", "egl")
    cuda_vis = str(getattr(args, "cuda_visible_devices", "") or "").strip()
    if cuda_vis and "MUJOCO_EGL_DEVICE_ID" not in os.environ:
        first_gpu = cuda_vis.split(",")[0].strip()
        if first_gpu.isdigit():
            os.environ["MUJOCO_EGL_DEVICE_ID"] = first_gpu

    vlabench_root = resolve_vlabench_root(str(getattr(args, "vlabench_root", "") or ""))
    if vlabench_root:
        os.environ["VLABENCH_ROOT"] = vlabench_root

    # Deferred simulator imports so policy-server environments do not need VLABench installed.
    from VLABench.envs import load_env
    import VLABench.robots  # noqa: F401
    import VLABench.tasks  # noqa: F401

    _apply_sim_cpu_threads(int(getattr(args, "sim_cpu_threads", 0) or 0))

    track = str(getattr(args, "track", "") or "").strip()
    task_name = str(getattr(args, "task_name", "") or "").strip()
    if not task_name:
        raise ValueError("VLABench runner requires benchmark.task_name / --task-name")

    action_mode = _infer_action_mode(args)
    max_substeps = _infer_max_substeps(args, action_mode)
    tolerance = float(getattr(args, "tolerance", DEFAULT_SUBSTEP_TOLERANCE))
    intention_threshold = float(getattr(args, "intention_score_threshold", DEFAULT_INTENTION_THRESHOLD))
    max_steps = resolve_task_max_episode_length(
        task_name,
        vlabench_root=vlabench_root,
        max_steps_override=int(getattr(args, "max_steps", 0) or 0),
    )
    eval_unseen = bool(getattr(args, "eval_unseen", False))
    skip_intra_obs = bool(getattr(args, "skip_intra_chunk_obs", True))
    selective_rgb_only = bool(getattr(args, "selective_rgb_only", True))
    save_video = bool(getattr(args, "save_video", False))
    base_seed = int(getattr(args, "seed", 42))

    episode_configs_for_task: Optional[List[Any]] = None
    track_tasks: Optional[List[str]] = None
    if track:
        track_data = load_track_episode_configs(track, vlabench_root=vlabench_root)
        if task_name not in track_data:
            raise ValueError(f"Task {task_name!r} not found in track {track!r}")
        track_tasks = list(track_data.keys())
        episode_configs_for_task = list(track_data[task_name])

    raw_task_id = getattr(args, "task_id", None)
    task_id = (
        int(raw_task_id)
        if raw_task_id is not None
        else resolve_vlabench_task_id(task_name, track_tasks=track_tasks)
    )
    max_retries = max(0, int(getattr(args, "max_retries", 0) or 0))

    episode_offset = max(0, int(getattr(args, "episode_offset", 0) or 0))
    requested_eps = int(getattr(args, "episodes_per_task", 0) or 0)
    if episode_configs_for_task is not None:
        remaining = max(0, len(episode_configs_for_task) - episode_offset)
        n_episodes = min(requested_eps, remaining) if requested_eps > 0 else remaining
    else:
        n_episodes = requested_eps if requested_eps > 0 else 50

    adapter = VLABenchAdapter(
        action_mode=action_mode,
        max_steps=max_steps,
        max_substeps=max_substeps,
        tolerance=tolerance,
        intention_score_threshold=intention_threshold,
    )
    payload_builder, _decoder_key, action_decoder = _common.build_policy_stack(args, adapter)

    out_path = pathlib.Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results_jsonl = out_path / "results.jsonl"

    connect_timeout_sec = _resolve_connect_timeout_sec(args)
    call_timeout_sec = _resolve_call_timeout_sec(args)
    client = PolicyClient(host=args.host, port=int(args.port), timeout=connect_timeout_sec)
    records: List[Dict[str, Any]] = []
    t_wall0 = time.perf_counter()

    try:
        for local_i in range(n_episodes):
            ep_idx = episode_offset + local_i
            ep_id = _episode_id(track, task_name, ep_idx)
            ep_cfg = episode_configs_for_task[ep_idx] if episode_configs_for_task is not None else None

            record: Optional[Dict[str, Any]] = None
            frames_for_video: List[np.ndarray] = []
            for attempt in range(max_retries + 1):
                env = None
                infer_latencies_ms: List[float] = []
                try:
                    if ep_cfg is None:
                        ep_seed = base_seed + ep_idx
                        np.random.seed(ep_seed)
                        random.seed(ep_seed)
                        env = load_env(task_name, random_init=True, eval=eval_unseen, run_mode="eval")
                    else:
                        env = load_env(
                            task_name,
                            episode_config=ep_cfg,
                            random_init=False,
                            eval=eval_unseen,
                            run_mode="eval",
                        )
                    env.reset()
                    reset_resp = _rpc_reset(client, ep_id, call_timeout_sec)
                    if isinstance(reset_resp, Mapping) and not reset_resp.get("ok", False):
                        raise PolicyRPCError(f"Policy server reset error: {reset_resp}")
                    payload_builder.reset(ep_id)
                    action_decoder.reset()

                    request_fn = _make_policy_chunk_fn(
                        client,
                        payload_builder,
                        action_decoder,
                        episode_id=ep_id,
                        disable_action_cache=bool(getattr(args, "disable_action_cache", False)),
                        return_action_chunk=bool(getattr(args, "return_action_chunk", True)),
                        inference_latencies_out=infer_latencies_ms,
                        call_timeout_sec=call_timeout_sec,
                    )
                    ep_res = run_single_episode(
                        env,
                        request_chunk_fn=request_fn,
                        action_mode=action_mode,
                        max_steps=max_steps,
                        max_substeps=max_substeps,
                        tolerance=tolerance,
                        intention_score_threshold=intention_threshold,
                        skip_intra_chunk_obs=skip_intra_obs,
                        selective_rgb_only=selective_rgb_only,
                        save_video=save_video,
                    )
                    avg_infer_ms = (
                        float(sum(infer_latencies_ms) / len(infer_latencies_ms))
                        if infer_latencies_ms
                        else float(ep_res["avg_policy_latency_ms"])
                    )
                    record = _build_episode_record(
                        episode_id=ep_id,
                        track=track,
                        task_id=task_id,
                        task_name=task_name,
                        episode_idx=ep_idx,
                        success=bool(ep_res["success"]),
                        max_steps=max_steps,
                        action_mode=action_mode,
                        intention_score=float(ep_res["intention_score"]),
                        progress_score=float(ep_res["progress_score"]),
                        steps=int(ep_res["steps"]),
                        wall_time_sec=float(ep_res["wall_time_sec"]),
                        render_calls=int(ep_res["render_calls"]),
                        policy_calls=int(ep_res["policy_calls"]),
                        avg_policy_latency_ms=float(ep_res["avg_policy_latency_ms"]),
                        avg_inference_latency_ms=avg_infer_ms,
                    )
                    frames_for_video = ep_res.get("frames") or []
                    break
                except PolicyRPCError as exc:
                    try:
                        client.close()
                    except Exception:
                        pass
                    if attempt < max_retries:
                        logger.warning(
                            "Transient policy RPC failure on %s (attempt %d/%d): %s; reconnecting",
                            ep_id,
                            attempt + 1,
                            max_retries + 1,
                            exc,
                        )
                        client = PolicyClient(host=args.host, port=int(args.port), timeout=connect_timeout_sec)
                        continue
                    raise
                except Exception as exc:
                    # Only expected dm_control PhysicsError (e.g. mjWARN_BADQACC) is
                    # recorded under upstream VLABench skip semantics; config, decoding,
                    # and code errors fail fast instead of being masked as sim failures.
                    if not _is_simulator_physics_error(exc):
                        raise
                    record = _build_episode_record(
                        episode_id=ep_id,
                        track=track,
                        task_id=task_id,
                        task_name=task_name,
                        episode_idx=ep_idx,
                        success=False,
                        max_steps=max_steps,
                        action_mode=action_mode,
                        failure_reason="physics_error",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    break
                finally:
                    if env is not None:
                        try:
                            env.close()
                        except Exception:
                            pass
                    gc.collect()

            assert record is not None
            if save_video and frames_for_video:
                try:
                    import mediapy

                    vid_dir = out_path / "videos" / (track or "custom") / task_name
                    vid_dir.mkdir(parents=True, exist_ok=True)
                    grid_frames = [
                        np.vstack([np.hstack(frame[:2]), np.hstack(frame[2:4])])
                        for frame in frames_for_video
                    ]
                    vid_path = vid_dir / (
                        f"ep{ep_idx:04d}_success_{record['success']}_prog_{record['progress_score']:.2f}.mp4"
                    )
                    mediapy.write_video(str(vid_path), grid_frames, fps=10)
                except Exception as vid_exc:
                    logger.warning("Failed to write VLABench video for %s: %s", ep_id, vid_exc)

            records.append(record)
            append_jsonl(results_jsonl, record)
    finally:
        client.close()

    _write_standard_outputs(args.output_dir, records, append_results=False)
    elapsed_wall = time.perf_counter() - t_wall0
    n_rec = len(records)
    succ = sum(int(r["success"]) for r in records)
    return {
        "benchmark": "vlabench",
        "track": track or "custom",
        "task_name": task_name,
        "episode_offset": episode_offset,
        "episodes": n_rec,
        "successes": succ,
        "success_rate": (succ / n_rec) if n_rec else 0.0,
        "avg_intention_score": (sum(float(r["intention_score"]) for r in records) / n_rec) if n_rec else 0.0,
        "avg_progress_score": (sum(float(r["progress_score"]) for r in records) / n_rec) if n_rec else 0.0,
        "wall_time_sec": elapsed_wall,
    }


def run_from_config(config: Dict[str, Any], config_path: str = "") -> Dict[str, Any]:
    """Run one VLABench shard or a sequential ``(track, task)`` list from a YAML dict.

    Always delegates work-item resolution to :func:`resolve_vlabench_work_items` so
    serial and parallel (``plan_vlabench``) runs evaluate the exact same episode set.
    """
    args = build_argparser().parse_args([])
    args = _apply_config(args, config)
    args.config = config_path
    args.raw_config = config

    work_items = resolve_vlabench_work_items(config)
    if not work_items:
        raise ValueError("VLABench requires benchmark.task_name, benchmark.tasks, or benchmark.track(s)")

    if len(work_items) == 1:
        args.track, args.task_name, count = work_items[0]
        if count > 0:
            args.episodes_per_task = count
        return run_evaluation(args)

    runs = []
    for track, task, count in work_items:
        item_args = argparse.Namespace(**vars(args))
        item_args.track = track
        item_args.task_name = task
        item_args.task_id = None
        if count > 0:
            item_args.episodes_per_task = count
        runs.append(run_evaluation(item_args))

    all_records = load_records(pathlib.Path(args.output_dir))
    if all_records:
        _write_standard_outputs(args.output_dir, all_records, append_results=False)
    total_eps = sum(int(item["episodes"]) for item in runs)
    total_succ = sum(int(item["successes"]) for item in runs)
    return {
        "benchmark": "vlabench",
        "episodes": total_eps,
        "successes": total_succ,
        "success_rate": (total_succ / total_eps) if total_eps else 0.0,
        "runs": runs,
    }


def _apply_config(args: argparse.Namespace, config: Dict[str, Any]) -> argparse.Namespace:
    """Apply YAML config sections to parsed VLABench runner arguments."""
    benchmark = config.get("benchmark") or {}
    server = config.get("server") or {}
    run = config.get("run") or {}
    timeouts = config.get("timeouts") or {}
    env_cfg = config.get("env") or {}
    if (
        not isinstance(benchmark, dict)
        or not isinstance(server, dict)
        or not isinstance(run, dict)
        or not isinstance(timeouts, dict)
    ):
        raise ValueError("benchmark, server, run, and timeouts sections must be mappings")

    mapping = [
        (benchmark, "track", "track"),
        (benchmark, "suite", "track"),
        (benchmark, "task_name", "task_name"),
        (benchmark, "task_id", "task_id"),
        (benchmark, "episodes_per_task", "episodes_per_task"),
        (benchmark, "episode_offset", "episode_offset"),
        (benchmark, "max_steps", "max_steps"),
        (benchmark, "max_substeps", "max_substeps"),
        (benchmark, "tolerance", "tolerance"),
        (benchmark, "intention_score_threshold", "intention_score_threshold"),
        (benchmark, "action_mode", "action_mode"),
        (benchmark, "eval_unseen", "eval_unseen"),
        (benchmark, "skip_intra_chunk_obs", "skip_intra_chunk_obs"),
        (benchmark, "selective_rgb_only", "selective_rgb_only"),
        (benchmark, "save_video", "save_video"),
        (benchmark, "sim_cpu_threads", "sim_cpu_threads"),
        (benchmark, "vlabench_root", "vlabench_root"),
        (benchmark, "return_action_chunk", "return_action_chunk"),
        (server, "host", "host"),
        (server, "port", "port"),
        (server, "connect_timeout_sec", "server_connect_timeout_sec"),
        (timeouts, "policy_call_ms", "policy_call_timeout_ms"),
        (run, "seed", "seed"),
        (run, "output_dir", "output_dir"),
        (run, "max_retries", "max_retries"),
        (run, "disable_action_cache", "disable_action_cache"),
        (run, "return_action_chunk", "return_action_chunk"),
        (run, "cuda_visible_devices", "cuda_visible_devices"),
        (env_cfg, "cuda_visible_devices", "cuda_visible_devices"),
    ]
    for section, key, attr in mapping:
        value = section.get(key) if isinstance(section, dict) else None
        if value is not None:
            setattr(args, attr, value)
    if isinstance(env_cfg, dict) and env_cfg.get("vlabench_root") and not getattr(args, "vlabench_root", ""):
        args.vlabench_root = str(env_cfg["vlabench_root"])
    if benchmark.get("seed") is not None:
        args.seed = int(benchmark["seed"])
    external_urls = normalise_external_urls(config)
    if external_urls:
        args.host, args.port = parse_external_url(external_urls[0])
    return args


def build_argparser() -> argparse.ArgumentParser:
    """Build CLI arguments for the VLABench runner."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=61080)
    parser.add_argument("--track", default="")
    parser.add_argument("--task-name", default="")
    parser.add_argument("--task-id", type=int, default=None)
    parser.add_argument("--episodes-per-task", type=int, default=50)
    parser.add_argument("--episode-offset", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0, help="0 = VLABench task_config.json default (200)")
    parser.add_argument("--max-substeps", type=int, default=0, help="0 = auto (10 for xvla_ee6d, 1 for openpi_delta_ee)")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_SUBSTEP_TOLERANCE)
    parser.add_argument("--intention-score-threshold", type=float, default=DEFAULT_INTENTION_THRESHOLD)
    parser.add_argument("--action-mode", default="auto", choices=["auto", "xvla_ee6d", "openpi_delta_ee", "ee_euler"])
    parser.add_argument("--eval-unseen", action="store_true", default=False)
    parser.add_argument("--vlabench-root", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--disable-action-cache", dest="disable_action_cache", action="store_true", default=True)
    parser.add_argument("--enable-action-cache", dest="disable_action_cache", action="store_false")
    parser.add_argument("--return-action-chunk", dest="return_action_chunk", action="store_true", default=True)
    parser.add_argument("--skip-intra-chunk-obs", dest="skip_intra_chunk_obs", action="store_true", default=True)
    parser.add_argument("--no-skip-intra-chunk-obs", dest="skip_intra_chunk_obs", action="store_false")
    parser.add_argument("--selective-rgb-only", dest="selective_rgb_only", action="store_true", default=True)
    parser.add_argument("--no-selective-rgb-only", dest="selective_rgb_only", action="store_false")
    parser.add_argument("--save-video", action="store_true", default=False)
    parser.add_argument("--sim-cpu-threads", type=int, default=1)
    parser.add_argument("--cuda-visible-devices", default="")
    parser.add_argument("--server-connect-timeout-sec", type=float, default=300.0)
    parser.add_argument("--policy-call-timeout-ms", type=float, default=0.0)
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument("--output-dir", default="/tmp/loongforge_eval/vlabench")
    return parser


def main() -> None:
    """Run a VLABench shard from command-line arguments."""
    args = build_argparser().parse_args()
    if args.config:
        args.raw_config = load_config(args.config)
        args = _apply_config(args, args.raw_config)
    _apply_sim_cpu_threads(int(getattr(args, "sim_cpu_threads", 0) or 0))
    result = run_evaluation(args)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
