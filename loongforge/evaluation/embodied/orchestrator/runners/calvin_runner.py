# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CALVIN long-horizon evaluator."""

from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from loongforge.evaluation.embodied.adapters.calvin import CALVIN_MAX_STEPS_PER_SUBTASK, CalvinAdapter
from loongforge.evaluation.embodied.action_decoders import ActionDecoder
from loongforge.evaluation.embodied.metrics import append_jsonl, is_infra_failure, load_jsonl
from loongforge.evaluation.embodied.metrics import repro_metadata
from loongforge.evaluation.embodied.orchestrator.config import (
    build_rpc_payload,
)
from loongforge.evaluation.embodied.orchestrator.runners import _common
from loongforge.evaluation.embodied.orchestrator.runners._common import StepTimeoutError, alarm_timeout, avg as _avg
from loongforge.evaluation.embodied.payload_builders import PayloadBuilder
from loongforge.evaluation.embodied.protocol import PROTOCOL_VERSION
from loongforge.evaluation.embodied.transport import PolicyClient

INFERENCE_CONFIG = {
    "do_sample": False,
    "use_ddim": True,
    "num_ddim_steps": 10,
}


class SequenceTimeoutError(TimeoutError):
    """Provide SequenceTimeoutError behavior."""

    pass


def _make_env(dataset_path: str):
    """Create CALVIN environment from an original-format dataset path."""
    val_folder = pathlib.Path(dataset_path) / "validation"
    config_path = val_folder / ".hydra" / "merged_config.yaml"
    if not config_path.exists():
        from calvin_env.envs.play_table_env import get_env

        return get_env(val_folder, show_gui=False)

    from omegaconf import OmegaConf
    import hydra

    cfg = OmegaConf.load(config_path)
    if hasattr(cfg.env, "cameras") and "tactile" in cfg.env.cameras:
        cfg.env.cameras = OmegaConf.create({key: value for key, value in cfg.env.cameras.items() if key != "tactile"})
    cfg.env.show_gui = False
    cfg.env.use_vr = False
    cfg.env.use_scene_info = True
    if hasattr(cfg.env, "use_egl"):
        cfg.env.use_egl = False
    return hydra.utils.instantiate(cfg.env)


def _load_task_oracle(calvin_config_path: str):
    """Load CALVIN task oracle and validation annotations."""
    from omegaconf import OmegaConf
    import hydra

    conf_dir = pathlib.Path(calvin_config_path)
    task_cfg = OmegaConf.load(conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml")
    task_oracle = hydra.utils.instantiate(task_cfg)
    val_annotations = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")
    return task_oracle, val_annotations


def _stable_seed(value: str) -> int:
    """Return a deterministic 32-bit seed for CALVIN initial-state shuffling."""
    import hashlib

    return int(hashlib.md5(value.encode("utf-8")).hexdigest()[:8], 16)


def _initial_condition_to_obs(initial_state: Dict[str, Any]) -> Tuple[Any, Any]:
    """Convert CALVIN eval sequence initial state to robot and scene observations."""
    robot_obs = np.array(
        [
            0.02586889,
            -0.2313129,
            0.5712808,
            3.09045411,
            -0.02908596,
            1.50013585,
            0.07999963,
            -1.21779124,
            1.03987629,
            2.11978254,
            -2.34205014,
            -0.87015899,
            1.64119093,
            0.55344928,
            1.0,
        ],
        dtype=np.float64,
    )
    block_rot_z_range = (np.pi / 2 - np.pi / 8, np.pi / 2 + np.pi / 8)
    block_slider_left = np.array([-2.40851662e-01, 9.24044687e-02, 4.60990009e-01], dtype=np.float64)
    block_slider_right = np.array([7.03416330e-02, 9.24044687e-02, 4.60990009e-01], dtype=np.float64)
    block_table = [
        np.array([5.00000896e-02, -1.20000177e-01, 4.59990009e-01], dtype=np.float64),
        np.array([2.29995412e-01, -1.19995140e-01, 4.59990010e-01], dtype=np.float64),
    ]

    rng = np.random.default_rng(_stable_seed(str(initial_state.values())))
    rng.shuffle(block_table)
    scene_obs = np.zeros(24, dtype=np.float64)
    if initial_state["slider"] == "left":
        scene_obs[0] = 0.28
    if initial_state["drawer"] == "open":
        scene_obs[1] = 0.22
    if initial_state["lightbulb"] == 1:
        scene_obs[3] = 0.088
    scene_obs[4] = initial_state["lightbulb"]
    scene_obs[5] = initial_state["led"]

    if initial_state["red_block"] == "slider_right":
        scene_obs[6:9] = block_slider_right
    elif initial_state["red_block"] == "slider_left":
        scene_obs[6:9] = block_slider_left
    else:
        scene_obs[6:9] = block_table[0]
    scene_obs[11] = rng.uniform(*block_rot_z_range)

    if initial_state["blue_block"] == "slider_right":
        scene_obs[12:15] = block_slider_right
    elif initial_state["blue_block"] == "slider_left":
        scene_obs[12:15] = block_slider_left
    elif initial_state["red_block"] == "table":
        scene_obs[12:15] = block_table[1]
    else:
        scene_obs[12:15] = block_table[0]
    scene_obs[17] = rng.uniform(*block_rot_z_range)

    if initial_state["pink_block"] == "slider_right":
        scene_obs[18:21] = block_slider_right
    elif initial_state["pink_block"] == "slider_left":
        scene_obs[18:21] = block_slider_left
    else:
        scene_obs[18:21] = block_table[1]
    scene_obs[23] = rng.uniform(*block_rot_z_range)
    return robot_obs, scene_obs


def _save_replay(frames: List[np.ndarray], output_dir: str, sequence_idx: int, success_count: int) -> Optional[str]:
    """Run _save_replay."""
    if not frames:
        return None
    artifact_dir = pathlib.Path(output_dir) / "artifacts" / "calvin" / f"sequence{sequence_idx}"
    return _common.write_replay_gif(frames, artifact_dir / f"replay_successes{success_count}.gif", duration=0.1)


def _save_trace(trace: List[Dict[str, Any]], output_dir: str, sequence_idx: int, success_count: int) -> Optional[str]:
    """Run _save_trace."""
    if not trace:
        return None
    artifact_dir = pathlib.Path(output_dir) / "artifacts" / "calvin" / f"sequence{sequence_idx}"
    return _common.write_trace_json(trace, artifact_dir / f"trace_successes{success_count}.json")


def _classify_exception(exc: Exception) -> str:
    """Run _classify_exception."""
    if isinstance(exc, SequenceTimeoutError):
        return "sequence_timeout"
    if isinstance(exc, StepTimeoutError):
        return "env_timeout"
    if isinstance(exc, TimeoutError):
        return "policy_timeout"
    if isinstance(exc, (ConnectionError, OSError)):
        return "server_unreachable"
    return "sequence_error"


def _failure_record(
    *,
    args: argparse.Namespace,
    sequence_idx: int,
    eval_sequence: List[str],
    episode_id: str,
    sequence_seed: int,
    sequence_start: float,
    reset_time_sec: Optional[float],
    success_count: int,
    steps: int,
    failure_reason: str,
    error: Exception,
    replay_path: Optional[str] = None,
    trace_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run _failure_record."""
    return {
        "benchmark": "calvin",
        "task_suite": args.task_suite_name,
        "sequence_idx": sequence_idx,
        "sequence": eval_sequence,
        "seed": sequence_seed,
        "episode_id": episode_id,
        "runtime": "sim",
        "success": 0,
        "success_count": success_count,
        "steps": steps,
        "episode_time_sec": time.time() - sequence_start,
        "reset_time_sec": reset_time_sec,
        "incidents": [],
        "model_name": args.model_name,
        "checkpoint": args.ckpt_path,
        "robot_setup": "franka",
        "control_hz": args.control_hz,
        "avg_inference_latency_ms": None,
        "avg_e2e_latency_ms": None,
        "failure_reason": failure_reason,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "replay_path": replay_path,
        "trace_path": trace_path,
        "server_metadata": None,
        "repro": {
            **repro_metadata.repro_fields(("calvin_env", "calvin")),
            "global_seed": args.seed,
            "episode_seed": sequence_seed,
            "protocol_version": PROTOCOL_VERSION,
            "inference_config": dict(INFERENCE_CONFIG),
        },
    }


def run_sequence(
    *,
    client: PolicyClient,
    adapter: CalvinAdapter,
    payload_builder: PayloadBuilder,
    action_decoder: ActionDecoder,
    action_decoder_key: str,
    env,
    task_oracle,
    val_annotations,
    sequence_idx: int,
    initial_state: Dict[str, Any],
    eval_sequence: List[str],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Run one CALVIN long-horizon evaluation sequence."""
    sequence_seed = int(args.seed) + sequence_idx
    np.random.seed(sequence_seed)
    episode_id = f"calvin/{args.task_suite_name}/sequence={sequence_idx}"
    reset_time_sec: Optional[float] = None
    steps = 0
    success_count = 0
    replay_frames: List[np.ndarray] = []
    trace: List[Dict[str, Any]] = []
    inference_latencies: List[Optional[float]] = []
    e2e_latencies: List[Optional[float]] = []
    sequence_start = time.time()
    stepper = _common.EpisodePolicyStepper(
        chunk_steps=int(client.metadata.get("chunk_execute_steps") or 0),
        return_action_chunk=bool(getattr(args, "return_action_chunk", False)),
        # A closed-loop-within-chunk model must see every frame; the
        # PayloadBuilder capability can only turn the cache off, never back on.
        disable_action_cache=bool(
            getattr(args, "disable_action_cache", False)
            or getattr(payload_builder, "disable_action_cache", False)
        ),
        payload_builder=payload_builder,
    )

    try:
        with alarm_timeout(args.per_sequence_timeout_sec, SequenceTimeoutError):
            robot_obs, scene_obs = _initial_condition_to_obs(initial_state)
            reset_start = time.time()
            env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
            client.reset(episode_id)
            reset_time_sec = time.time() - reset_start

            for subtask_idx, subtask in enumerate(eval_sequence):
                obs = env.get_obs()
                lang_annotation = str(val_annotations[subtask][0]).split("\n")[0].replace("\u2019", "'")
                start_info = env.get_info()
                subtask_episode_id = f"{episode_id}/subtask={subtask_idx}"
                client.reset(subtask_episode_id)
                payload_builder.reset(subtask_episode_id)
                action_decoder.reset()
                stepper.begin_episode()
                subtask_success = False

                for step in range(args.max_steps_per_subtask):
                    if args.save_replay:
                        replay_frames.append(copy.deepcopy(obs["rgb_obs"]["rgb_static"]))

                    def _request(_request_step: int) -> tuple[Dict[str, Any], float]:
                        canonical_obs = adapter.obs_to_canonical(
                            obs,
                            {
                                "instruction": lang_annotation,
                                "episode_id": subtask_episode_id,
                                "episode_step": step,
                            },
                        )
                        ctx = {
                            "benchmark_name": "calvin",
                            "episode_id": subtask_episode_id,
                            "episode_step": step,
                            "instruction": lang_annotation,
                        }
                        # CALVIN passes a few inference-time tuning knobs
                        # (do_sample / use_ddim / num_ddim_steps) plus optional
                        # ``unnorm_key`` as extra control fields — model
                        # predict_action signatures drop unknown kwargs with a
                        # WARNING log via ``_filter_supported_kwargs``.
                        extra_control = dict(INFERENCE_CONFIG)
                        if args.unnorm_key is not None:
                            extra_control["unnorm_key"] = args.unnorm_key
                        request_start = time.perf_counter()
                        with alarm_timeout(args.policy_call_timeout_ms / 1000.0, TimeoutError):
                            response = client.predict_action(
                                **build_rpc_payload(
                                    payload_builder,
                                    canonical_obs,
                                    ctx,
                                    disable_action_cache=stepper.disable_action_cache,
                                    return_action_chunk=stepper.return_action_chunk,
                                    extra_control=extra_control,
                                )
                            )
                        e2e_latency_ms = (time.perf_counter() - request_start) * 1000.0
                        if not response.get("ok", False):
                            raise RuntimeError(f"Policy error: {response}")
                        return response["data"], e2e_latency_ms

                    decision = stepper.next_action(_request)
                    if decision.issued_request:
                        e2e_latencies.append(decision.e2e_latency_ms)
                        inference_latencies.append(decision.inference_latency_ms)
                    raw_chunk = decision.action
                    if action_decoder_key:
                        # Absolute-pose models (X-VLA ee6d): decode to
                        # pos(3)+quat(4)+grip(1) and step the env with the
                        # (pos, orn, gripper) tuple accepted by calvin_env
                        # robot.apply_action (len==3 -> absolute mode),
                        # matching the official calvin client.
                        processed = action_decoder(raw_chunk, {"benchmark_name": "calvin"})
                        flat_action = processed[0]
                        env_action = (
                            np.array(flat_action[:3], dtype=np.float64),
                            np.array(flat_action[3:7], dtype=np.float64),
                            int(flat_action[7]),
                        )
                    else:
                        flat_action = raw_chunk.reshape(-1)[:7]
                        env_action = adapter.action_from_canonical({"actions": flat_action})
                        if not env_action.flags.writeable:
                            env_action = np.array(env_action, copy=True)

                    with alarm_timeout(args.per_step_timeout_sec, StepTimeoutError):
                        obs, _, _, current_info = env.step(env_action)
                    steps += 1
                    current_task_info = task_oracle.get_task_info_for_set(start_info, current_info, {subtask})
                    subtask_success = len(current_task_info) > 0

                    if args.save_trace:
                        trace.append(
                            {
                                "subtask_idx": subtask_idx,
                                "subtask": subtask,
                                "instruction": lang_annotation,
                                "step": step,
                                "request_id": decision.request_id,
                                "raw_action": flat_action.tolist(),
                                "env_action": [np.asarray(part).tolist() for part in env_action]
                                if isinstance(env_action, tuple)
                                else np.asarray(env_action).tolist(),
                                "inference_latency_ms": decision.inference_latency_ms,
                                "e2e_latency_ms": decision.e2e_latency_ms,
                                "chunk_cache_hit": not decision.issued_request,
                                "success": bool(subtask_success),
                            }
                        )
                    if subtask_success:
                        success_count += 1
                        break
                if not subtask_success:
                    break
    except Exception as exc:
        failure_reason = _classify_exception(exc)
        replay_path = (
            _save_replay(replay_frames, args.output_dir, sequence_idx, success_count) if args.save_replay else None
        )
        trace_path = _save_trace(trace, args.output_dir, sequence_idx, success_count) if args.save_trace else None
        return _failure_record(
            args=args,
            sequence_idx=sequence_idx,
            eval_sequence=eval_sequence,
            episode_id=episode_id,
            sequence_seed=sequence_seed,
            sequence_start=sequence_start,
            reset_time_sec=reset_time_sec,
            success_count=success_count,
            steps=steps,
            failure_reason=failure_reason,
            error=exc,
            replay_path=replay_path,
            trace_path=trace_path,
        )

    success = success_count == len(eval_sequence)
    replay_path = (
        _save_replay(replay_frames, args.output_dir, sequence_idx, success_count) if args.save_replay else None
    )
    trace_path = _save_trace(trace, args.output_dir, sequence_idx, success_count) if args.save_trace else None
    return {
        "benchmark": "calvin",
        "task_suite": args.task_suite_name,
        "sequence_idx": sequence_idx,
        "sequence": eval_sequence,
        "seed": sequence_seed,
        "episode_id": episode_id,
        "runtime": "sim",
        "success": int(success),
        "success_count": success_count,
        "steps": steps,
        "episode_time_sec": time.time() - sequence_start,
        "reset_time_sec": reset_time_sec,
        "incidents": [],
        "model_name": args.model_name,
        "checkpoint": args.ckpt_path,
        "robot_setup": "franka",
        "control_hz": adapter.control_hz,
        "avg_inference_latency_ms": _avg(inference_latencies),
        "avg_e2e_latency_ms": _avg(e2e_latencies),
        "failure_reason": None if success else "failed_before_sequence_complete",
        "replay_path": replay_path,
        "trace_path": trace_path,
        "server_metadata": client.metadata,
        "repro": {
            **repro_metadata.repro_fields(("calvin_env", "calvin")),
            "global_seed": args.seed,
            "episode_seed": sequence_seed,
            "protocol_version": PROTOCOL_VERSION,
            "inference_config": dict(INFERENCE_CONFIG),
        },
    }


def _write_summary_csv(path: pathlib.Path, records: List[Dict[str, Any]]) -> None:
    """Write CALVIN sequence-length success summary."""
    counts = defaultdict(int)
    total = len(records)
    for record in records:
        success_count = int(record.get("success_count", 0))
        for index in range(1, 6):
            if success_count >= index:
                counts[index] += 1
    avg_length = sum(int(record.get("success_count", 0)) for record in records) / total if total else 0.0
    with path.open("w", encoding="utf-8") as file:
        file.write("metric,value\n")
        file.write(f"num_sequences,{total}\n")
        file.write(f"avg_length,{avg_length:.6f}\n")
        for index in range(1, 6):
            rate = counts[index] / total if total else 0.0
            file.write(f"task_{index}_success_rate,{rate:.6f}\n")


def _manifest_protocol(args: argparse.Namespace) -> Dict[str, Any]:
    """Return the protocol knobs that affect the measured success rate."""
    return {
        "seed": args.seed,
        "control_hz": args.control_hz,
        "max_steps_per_subtask": args.max_steps_per_subtask,
        "num_sequences": args.num_sequences,
        "continuous_gripper": getattr(args, "continuous_gripper", None),
    }


def run_batch(args: argparse.Namespace) -> Dict[str, Any]:
    """Run CALVIN evaluation batch."""
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

    output_dir = _common.guard_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    summary_path = output_dir / "summary.csv"

    existing_records = load_jsonl(results_path)
    if args.restart and results_path.exists():
        results_path.unlink()
        existing_records = []
    completed = (
        {int(record["sequence_idx"]) for record in existing_records if not is_infra_failure(record)}
        if args.resume and not args.restart
        else set()
    )

    if args.resume and not args.restart and not getattr(args, "_manifest_checked", False):
        repro_metadata.ensure_manifest_matches_checkpoint(output_dir, args.ckpt_path)
    if args.restart or not args.resume or repro_metadata.load_run_manifest(output_dir) is None:
        repro_metadata.write_run_manifest(
            output_dir,
            config=getattr(args, "raw_config", None),
            args=args,
            protocol=_manifest_protocol(args),
            protocol_version=PROTOCOL_VERSION,
            benchmark_modules=("calvin_env", "calvin"),
        )

    with open(args.eval_sequences_path, "r", encoding="utf-8") as file:
        eval_sequences = json.load(file)
    if args.num_sequences > 0:
        eval_sequences = eval_sequences[: args.num_sequences]

    adapter = CalvinAdapter(
        control_hz=args.control_hz,
        max_steps_per_subtask=args.max_steps_per_subtask,
        continuous_gripper=args.continuous_gripper,
    )
    payload_builder, action_decoder_key, action_decoder = _common.build_policy_stack(args, adapter)
    task_oracle, val_annotations = _load_task_oracle(args.calvin_config_path)
    env = _make_env(args.dataset_path)
    server_manager = getattr(args, "server_manager", None)
    if server_manager is not None:
        server_manager.ensure_running()
    client = PolicyClient(host=args.host, port=args.port)
    new_records: List[Dict[str, Any]] = []
    start_time = time.time()

    try:
        for sequence_idx, (initial_state, eval_sequence) in enumerate(eval_sequences):
            if sequence_idx in completed:
                continue
            if server_manager is not None:
                server_manager.ensure_running()
            record = run_sequence(
                client=client,
                adapter=adapter,
                payload_builder=payload_builder,
                action_decoder=action_decoder,
                action_decoder_key=action_decoder_key,
                env=env,
                task_oracle=task_oracle,
                val_annotations=val_annotations,
                sequence_idx=sequence_idx,
                initial_state=initial_state,
                eval_sequence=eval_sequence,
                args=args,
            )
            append_jsonl(results_path, record)
            new_records.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
    finally:
        client.close()
        env.close()

    all_records = existing_records + new_records
    _write_summary_csv(summary_path, all_records)
    avg_length = (
        sum(int(record.get("success_count", 0)) for record in all_records) / len(all_records) if all_records else 0.0
    )
    expected_sequences = set(range(len(eval_sequences)))
    completed_sequences = {int(record["sequence_idx"]) for record in all_records if not is_infra_failure(record)}
    missing = sorted(expected_sequences - completed_sequences)
    infra_failed = sum(1 for record in all_records if is_infra_failure(record))
    return {
        "benchmark": "calvin",
        "task_suite": args.task_suite_name,
        "n_records": len(all_records),
        "new_records": len(new_records),
        "avg_length": avg_length,
        "infra_failed": infra_failed,
        "ok": not missing,
        "episode_floor_violations": missing,
        "results_path": str(results_path),
        "summary_path": str(summary_path),
        "elapsed_sec": time.time() - start_time,
    }


def build_argparser() -> argparse.ArgumentParser:
    """Run build_argparser."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--task-suite-name", default="task_D_D")
    parser.add_argument("--dataset-path", default="")
    parser.add_argument("--calvin-config-path", default="")
    parser.add_argument("--eval-sequences-path", default="")
    parser.add_argument("--num-sequences", type=int, default=10, help="<=0 means all sequences")
    parser.add_argument("--max-steps-per-subtask", type=int, default=CALVIN_MAX_STEPS_PER_SUBTASK)
    parser.add_argument("--control-hz", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--unnorm-key", default="franka")
    parser.add_argument("--ckpt-path", default="")
    parser.add_argument("--model-name", default="loongforge-pi05")
    parser.add_argument("--save-replay", action="store_true")
    parser.add_argument("--save-trace", action="store_true")
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--policy-call-timeout-ms", type=float, default=5000.0)
    parser.add_argument(
        "--return-action-chunk",
        action="store_true",
        help="Let the client own the action chunk (T-14 path); default keeps the legacy per-step server cache",
    )
    parser.add_argument("--disable-action-cache", action="store_true")
    parser.add_argument("--per-step-timeout-sec", type=float, default=30.0)
    parser.add_argument("--per-sequence-timeout-sec", type=float, default=2400.0)
    parser.add_argument("--continuous-gripper", action="store_true", default=False)
    parser.add_argument(
        "--output-dir",
        default="/workspace/LoongForge-VLA/loongforge/evaluation/embodied/reports/manual/calvin/runner",
    )
    return parser


def main() -> None:
    """Run main."""
    args = build_argparser().parse_args()
    summary = run_batch(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary.get("ok") is False:
        sys.exit(2)


if __name__ == "__main__":
    main()
