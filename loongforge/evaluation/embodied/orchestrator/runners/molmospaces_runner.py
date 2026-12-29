# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""MolmoSpaces single-episode runner.

MolmoSpaces' official ``run_evaluation`` owns the episode loop: it rebuilds the
episode from ``benchmark.json`` (scene, object poses, cameras, init qpos),
steps MuJoCo, judges success and writes its h5 output. This runner calls it
in-process for one benchmark episode (``episode_idx``) and injects the
LoongForge policy bridge through ``preloaded_policy``, then converts the
official episode result into the standard LoongForge result files.

``molmo_spaces`` is imported lazily: the orchestrator imports this module for
planning in environments without MolmoSpaces.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any, Dict

from loongforge.evaluation.embodied.adapters.molmospaces import MolmoSpacesAdapter
from loongforge.evaluation.embodied.metrics.results import append_jsonl, write_suite_summary_csv, write_summary_csv
from loongforge.evaluation.embodied.orchestrator.config import load_config
from loongforge.evaluation.embodied.orchestrator.runners import _common
from loongforge.evaluation.embodied.transport import PolicyClient


def _episode_id(args: argparse.Namespace) -> str:
    """Stable episode id: suite x global benchmark index."""
    return f"molmospaces/{args.task_name}/episode={int(args.episode_idx)}"


def _load_local_wordnet() -> None:
    """Serve MolmoSpaces' wordnet from the local NLTK_DATA copy.

    ``synset_utils.get_wordnet`` calls ``nltk.download`` on first use, which always
    refetches the remote index; with dozens of parallel workers (Open/Close tasks)
    those requests stall behind the proxy. Falls back to upstream when not installed.
    """
    from molmo_spaces.utils import synset_utils
    from nltk.corpus import wordnet2022

    if synset_utils._WORDNET is None:
        try:
            wordnet2022.abspaths()
        except LookupError:
            return
        synset_utils._WORDNET = wordnet2022


def run_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    """Run one MolmoSpaces benchmark episode against a LoongForge policy server."""
    from molmo_spaces.evaluation.eval_main import run_evaluation as molmospaces_run_evaluation

    from loongforge.evaluation.embodied.bridges.molmospaces_policy import (
        LoongForgeMolmoSpacesPolicy,
        make_eval_config_cls,
    )

    if not args.benchmark_dir:
        raise ValueError("benchmark.benchmark_dir must point at a MolmoSpaces benchmark directory")
    _load_local_wordnet()
    episode_id = _episode_id(args)
    artifact_dir = (
        pathlib.Path(args.output_dir) / "artifacts" / "molmospaces" / args.task_name / f"episode={int(args.episode_idx)}"
    )
    adapter = MolmoSpacesAdapter(task_name=args.task_name, control_hz=args.control_hz)
    payload_builder, action_decoder_key, action_decoder = _common.build_policy_stack(args, adapter)
    client = PolicyClient(host=args.host, port=args.port)
    server_metadata = dict(client.metadata)
    eval_config_cls = make_eval_config_cls(float(args.policy_dt_ms or 0.0))
    policy = LoongForgeMolmoSpacesPolicy(
        eval_config_cls(),
        adapter=adapter,
        payload_builder=payload_builder,
        action_decoder=action_decoder,
        client=client,
        episode_id=episode_id,
        chunk_execute_steps=int(args.chunk_execute_steps or server_metadata.get("chunk_execute_steps") or 0),
        disable_action_cache=bool(args.disable_action_cache),
        save_trace=bool(args.save_trace),
    )
    start_time = time.time()
    try:
        results = molmospaces_run_evaluation(
            eval_config_cls=eval_config_cls,
            benchmark_dir=pathlib.Path(args.benchmark_dir),
            task_horizon_steps=int(args.max_steps) if int(args.max_steps) > 0 else None,
            output_dir=artifact_dir,
            preloaded_policy=policy,
            episode_idx=int(args.episode_idx),
        )
    finally:
        client.close()
    elapsed = time.time() - start_time

    if len(results.episode_results) != 1:
        raise RuntimeError(
            f"MolmoSpaces episode {args.episode_idx} produced {len(results.episode_results)} results "
            f"(expected 1) under {results.output_dir}"
        )
    episode = results.episode_results[0]
    # Leaderboard headline = oracle (success at any observed step); keep the at-end flag too.
    success = bool(episode.oracle_done)
    trace_path = None
    if args.save_trace:
        trace_path = _common.write_trace_json(policy.trace, artifact_dir / "trace.json")
    record = {
        "benchmark": "molmospaces",
        "task_suite": args.task_name,
        "task_id": 0,
        "episode_idx": int(args.episode_idx),
        "episode_id": episode_id,
        "task_description": episode.task_description,
        "house_id": episode.house_id,
        "object_name": episode.object_name,
        "robot_setup": "franka_droid_jointpos",
        "success": int(success),
        "success_at_end": int(bool(episode.success)),
        # Executed actions; the official num_steps counts observation frames (chunk ends).
        "steps": int(policy.episode_step),
        "observed_steps": int(episode.num_steps),
        "failure_reason": None if success else "not_successful_within_max_steps",
        "policy_requests": policy.requests,
        "episode_time_sec": elapsed,
        "action_decoder_key": action_decoder_key,
        "trace_path": trace_path,
        "artifact_dir": str(results.output_dir),
        "server_metadata": server_metadata,
    }
    safe_record = _common.json_safe(record)
    out_dir = pathlib.Path(args.output_dir)
    append_jsonl(out_dir / "results.jsonl", safe_record)
    write_summary_csv(out_dir / "summary.csv", [safe_record])
    write_suite_summary_csv(out_dir / "suite_summary.csv", [safe_record])
    return record


def _apply_config(args: argparse.Namespace, config: Dict[str, Any]) -> argparse.Namespace:
    """Apply YAML config sections to parsed runner arguments."""
    benchmark = config.get("benchmark") or {}
    server = config.get("server") or {}
    run = config.get("run") or {}
    if not isinstance(benchmark, dict) or not isinstance(server, dict) or not isinstance(run, dict):
        raise ValueError("benchmark, server, and run sections must be mappings")

    mapping = [
        (benchmark, "task_name", "task_name"),
        (benchmark, "benchmark_dir", "benchmark_dir"),
        (benchmark, "episode_idx", "episode_idx"),
        (benchmark, "max_steps", "max_steps"),
        (benchmark, "control_hz", "control_hz"),
        (benchmark, "chunk_execute_steps", "chunk_execute_steps"),
        (benchmark, "policy_dt_ms", "policy_dt_ms"),
        (server, "host", "host"),
        (server, "port", "port"),
        (run, "output_dir", "output_dir"),
        (run, "save_trace", "save_trace"),
        (run, "disable_action_cache", "disable_action_cache"),
    ]
    for section, key, attr in mapping:
        value = section.get(key)
        if value is not None:
            setattr(args, attr, value)
    if run.get("save_replay"):
        print(
            "[molmospaces] WARNING: run.save_replay is not supported; the official evaluator "
            "already writes per-camera videos under artifacts/molmospaces/.",
            flush=True,
        )
    return args


def build_argparser() -> argparse.ArgumentParser:
    """Build CLI arguments for the MolmoSpaces runner."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--task-name", default="", help="Suite label used in episode ids, e.g. ms_pick_v1")
    parser.add_argument("--benchmark-dir", default="", help="Directory holding the official benchmark.json")
    parser.add_argument("--episode-idx", type=int, default=0, help="Global episode index in benchmark.json")
    parser.add_argument("--max-steps", type=int, default=0, help="task_horizon_steps; 0 = benchmark task_horizon_sec")
    parser.add_argument("--control-hz", type=int, default=15)
    parser.add_argument("--chunk-execute-steps", type=int, default=0, help="0 = execute the whole returned chunk")
    parser.add_argument("--policy-dt-ms", type=float, default=0.0, help="0 = benchmark default (66 ms = 15 Hz)")
    parser.add_argument("--disable-action-cache", action="store_true")
    parser.add_argument("--save-trace", action="store_true")
    parser.add_argument("--output-dir", default="/tmp/loongforge_eval/molmospaces")
    return parser


def main() -> None:
    """Run one MolmoSpaces episode from command-line arguments."""
    args = build_argparser().parse_args()
    if args.config:
        args.raw_config = load_config(args.config)
        args = _apply_config(args, args.raw_config)
    result = run_evaluation(args)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
