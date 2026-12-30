# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unified YAML dispatcher for supported VLA evaluation benchmarks."""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import pathlib
import sys
import tempfile
from types import SimpleNamespace
from typing import Any, Dict

from loongforge.evaluation.embodied.orchestrator.runners import libero_runner
from loongforge.evaluation.embodied.orchestrator.runners._common import guard_output_dir
from loongforge.evaluation.embodied.metrics import repro_metadata
from loongforge.evaluation.embodied.orchestrator.config import apply_config, expand_sweep, load_config
from loongforge.evaluation.embodied.orchestrator.planning import benchmark_family as _benchmark_family
from loongforge.evaluation.embodied.orchestrator.server_manager import (
    ManagedServer,
    apply_runtime_env,
    build_argparser as build_server_argparser,
    ensure_libero_config,
)


def _timestamped_run_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve the run output directory.

    ``run.resume: true`` reuses ``run.output_dir`` as-is and requires it to
    exist; a timestamped sibling would always be empty and make resume a no-op.
    """
    run_config = config.get("run") or {}
    if not isinstance(run_config, dict):
        raise ValueError("run section must be a mapping when set")

    output_dir = run_config.get("output_dir")
    if run_config.get("resume"):
        if not output_dir:
            raise SystemExit("run.resume=true requires run.output_dir")
        output_path = pathlib.Path(str(output_dir))
        if not output_path.is_dir():
            raise SystemExit(f"run.resume=true but output_dir does not exist: {output_path}")
        return config

    if run_config.get("timestamped_output", True) is False:
        return config

    if not output_dir:
        return config

    output_path = pathlib.Path(str(output_dir))
    run_tag = str(run_config.get("run_name") or output_path.name)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamped_output = output_path.parent / f"{timestamp}_{run_tag}"

    item = copy.deepcopy(config)
    item.setdefault("run", {})["output_dir"] = str(timestamped_output)
    server_config = item.setdefault("server", {})
    if isinstance(server_config, dict):
        server_config["log"] = str(timestamped_output / "policy_server.log")
    return item


def _write_effective_config(config: Dict[str, Any], fallback_path: str) -> str:
    """Persist the expanded config so the policy server sees the same values.

    The server is launched with ``--config`` and reads that file itself. Without
    this, sweep overrides (e.g. ``server.port``) and the timestamped
    output/log paths would apply to the client only, leaving the server on the
    original values.
    """
    output_dir = (config.get("run") or {}).get("output_dir")
    if output_dir:
        path = pathlib.Path(str(output_dir)) / "effective_config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        handle, name = tempfile.mkstemp(prefix="eval_effective_", suffix=".json")
        os.close(handle)
        path = pathlib.Path(name)
    path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return str(path)


def _server_args(config: Dict[str, Any], config_path: str = "") -> argparse.Namespace:
    """Run _server_args."""
    args = build_server_argparser().parse_args([])
    args = apply_config(args, config)
    args.config = config_path
    server_config = config.get("server") or {}
    if not isinstance(server_config, dict) or not server_config.get("log"):
        output_dir = (config.get("run") or {}).get("output_dir") or "/tmp/vla_eval"
        args.server_log = str(pathlib.Path(output_dir) / "policy_server.log")
    return args


def _run_libero_once(config: Dict[str, Any], config_path: str = "") -> Dict[str, Any]:
    """Run _run_libero_once."""
    args = libero_runner.build_argparser().parse_args([])
    args = apply_config(args, config)
    args.config = config_path
    # Pass the raw YAML dict through so the runner can build the
    # per-model PayloadBuilder (which reads model / server / benchmark).
    args.raw_config = config
    server_args = _server_args(config, config_path)
    ensure_libero_config(server_args)
    # Fail fast before paying the model-load cost when the results directory
    # cannot be reused safely.
    guard_output_dir(args)
    if args.resume and not args.restart:
        repro_metadata.ensure_manifest_matches_checkpoint(args.output_dir, args.ckpt_path)
        args._manifest_checked = True
    original = {
        key: os.environ.get(key) for key in ["MUJOCO_GL", "PYOPENGL_PLATFORM", "LD_LIBRARY_PATH", "LIBERO_CONFIG_PATH"]
    }
    apply_runtime_env(server_args, os.environ)
    server = ManagedServer(server_args)
    try:
        server.start()
        batch_args = SimpleNamespace(**vars(args), server_manager=server)
        result = libero_runner.run_batch(batch_args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result
    finally:
        server.stop()
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _run_calvin_once(config: Dict[str, Any], config_path: str = "") -> Dict[str, Any]:
    """Run _run_calvin_once."""
    from loongforge.evaluation.embodied.orchestrator.runners import calvin_runner

    args = calvin_runner.build_argparser().parse_args([])
    args = apply_config(args, config)
    args.config = config_path
    # Raw YAML dict forwarded so the runner can build the per-model
    # PayloadBuilder (reads ``model:`` / ``server:`` / ``benchmark:`` sections).
    args.raw_config = config
    if hasattr(args, "per_episode_timeout_sec"):
        args.per_sequence_timeout_sec = args.per_episode_timeout_sec
    if not args.dataset_path:
        raise ValueError("CALVIN dataset path must be set by benchmark.dataset_path in YAML")
    if not pathlib.Path(args.dataset_path).exists():
        raise FileNotFoundError(f"CALVIN dataset path not found: {args.dataset_path}")
    if not args.calvin_config_path:
        raise ValueError("CALVIN config path must be set by benchmark.calvin_config_path in YAML")
    if not pathlib.Path(args.calvin_config_path).exists():
        raise FileNotFoundError(f"CALVIN config path not found: {args.calvin_config_path}")
    if not args.eval_sequences_path:
        raise ValueError("CALVIN eval sequences path must be set by benchmark.eval_sequences_path in YAML")
    if not pathlib.Path(args.eval_sequences_path).exists():
        raise FileNotFoundError(f"CALVIN eval sequences path not found: {args.eval_sequences_path}")
    calvin_models_root = pathlib.Path(args.calvin_config_path).parent
    calvin_repo_root = calvin_models_root.parent
    calvin_env_root = calvin_repo_root / "calvin_env"
    calvin_paths = [str(calvin_repo_root), str(calvin_models_root), str(calvin_env_root)]
    for path in reversed(calvin_paths):
        if path not in sys.path:
            sys.path.insert(0, path)
    os.environ["PYTHONPATH"] = ":".join(calvin_paths + [os.environ.get("PYTHONPATH", "")])

    guard_output_dir(args)
    if args.resume and not args.restart:
        repro_metadata.ensure_manifest_matches_checkpoint(args.output_dir, args.ckpt_path)
        args._manifest_checked = True
    server = ManagedServer(_server_args(config, config_path))
    try:
        server.start()
        batch_args = SimpleNamespace(**vars(args), server_manager=server)
        result = calvin_runner.run_batch(batch_args)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return result
    finally:
        server.stop()


def _run_simplerenv_once(config: Dict[str, Any], config_path: str = "") -> Dict[str, Any]:
    """Run _run_simplerenv_once."""
    from loongforge.evaluation.embodied.orchestrator.runners import simplerenv_runner

    args = simplerenv_runner.build_argparser().parse_args([])
    args = simplerenv_runner._apply_config(args, config)
    args.raw_config = config
    simplerenv_runner._ensure_vulkan_runtime(args)
    if args.simplerenv_root:
        root_paths = [args.simplerenv_root, str(pathlib.Path(args.simplerenv_root) / "ManiSkill2_real2sim")]
        for path in reversed(root_paths):
            if path not in sys.path:
                sys.path.insert(0, path)
        os.environ["PYTHONPATH"] = ":".join(root_paths + [os.environ.get("PYTHONPATH", "")])

    server = ManagedServer(_server_args(config, config_path))
    try:
        server.start()
        result = simplerenv_runner.run_evaluation(args)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return result
    finally:
        server.stop()


def _exit_code_from_returncode(returncode: int) -> int:
    """Convert a subprocess returncode to a POSIX exit code (negative -> 128 + signal)."""
    code = int(returncode)
    return 128 - code if code < 0 else code


def _run_robotwin_once(config: Dict[str, Any], config_path: str = "") -> Dict[str, Any]:
    """Run _run_robotwin_once."""
    from loongforge.evaluation.embodied.orchestrator.runners import robotwin_runner

    args = robotwin_runner.build_argparser().parse_args([])
    args = robotwin_runner._apply_config(args, config)
    model = config.get("model") or {}
    server_cfg = config.get("server") or {}
    random_init = bool(server_cfg.get("random_init", model.get("random_init", False)))
    if not args.policy_ckpt_path and not random_init:
        raise ValueError("policy checkpoint must be set by server.ckpt_path in YAML unless server.random_init is true")
    if not args.task_name:
        raise ValueError("task name must be set by benchmark.task_name in YAML")

    if bool(server_cfg.get("disabled")):
        # Offline expert-check scan: the worker never builds a client, so no
        # policy server (and no model load) is needed at all.
        returncode = robotwin_runner.run_evaluation(args)
        result = {"benchmark": "robotwin", "returncode": int(returncode), "output_dir": args.output_dir}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if returncode != 0:
            raise SystemExit(_exit_code_from_returncode(returncode))
        return result

    server = ManagedServer(_server_args(config, config_path))
    try:
        server.start()
        returncode = robotwin_runner.run_evaluation(args)
        result = {"benchmark": "robotwin", "returncode": int(returncode), "output_dir": args.output_dir}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if returncode != 0:
            raise SystemExit(_exit_code_from_returncode(returncode))
        return result
    finally:
        server.stop()


def _run_maniskill_once(config: Dict[str, Any], config_path: str = "") -> Dict[str, Any]:
    """Run _run_maniskill_once."""
    from loongforge.evaluation.embodied.orchestrator.runners import maniskill_runner

    args = maniskill_runner.build_argparser().parse_args([])
    args = maniskill_runner._apply_config(args, config)
    args.raw_config = config
    maniskill_runner._ensure_vulkan_runtime(args)
    if not args.task_name:
        raise ValueError("task name must be set by benchmark.task_name in YAML")

    server = ManagedServer(_server_args(config, config_path))
    try:
        server.start()
        result = maniskill_runner.run_evaluation(args)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return result
    finally:
        server.stop()


def _run_robolab_once(config: Dict[str, Any], config_path: str = "") -> Dict[str, Any]:
    """Run one RoboLab episode (Isaac Sim runs in-process in the runner)."""
    from loongforge.evaluation.embodied.orchestrator.runners import robolab_runner

    args = robolab_runner.build_argparser().parse_args([])
    args = robolab_runner._apply_config(args, config)
    args.config = config_path
    args.raw_config = config
    if not args.task_name:
        raise ValueError("task name must be set by benchmark.task_name in YAML")

    server = ManagedServer(_server_args(config, config_path))
    try:
        server.start()
        result = robolab_runner.run_evaluation(args)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return result
    finally:
        server.stop()


def _run_robodojo_once(config: Dict[str, Any], config_path: str = "") -> Dict[str, Any]:
    """Run _run_robodojo_once."""
    from loongforge.evaluation.embodied.orchestrator.runners import robodojo_runner

    args = robodojo_runner.build_argparser().parse_args([])
    args = robodojo_runner._apply_config(args, config)
    model = config.get("model") or {}
    server_cfg = config.get("server") or {}
    random_init = bool(server_cfg.get("random_init", model.get("random_init", False)))
    if not args.policy_ckpt_path and not random_init:
        raise ValueError("policy checkpoint must be set by server.ckpt_path in YAML unless server.random_init is true")
    if not args.task_name:
        raise ValueError("task name must be set by benchmark.task_name in YAML")

    server = ManagedServer(_server_args(config, config_path))
    try:
        server.start()
        result = robodojo_runner.run_evaluation(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result["returncode"] != 0:
            raise SystemExit(_exit_code_from_returncode(result["returncode"]))
        return result
    finally:
        server.stop()


def _run_molmospaces_once(config: Dict[str, Any], config_path: str = "") -> Dict[str, Any]:
    """Run one MolmoSpaces episode (the official evaluator runs in-process in the runner)."""
    from loongforge.evaluation.embodied.orchestrator.runners import molmospaces_runner

    args = molmospaces_runner.build_argparser().parse_args([])
    args = molmospaces_runner._apply_config(args, config)
    args.config = config_path
    args.raw_config = config
    if not args.task_name:
        raise ValueError("task name must be set by benchmark.task_name in YAML")

    server = ManagedServer(_server_args(config, config_path))
    try:
        server.start()
        result = molmospaces_runner.run_evaluation(args)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return result
    finally:
        server.stop()


def _run_robocasa365_once(config: Dict[str, Any], config_path: str = "") -> Dict[str, Any]:
    """Run one RoboCasa365 task shard or a sequential ``benchmark.tasks`` list."""
    from loongforge.evaluation.embodied.adapters.robocasa365 import resolve_robocasa365_tasks
    from loongforge.evaluation.embodied.orchestrator.runners import robocasa365_runner

    args = robocasa365_runner.build_argparser().parse_args([])
    args = robocasa365_runner._apply_config(args, config)
    args.config = config_path
    args.raw_config = config
    benchmark_cfg = config.get("benchmark") or {}
    if str(args.task_name or "").strip():
        tasks = [str(args.task_name).strip()]
    else:
        tasks = resolve_robocasa365_tasks(benchmark_cfg.get("tasks"), "")
    if not tasks:
        raise ValueError("task name must be set by benchmark.task_name or benchmark.tasks in YAML")

    server = ManagedServer(_server_args(config, config_path))
    try:
        server.start()
        if len(tasks) == 1:
            args.task_name = tasks[0]
            result = robocasa365_runner.run_evaluation(args)
        else:
            runs = []
            for task in tasks:
                task_args = argparse.Namespace(**vars(args))
                task_args.task_name = task
                runs.append(robocasa365_runner.run_evaluation(task_args))
            results_jsonl = pathlib.Path(args.output_dir) / "results.jsonl"
            if results_jsonl.is_file():
                all_records = [
                    json.loads(line)
                    for line in results_jsonl.read_text(encoding="utf-8").splitlines()
                    if line.strip().startswith("{")
                ]
                if all_records:
                    robocasa365_runner._write_standard_outputs(
                        args.output_dir, all_records, append_results=False
                    )
            total_eps = sum(int(item["episodes"]) for item in runs)
            total_succ = sum(int(item["successes"]) for item in runs)
            result = {
                "benchmark": "robocasa365",
                "tasks": [item["task_name"] for item in runs],
                "episodes": total_eps,
                "successes": total_succ,
                "success_rate": (total_succ / total_eps) if total_eps else 0.0,
                "runs": runs,
            }
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return result
    finally:
        server.stop()


def _run_vlabench_once(config: Dict[str, Any], config_path: str = "") -> Dict[str, Any]:
    """Run one VLABench shard or sequential ``(track, task)`` list via ``vlabench_runner``."""
    from loongforge.evaluation.embodied.orchestrator.runners import vlabench_runner

    server = ManagedServer(_server_args(config, config_path))
    try:
        server.start()
        result = vlabench_runner.run_from_config(config, config_path=config_path)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return result
    finally:
        server.stop()


def _run_once(config: Dict[str, Any], config_path: str = "") -> Dict[str, Any]:
    """Run _run_once."""
    family = _benchmark_family(config)
    if family == "libero":
        return _run_libero_once(config, config_path)
    if family == "calvin":
        return _run_calvin_once(config, config_path)
    if family == "simplerenv":
        return _run_simplerenv_once(config, config_path)
    if family == "robotwin":
        return _run_robotwin_once(config, config_path)
    if family == "maniskill":
        return _run_maniskill_once(config, config_path)
    if family == "robolab":
        return _run_robolab_once(config, config_path)
    if family == "robodojo":
        return _run_robodojo_once(config, config_path)
    if family == "molmospaces":
        return _run_molmospaces_once(config, config_path)
    if family == "robocasa365":
        return _run_robocasa365_once(config, config_path)
    if family == "vlabench":
        return _run_vlabench_once(config, config_path)
    raise AssertionError(f"unreachable benchmark family: {family}")


def build_argparser() -> argparse.ArgumentParser:
    """Run build_argparser."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser


def main() -> None:
    """Run main."""
    args = build_argparser().parse_args()
    config_path = str(pathlib.Path(args.config).resolve())
    config = load_config(config_path)
    # A config carrying ``coordinator`` / ``servers`` / ``pools`` is a multi-server
    # run -- one command starts the servers, the workers, and the aggregation.
    # Test key presence, not truthiness: ``coordinator: {}`` (placement taken from
    # ``servers``/``pools``) is a valid coordinated config.
    if any(key in config for key in ("coordinator", "servers", "pools")):
        from loongforge.evaluation.embodied.orchestrator.coordinator import run as run_coordinated

        result = run_coordinated(config, config_path)
        bench_cfg = config.get("benchmark")
        if isinstance(bench_cfg, dict) and bench_cfg.get("offline_expert_check_scan"):
            # Sharded offline expert-check scans leave <task>.part<i>.pkl files;
            # join them into the <task>.pkl the consume path reads.
            from loongforge.evaluation.embodied.orchestrator.runners import robotwin_runner

            robotwin_runner.merge_offline_expert_check_scan(config)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        incomplete = not (result.get("validation") or {}).get("ok", True)
        if incomplete or result.get("servers_given_up") or result.get("crashed_units"):
            # Coverage still incomplete after the repair rounds, a server that could
            # not be brought back, or a worker process that crashed with a fatal signal:
            # signal it so a pipeline does not read the run as a clean success.
            sys.exit(2)
        return
    results = []
    for sweep_config in expand_sweep(config):
        effective = _timestamped_run_config(sweep_config)
        effective_path = _write_effective_config(effective, config_path)
        results.append(_run_once(effective, effective_path))
    if len(results) > 1:
        print(json.dumps({"n_runs": len(results), "runs": results}, ensure_ascii=False, indent=2, default=str))
    failed = [result for result in results if result.get("ok") is False]
    if failed:
        for result in failed:
            print(
                json.dumps(
                    {
                        "incomplete": True,
                        "benchmark": result.get("benchmark"),
                        "output_dir": result.get("results_path"),
                        "violations": result.get("episode_floor_violations", []),
                    },
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
        sys.exit(2)


if __name__ == "__main__":
    main()
