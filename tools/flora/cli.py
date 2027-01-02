# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""FLORA CLI dispatch entry point.

Commands:
  doctor          check the upstream checkout and runtime compatibility
  plan            prepare per-shard annotation or scoring jobs
  run-annotation  run TempSeg and Captioner stages
  run-score       prepare or execute Outcome/Dense Rewarder jobs

Usage:
    python cli.py <command> --help
    python cli.py run-score --mode outcome --manifest <path> --output-dir <path>
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import logging
from pathlib import Path
import sys

_TOOL_DIR = Path(__file__).resolve().parent
if str(_TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOL_DIR))

from adapters import get_dataset_profile, load_annotation_jobs
from contracts.jobs import PROFILES
from pipeline import plan_annotation, plan_score, run_score
from steps.annotation import STAGES, run_annotation
from steps.config import WorkspaceConfig
from steps.scheduling import STRATEGIES
from steps.upstream import REWARDER_MODULES, doctor


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--workspace", type=Path, help="FLORA workspace root; defaults to $FLORA_WORKSPACE or the current directory"
    )
    parser.add_argument(
        "--upstream-repo",
        type=Path,
        help="External NVlabs/Flora checkout; defaults to $FLORA_REPO or <workspace>/repo",
    )
    parser.add_argument("--model-cache", type=Path, help="Directory exported to upstream FLORA_MODEL_CACHE")
    parser.add_argument("--annotation-python", type=Path, help="Python in the annotation venv")
    parser.add_argument("--rewarder-python", type=Path, help="Python in the Rewarder venv")
    parser.add_argument("--offline", action="store_true", help="Force Hugging Face offline mode")


def _config_from_args(args: argparse.Namespace) -> WorkspaceConfig:
    """Apply CLI flags over the environment; WorkspaceConfig normalizes the paths."""
    base = WorkspaceConfig.from_environment(args.workspace, upstream_repo=args.upstream_repo)
    return replace(
        base,
        model_cache=args.model_cache or base.model_cache,
        annotation_python=args.annotation_python or base.annotation_python,
        rewarder_python=args.rewarder_python or base.rewarder_python,
        offline=bool(args.offline or base.offline),
    )


def _gpu_ids(value: str) -> list[int]:
    try:
        return [int(item) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated GPU indices, got {value!r}") from exc


def _cmd_doctor(args: argparse.Namespace) -> int:
    status = doctor(_config_from_args(args))
    if args.json:
        print(json.dumps(status.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"upstream: {status.repo} @ {status.commit or 'unknown'}")
        print(f"annotation runtime: {'ok' if status.annotation.get('ok') else 'FAIL'}")
        print(f"rewarder runtime:  {'ok' if status.rewarder.get('ok') else 'FAIL'}")
        for error in status.errors:
            print(f"error: {error}", file=sys.stderr)
    return 0 if status.ok else 1


def _cmd_plan(args: argparse.Namespace) -> int:
    if args.kind == "annotation":
        plan = plan_annotation(
            args.manifest,
            dataset=args.dataset,
            video_root=args.video_root,
            output_dir=args.output_dir,
            shard_count=args.shards,
            strategy=args.strategy,
            profile_override=args.profile,
            task_as_instruction=args.task_as_instruction,
        )
    else:
        config = _config_from_args(args)
        plan = plan_score(
            config,
            args.manifest,
            mode=args.kind,
            dataset=args.dataset,
            video_root=args.video_root,
            output_dir=args.output_dir,
            shard_count=args.shards,
            strategy=args.strategy,
            with_rationale=args.with_rationale,
            frame_scores=args.frame_scores,
        )
    print(json.dumps({
        "plan": str(args.output_dir.expanduser().resolve() / "plan.json"),
        "shards": [
            {"shard": row.get("shard"), "jobs": row.get("jobs"), "cost": row.get("cost")}
            for row in plan.get("shards", [])
        ],
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_run_annotation(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    # Upstream annotation is imported into this process, so the configured
    # interpreter cannot be swapped in; compare environments (venv roots).
    if Path(sys.prefix).resolve() != config.annotation_python.parent.parent.resolve():
        raise ValueError(
            "run-annotation imports upstream into the current process; run it with "
            f"{config.annotation_python} (current interpreter: {sys.executable})"
        )
    jobs = load_annotation_jobs(
        args.manifest,
        get_dataset_profile(args.dataset),
        profile_override=args.profile,
        video_root=args.video_root,
        task_as_instruction=args.task_as_instruction,
        check_exists=True,
    )
    summary = run_annotation(
        config,
        jobs,
        args.output_dir,
        stage=args.stage,
        resume=not args.overwrite,
        overwrite=args.overwrite,
        include_audit=args.include_audit,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def _cmd_run_score(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    result = run_score(
        config,
        args.manifest,
        mode=args.mode,
        dataset=args.dataset,
        video_root=args.video_root,
        output_dir=args.output_dir,
        shard_count=args.shards,
        strategy=args.strategy,
        execute=args.execute,
        resume=not args.overwrite,
        overwrite=args.overwrite,
        gpu_ids=args.gpu_ids,
        with_rationale=args.with_rationale,
        frame_scores=args.frame_scores,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for all subcommands."""
    parser = argparse.ArgumentParser(
        description=(
            "FLORA orchestration adapter for shard planning, "
            "stage-cached annotation, and Rewarder runs."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="check upstream checkout and runtime compatibility")
    _add_config_args(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_doctor)

    p = sub.add_parser(
        "plan",
        help="prepare deterministic per-shard job files without running a model",
    )
    p.add_argument("--kind", choices=("annotation", *REWARDER_MODULES), required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--video-root", type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--strategy", choices=STRATEGIES, default="lpt")
    p.add_argument("--profile", choices=PROFILES, help="override the dataset/row annotation profile")
    p.add_argument("--task-as-instruction", action="store_true")
    p.add_argument("--with-rationale", action="store_true")
    p.add_argument("--frame-scores", action="store_true")
    _add_config_args(p)
    p.set_defaults(func=_cmd_plan)

    p = sub.add_parser(
        "run-annotation",
        help="run TempSeg and/or Captioner with one model load per stage",
    )
    p.add_argument("--dataset", required=True)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--video-root", type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--stage", choices=STAGES, default="all")
    p.add_argument("--profile", choices=PROFILES, help="override the dataset/row annotation profile")
    p.add_argument("--task-as-instruction", action="store_true")
    p.add_argument("--include-audit", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    _add_config_args(p)
    p.set_defaults(func=_cmd_run_annotation)

    p = sub.add_parser(
        "run-score",
        help="prepare or execute upstream Outcome/Dense Rewarder jobs",
    )
    p.add_argument("--mode", choices=tuple(REWARDER_MODULES), required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--video-root", type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--strategy", choices=STRATEGIES, default="lpt")
    p.add_argument("--execute", action="store_true", help="launch one upstream Rewarder process per shard")
    p.add_argument(
        "--gpu-ids", type=_gpu_ids, help="one distinct GPU index per shard, comma-separated; required with --shards > 1"
    )
    p.add_argument("--with-rationale", action="store_true")
    p.add_argument("--frame-scores", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    _add_config_args(p)
    p.set_defaults(func=_cmd_run_score)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    try:
        return args.func(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"flora: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
