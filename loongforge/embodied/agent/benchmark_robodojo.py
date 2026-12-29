# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run RoboDojo agent benchmarks and compare against https://robodojo-benchmark.com/leaderboard#agent.

Examples::

    # 1) Print the official community Agent Track leaderboard reference
    python -m loongforge.embodied.agent.benchmark_robodojo leaderboard --include-starred

    # 2) Run a RoboDojo evaluation (e.g. GPT-6 Astra or DeepSeek V4.1 Flash) and compare immediately
    python -m loongforge.embodied.agent.benchmark_robodojo run \\
        --preset gpt-6-astra --suite memory --tasks all --episodes 0-9 \\
        --robodojo-root /path/to/RoboDojo --out runs/robodojo_gpt6_astra

    python -m loongforge.embodied.agent.benchmark_robodojo run \\
        --preset deepseek-v4.1-flash --suite open --tasks align_blocks,general_pickup --episodes 0-9 \\
        --robodojo-root /path/to/RoboDojo --out runs/robodojo_deepseek_flash

    # 3) Compare one or more completed runs (LoongForge results.jsonl or RoboDojo eval_result/)
    python -m loongforge.embodied.agent.benchmark_robodojo compare \\
        --run "LoongForge (GPT-6 Astra)=runs/robodojo_gpt6_astra" \\
        --run "LoongForge (DeepSeek V4.1 Flash)=runs/robodojo_deepseek_flash" \\
        --include-starred --out runs/robodojo_comparison.md

    # 4) Install the XPolicyLab policy bridge for RoboDojo's official `robodojo.sh eval`
    python -m loongforge.embodied.agent.benchmark_robodojo install-xpolicylab \\
        --xpolicylab-root /path/to/RoboDojo/XPolicyLab --policy-name LoongForge_Agent
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Tuple

from loongforge.embodied.agent import run as agent_run
from loongforge.embodied.agent.embodiments.robodojo.leaderboard import (
    aggregate_run,
    build_comparison_report,
    format_leaderboard_table,
    load_episodes,
)
from loongforge.embodied.agent.embodiments.robodojo.xpolicylab import install_xpolicylab_policy
from loongforge.embodied.agent.planners.llm import MODEL_PRESETS


def _parse_run_spec(spec: str) -> Tuple[str, Path]:
    if "=" in spec:
        label, raw_path = spec.split("=", 1)
        return label.strip(), Path(raw_path.strip())
    path = Path(spec.strip())
    label = path.parent.name if path.is_file() else path.name
    return label or "Local Run", path


def _cmd_leaderboard(args: argparse.Namespace) -> int:
    table = format_leaderboard_table(include_starred=args.include_starred)
    print(table)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    runs = []
    for spec in args.run:
        label, path = _parse_run_spec(spec)
        samples = load_episodes(path, policy_filter=args.policy)
        runs.append(aggregate_run(label, samples))
    report = build_comparison_report(
        runs,
        include_starred=args.include_starred,
        baselines=tuple(args.baselines),
    )
    print(report)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "name": r.name,
                "total_episodes": r.total_episodes,
                "metrics": r.metrics,
                "per_task": {t: {"episodes": n, "score": sc, "sr": sr} for t, (n, sc, sr) in r.per_task.items()},
            }
            for r in runs
        ]
        json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    argv: List[str] = [
        "--mode",
        args.mode,
        "--embodiment",
        "robodojo",
        "--suite",
        args.suite,
        "--tasks",
        args.tasks,
        "--episodes",
        args.episodes,
        "--out",
        args.out,
        "--api-key-env",
        args.api_key_env,
        "--max-turns",
        str(args.max_turns),
        "--env-seed",
        str(args.env_seed),
        "--robodojo-cfg",
        args.robodojo_cfg,
        "--device-id",
        str(args.device_id),
    ]
    if args.mode == "hier":
        argv.extend(["--vla-type", args.vla_type, "--replan-every", str(args.replan_every)])
        if args.vla_endpoint:
            argv.extend(["--vla-endpoint", args.vla_endpoint])
    if args.sam3_endpoint:
        argv.extend(["--sam3-endpoint", args.sam3_endpoint])
    if args.preset:
        argv.extend(["--preset", args.preset])
    if args.model:
        argv.extend(["--model", args.model])
    if args.api_style:
        argv.extend(["--api-style", args.api_style])
    if args.base_url:
        argv.extend(["--base-url", args.base_url])
    if args.max_image_messages is not None:
        argv.extend(["--max-image-messages", str(args.max_image_messages)])
    if getattr(args, "image_evict_batch", None) is not None:
        argv.extend(["--image-evict-batch", str(args.image_evict_batch)])
    if getattr(args, "reasoning_history", None) is not None:
        argv.extend(["--reasoning-history", str(args.reasoning_history)])
    if getattr(args, "image_jpeg_quality", None) is not None:
        argv.extend(["--image-jpeg-quality", str(args.image_jpeg_quality)])
    if args.temperature is not None:
        argv.extend(["--temperature", str(args.temperature)])
    if args.max_tokens is not None:
        argv.extend(["--max-tokens", str(args.max_tokens)])
    if args.reasoning_effort is not None:
        argv.extend(["--reasoning-effort", args.reasoning_effort])
    if getattr(args, "free_routing", False):
        argv.append("--free-routing")
    if getattr(args, "episode_triage", False):
        argv.append("--episode-triage")
        if getattr(args, "triage_effort", None) is not None:
            argv.extend(["--triage-effort", str(args.triage_effort)])
        if getattr(args, "triage_low_effort", None) is not None:
            argv.extend(["--triage-low-effort", str(args.triage_low_effort)])
        if getattr(args, "triage_medium_effort", None) is not None:
            argv.extend(["--triage-medium-effort", str(args.triage_medium_effort)])
        if getattr(args, "triage_high_effort", None) is not None:
            argv.extend(["--triage-high-effort", str(args.triage_high_effort)])
        if getattr(args, "no_triage_escalate", False):
            argv.append("--no-triage-escalate")
    if args.robodojo_root:
        argv.extend(["--robodojo-root", args.robodojo_root])
    if args.depth:
        argv.append("--depth")
    if args.no_random:
        argv.append("--no-random")
    if args.record_sys1:
        argv.append("--record-sys1")
    if getattr(args, "allow_model_substitution", False):
        argv.append("--allow-model-substitution")

    agent_run.main(argv)

    run_label = args.label or args.preset or args.model or Path(args.out).name
    samples = load_episodes(Path(args.out))
    report = build_comparison_report(
        [aggregate_run(run_label, samples)],
        include_starred=args.include_starred,
    )
    print("\n" + report)
    report_path = Path(args.out) / "leaderboard_comparison.md"
    report_path.write_text(report, encoding="utf-8")
    return 0


def _cmd_install_xpolicylab(args: argparse.Namespace) -> int:
    policy_dir = install_xpolicylab_policy(
        args.xpolicylab_root,
        policy_name=args.policy_name,
        loongforge_root=args.loongforge_root,
    )
    print(f"Installed XPolicyLab bridge at: {policy_dir}")
    print("Run with RoboDojo's official harness, e.g.:")
    print("  export LOONGFORGE_AGENT_PRESET=gpt-6-astra  # or deepseek-v4.1-flash")
    print("  export OPENAI_BASE_URL=... OPENAI_API_KEY=...")
    print(f"  bash scripts/robodojo.sh eval --policy-dir XPolicyLab/policy/{args.policy_name} --task stack_bowls --ckpt none --policy-env uv")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """CLI parser with subcommands ``leaderboard``, ``compare``, ``run`` and ``install-xpolicylab``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_lb = sub.add_parser("leaderboard", help="print official RoboDojo Agent Track leaderboard snapshot")
    p_lb.add_argument("--include-starred", action="store_true", help="include * (Mixed-mode) submissions")
    p_lb.set_defaults(func=_cmd_leaderboard)

    p_cmp = sub.add_parser("compare", help="compare one or more runs against the Agent Track leaderboard")
    p_cmp.add_argument(
        "--run",
        action="append",
        required=True,
        help="run path or 'Label=path' (LoongForge results.jsonl/dir or RoboDojo eval_result/ dir)",
    )
    p_cmp.add_argument("--policy", default=None, help="filter policy name when reading RoboDojo eval_result/")
    p_cmp.add_argument("--include-starred", action="store_true", help="include * (Mixed-mode) community entries")
    p_cmp.add_argument(
        "--baselines",
        nargs="+",
        default=["GPT-6 Astra", "DeepSeek V4.1 Flash"],
        help="baselines for per-task & matched-subset comparison",
    )
    p_cmp.add_argument("--out", default=None, help="optional path to save Markdown report")
    p_cmp.add_argument("--json-out", default=None, help="optional path to save aggregated JSON summary")
    p_cmp.set_defaults(func=_cmd_compare)

    p_run = sub.add_parser("run", help="run RoboDojo benchmark episodes and write leaderboard comparison")
    p_run.add_argument("--mode", choices=("pose", "hier"), default="pose")
    agent_run.add_vla_arguments(p_run)
    p_run.add_argument(
        "--sam3-endpoint", default=None,
        help="SAM3 HTTP segmentation endpoint (e.g. http://127.0.0.1:8791) to expose the read-only locate tool",
    )
    p_run.add_argument("--preset", choices=sorted(MODEL_PRESETS), default=None)
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--api-style", choices=("chat", "responses"), default=None)
    p_run.add_argument("--base-url", default=None)
    p_run.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p_run.add_argument("--suite", default="agent", help="robodojo | agent (w/o open) | generalization | precision | long-horizon | memory | open")
    p_run.add_argument("--tasks", default="all", help="comma-separated task names, indices, or 'all'")
    p_run.add_argument("--episodes", default="0-9", help="layout indices, e.g. 0-9 or 0-24 or 0-49")
    p_run.add_argument("--out", required=True, help="output directory for episodes, results.jsonl and report")
    p_run.add_argument("--label", default=None, help="display label in the comparison table")
    p_run.add_argument("--robodojo-root", default=None, help="RoboDojo checkout path (default $ROBODOJO_ROOT)")
    p_run.add_argument("--robodojo-cfg", default="arx_x5")
    p_run.add_argument("--device-id", type=int, default=0)
    p_run.add_argument("--env-seed", type=int, default=0)
    p_run.add_argument("--max-turns", type=int, default=100)
    p_run.add_argument("--max-image-messages", type=int, default=None)
    p_run.add_argument("--image-evict-batch", type=int, default=None)
    p_run.add_argument("--reasoning-history", choices=("all", "current_turn", "none"), default=None)
    p_run.add_argument("--image-jpeg-quality", type=int, default=None)
    p_run.add_argument("--temperature", type=float, default=None)
    p_run.add_argument("--max-tokens", type=int, default=None)
    p_run.add_argument("--reasoning-effort", default=None)
    p_run.add_argument("--free-routing", action="store_true")
    p_run.add_argument("--episode-triage", action="store_true")
    p_run.add_argument("--triage-effort", default="low")
    p_run.add_argument("--triage-low-effort", default="low")
    p_run.add_argument("--triage-medium-effort", default="medium")
    p_run.add_argument("--triage-high-effort", default="")
    p_run.add_argument("--no-triage-escalate", action="store_true")
    p_run.add_argument("--depth", action="store_true", help="enable metric depth + pixel_to_world")
    p_run.add_argument("--no-random", action="store_true", help="exclude *_random Generalization variants")
    p_run.add_argument(
        "--record-sys1",
        action="store_true",
        help="record 25 Hz native Sys1 step trajectories (steps.parquet + camera MP4s) under sys1/",
    )
    p_run.add_argument(
        "--allow-model-substitution",
        action="store_true",
        help="allow endpoint to answer with a mapped or aliased model name",
    )
    p_run.add_argument("--include-starred", action="store_true", help="include * entries in output table")
    p_run.set_defaults(func=_cmd_run)

    p_xpl = sub.add_parser("install-xpolicylab", help="scaffold XPolicyLab policy directory for robodojo.sh eval")
    p_xpl.add_argument("--xpolicylab-root", required=True, help="path to RoboDojo/XPolicyLab")
    p_xpl.add_argument("--policy-name", default="LoongForge_Agent")
    p_xpl.add_argument("--loongforge-root", default=None)
    p_xpl.set_defaults(func=_cmd_install_xpolicylab)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
