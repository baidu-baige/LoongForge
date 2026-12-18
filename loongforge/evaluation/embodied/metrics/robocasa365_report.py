# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Aggregate and score RoboCasa365 evaluation results.

Computes per-task success rates, the three official ``target50`` category means
(``atomic_seen`` 18 tasks, ``composite_seen`` 16 tasks, ``composite_unseen``
16 tasks), the task-weighted official Overall score, and optional 95% Wilson
confidence intervals / paired-difference comparisons against an official
per-task baseline (e.g. the ``evals/pretrain/<Task>/stats.json`` directory
shipped with the official GR00T-N1.6 RoboCasa365 checkpoint).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from loongforge.evaluation.embodied.adapters.robocasa365 import (
    ROBOCASA365_LEADERBOARD_REFS,
    ROBOCASA365_TARGET50_SPLITS,
    ROBOCASA365_TASK_TO_SPLIT,
)


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Return the two-sided 95% Wilson score interval ``(low, high)`` in ``[0, 1]``."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z * z) / (4.0 * total * total))
    return (max(0.0, center - half), min(1.0, center + half))


def _worker_results_paths(output_dir: Path) -> List[Path]:
    """Return ``worker_<index>/results.jsonl`` paths sorted by numeric worker index."""
    indexed: List[Tuple[int, Path]] = []
    for path in output_dir.glob("worker_*/results.jsonl"):
        suffix = path.parent.name[len("worker_") :]
        if suffix.isdigit():
            indexed.append((int(suffix), path))
    indexed.sort(key=lambda item: item[0])
    return [path for _, path in indexed]


def load_records(output_dir: Path) -> List[Dict[str, Any]]:
    """Load deduplicated episode records in Coordinator worker-index order.

    Reads ``results.jsonl`` (single-process runs) followed by
    ``worker_<index>/results.jsonl`` ordered numerically by ``index`` ascending,
    keeping only records that carry ``episode_id`` with last-write-wins dedup so
    re-runs and repair units match ``coordinator._aggregate`` and
    ``validation.read_records_by_unit``.
    """
    paths: List[Path] = []
    direct = output_dir / "results.jsonl"
    if direct.is_file():
        paths.append(direct)
    paths.extend(_worker_results_paths(output_dir))

    dedup: Dict[str, Dict[str, Any]] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            eid = rec.get("episode_id")
            if eid is None:
                continue
            dedup[str(eid)] = rec
    return list(dedup.values())


def load_official_per_task_stats(evals_dir: Path) -> Dict[str, float]:
    """Load official per-task success rates from ``<evals_dir>/<Task>/stats.json``."""
    rates: Dict[str, float] = {}
    if not evals_dir.is_dir():
        return rates
    for task_dir in sorted(evals_dir.iterdir()):
        stats_file = task_dir / "stats.json"
        if not stats_file.is_file():
            continue
        data = json.loads(stats_file.read_text(encoding="utf-8"))
        if "success_rate" in data:
            rates[task_dir.name] = float(data["success_rate"])
        elif "mean_success_rate" in data:
            rates[task_dir.name] = float(data["mean_success_rate"])
    return rates


def summarize_robocasa365(
    records: Iterable[Dict[str, Any]],
    *,
    reference_name: Optional[str] = None,
    official_per_task: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Summarize RoboCasa365 episode records into official target50 metrics."""
    per_task_counts: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        task = str(rec.get("env_name") or rec.get("task_suite") or rec.get("task_name") or "unknown")
        bucket = per_task_counts.setdefault(
            task,
            {
                "task_name": task,
                "split": ROBOCASA365_TASK_TO_SPLIT.get(task, "custom"),
                "episodes": 0,
                "successes": 0,
                "total_steps": 0,
                "infra_failed": 0,
            },
        )
        bucket["episodes"] += 1
        bucket["successes"] += int(bool(rec.get("success")))
        bucket["total_steps"] += int(rec.get("steps") or 0)
        if not rec.get("success") and rec.get("failure_reason") not in (
            None,
            "",
            "not_successful_within_max_steps",
            "max_steps_reached",
        ):
            bucket["infra_failed"] += 1

    per_task: Dict[str, Dict[str, Any]] = {}
    for task, stats in sorted(per_task_counts.items()):
        eps = stats["episodes"]
        succ = stats["successes"]
        sr = (succ / eps) if eps > 0 else 0.0
        lo, hi = wilson_ci_95(succ, eps)
        per_task[task] = {
            **stats,
            "success_rate": sr,
            "avg_steps": (stats["total_steps"] / eps) if eps > 0 else 0.0,
            "wilson_ci_95": [lo, hi],
        }

    splits_summary: Dict[str, Dict[str, Any]] = {}
    for split_name, expected_tasks in ROBOCASA365_TARGET50_SPLITS.items():
        present = [per_task[t] for t in expected_tasks if t in per_task]
        n_tasks = len(present)
        n_eps = sum(item["episodes"] for item in present)
        n_succ = sum(item["successes"] for item in present)
        mean_sr = (sum(item["success_rate"] for item in present) / n_tasks) if n_tasks else 0.0
        micro_sr = (n_succ / n_eps) if n_eps else 0.0
        lo, hi = wilson_ci_95(n_succ, n_eps)
        splits_summary[split_name] = {
            "tasks_present": n_tasks,
            "tasks_expected": len(expected_tasks),
            "episodes": n_eps,
            "successes": n_succ,
            "task_mean_success_rate": mean_sr,
            "episode_micro_success_rate": micro_sr,
            "wilson_ci_95": [lo, hi],
        }

    total_eps = sum(item["episodes"] for item in per_task.values())
    total_succ = sum(item["successes"] for item in per_task.values())
    total_tasks = len(per_task)
    overall_task_mean = (
        sum(item["success_rate"] for item in per_task.values()) / total_tasks
        if total_tasks
        else 0.0
    )
    overall_micro = (total_succ / total_eps) if total_eps else 0.0
    overall_lo, overall_hi = wilson_ci_95(total_succ, total_eps)

    report: Dict[str, Any] = {
        "benchmark": "robocasa365",
        "tasks_present": total_tasks,
        "episodes": total_eps,
        "successes": total_succ,
        "overall_task_mean": overall_task_mean,
        "overall_episode_micro": overall_micro,
        "overall_wilson_ci_95": [overall_lo, overall_hi],
        "splits": splits_summary,
        "per_task": per_task,
    }

    if reference_name and reference_name in ROBOCASA365_LEADERBOARD_REFS:
        ref = ROBOCASA365_LEADERBOARD_REFS[reference_name]
        report["leaderboard_comparison"] = {
            "reference": reference_name,
            "official": ref,
            "delta_pp": {
                "overall": (overall_task_mean - ref["overall"]) * 100.0,
                "atomic_seen": (splits_summary["atomic_seen"]["task_mean_success_rate"] - ref["atomic_seen"]) * 100.0,
                "composite_seen": (splits_summary["composite_seen"]["task_mean_success_rate"] - ref["composite_seen"]) * 100.0,
                "composite_unseen": (splits_summary["composite_unseen"]["task_mean_success_rate"] - ref["composite_unseen"]) * 100.0,
            },
        }

    if official_per_task:
        shared = sorted(set(per_task) & set(official_per_task))
        if shared:
            diffs = [per_task[t]["success_rate"] - official_per_task[t] for t in shared]
            mean_diff = sum(diffs) / len(diffs)
            if len(diffs) > 1:
                var = sum((d - mean_diff) ** 2 for d in diffs) / (len(diffs) - 1)
                se = math.sqrt(var / len(diffs))
            else:
                se = 0.0
            half_ci = 1.959963984540054 * se
            report["paired_official_comparison"] = {
                "shared_tasks": len(shared),
                "lf_mean": sum(per_task[t]["success_rate"] for t in shared) / len(shared),
                "official_mean": sum(official_per_task[t] for t in shared) / len(shared),
                "mean_diff_pp": mean_diff * 100.0,
                "ci95_half_pp": half_ci * 100.0,
                "per_task_diff_pp": {t: (per_task[t]["success_rate"] - official_per_task[t]) * 100.0 for t in shared},
            }

    return report


def format_markdown_summary(report: Dict[str, Any]) -> str:
    """Format a compact Markdown table for RoboCasa365 results."""
    lines = [
        "| Split | Tasks | Episodes | Successes | Task Mean SR | 95% Wilson CI |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split_name in ("atomic_seen", "composite_seen", "composite_unseen"):
        s = report["splits"][split_name]
        lo, hi = s["wilson_ci_95"]
        lines.append(
            f"| `{split_name}` | {s['tasks_present']}/{s['tasks_expected']} | "
            f"{s['episodes']} | {s['successes']} | {s['task_mean_success_rate']*100:.2f}% | "
            f"[{lo*100:.2f}%, {hi*100:.2f}%] |"
        )
    olo, ohi = report["overall_wilson_ci_95"]
    lines.append(
        f"| **Overall** | {report['tasks_present']}/50 | {report['episodes']} | "
        f"{report['successes']} | **{report['overall_task_mean']*100:.2f}%** | "
        f"[{olo*100:.2f}%, {ohi*100:.2f}%] |"
    )
    return "\n".join(lines)


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize RoboCasa365 evaluation outputs.")
    parser.add_argument("--output-dir", required=True, help="Coordinator or runner output directory")
    parser.add_argument("--reference", default="", choices=["", *sorted(ROBOCASA365_LEADERBOARD_REFS.keys())])
    parser.add_argument("--official-evals-dir", default="", help="Optional <ckpt>/evals/pretrain directory")
    parser.add_argument("--json-out", default="", help="Optional path to write full JSON summary")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point."""
    args = _build_argparser().parse_args(argv)
    records = load_records(Path(args.output_dir))
    official_per_task = (
        load_official_per_task_stats(Path(args.official_evals_dir))
        if args.official_evals_dir
        else None
    )
    report = summarize_robocasa365(
        records,
        reference_name=args.reference or None,
        official_per_task=official_per_task,
    )
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(format_markdown_summary(report))
    if "paired_official_comparison" in report:
        cmp = report["paired_official_comparison"]
        print(
            f"\nPaired diff ({cmp['shared_tasks']} tasks): "
            f"LF={cmp['lf_mean']*100:.2f}% vs Official={cmp['official_mean']*100:.2f}% "
            f"(delta={cmp['mean_diff_pp']:+.2f} +/- {cmp['ci95_half_pp']:.2f} pp)"
        )


if __name__ == "__main__":
    main()
