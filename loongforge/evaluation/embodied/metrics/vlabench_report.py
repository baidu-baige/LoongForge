# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Aggregate and score VLABench evaluation results across tracks and tasks.

Computes both the official VLABench macro task-average metrics (mean across the
10 tasks per track, matching ``VLABench/evaluation/evaluator/base.py`` and the
published reference tables) and episode-level micro averages with 95% Wilson
confidence intervals.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from loongforge.evaluation.embodied.adapters.vlabench import (
    OFFICIAL_PI05_PRIMITIVE_10TASK_REF,
    VLABENCH_TRACKS,
)
from loongforge.evaluation.embodied.orchestrator.validation import read_unit_records

VLABENCH_REFERENCE_TABLES: Dict[str, Dict[str, Dict[str, float]]] = {
    "pi05_primitive_10task": OFFICIAL_PI05_PRIMITIVE_10TASK_REF,
}


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Return two-sided 95% Wilson score confidence interval ``(low, high)``."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z * z) / (4.0 * total * total))
    return (max(0.0, center - half), min(1.0, center + half))


def _discover_worker_indices(output_dir: Path) -> List[int]:
    """Return sorted integer worker indices present under ``output_dir/worker_<idx>``."""
    indices: List[int] = []
    for path in output_dir.glob("worker_*/results.jsonl"):
        suffix = path.parent.name.split("_", 1)[1] if "_" in path.parent.name else ""
        if suffix.isdigit():
            indices.append(int(suffix))
    return sorted(set(indices))


def load_records(output_dir: Path) -> List[Dict[str, Any]]:
    """Load deduplicated episode records from ``results.jsonl`` and ``worker_*/results.jsonl``.

    Precedence (last write wins per ``episode_id``):
    1. Root ``output_dir/results.jsonl`` (serial runs or baseline aggregate file).
    2. ``worker_<idx>/results.jsonl`` in ascending numeric ``idx`` order via
       :func:`read_unit_records`, matching ``coordinator.py`` / ``validation.py``
       so later repair workers (e.g. ``worker_10``) supersede earlier attempts
       (e.g. ``worker_9``) rather than sorting lexicographically.
    """
    dedup: Dict[str, Dict[str, Any]] = {}
    fallback_idx = 0

    def _ingest(rec: Dict[str, Any]) -> None:
        nonlocal fallback_idx
        eid = rec.get("episode_id")
        if eid is None:
            eid = f"__unkeyed_{fallback_idx}"
            fallback_idx += 1
        dedup[str(eid)] = rec

    direct = output_dir / "results.jsonl"
    if direct.is_file():
        for line in direct.read_text(encoding="utf-8", errors="ignore").splitlines():
            text = line.strip()
            if not text.startswith("{"):
                continue
            try:
                rec = json.loads(text)
            except json.JSONDecodeError:
                continue
            _ingest(rec)

    for worker_idx in _discover_worker_indices(output_dir):
        for rec in read_unit_records(output_dir, worker_idx):
            _ingest(rec)

    return list(dedup.values())


def _extract_episode_index(rec: Dict[str, Any]) -> Optional[int]:
    """Extract integer episode index from standard ``episode_idx`` or legacy ``episode_index``."""
    for key in ("episode_idx", "episode_index"):
        val = rec.get(key)
        if val is not None:
            return int(val)
    return None


def summarize_vlabench(
    records: Iterable[Dict[str, Any]],
    *,
    reference_name: Optional[str] = None,
    first_k_episodes: Optional[int] = None,
) -> Dict[str, Any]:
    """Aggregate VLABench episode records into per-task, per-track, and overall summaries.

    When ``first_k_episodes`` is set (e.g. ``10`` for upstream X-VLA's ``--n-episode 10``
    slice), only records with ``0 <= episode_idx < first_k_episodes`` are included.
    """
    if first_k_episodes is not None and int(first_k_episodes) <= 0:
        raise ValueError(f"first_k_episodes must be positive, got {first_k_episodes}")
    k_limit = int(first_k_episodes) if first_k_episodes is not None else None
    ref_table = VLABENCH_REFERENCE_TABLES.get(reference_name or "") if reference_name else None

    by_track_task: Dict[str, Dict[str, Dict[str, Any]]] = {}
    total_episodes = 0
    total_successes = 0
    total_errors = 0

    for rec in records:
        if k_limit is not None:
            ep_i = _extract_episode_index(rec)
            if ep_i is None or ep_i < 0 or ep_i >= k_limit:
                continue
        track = str(rec.get("track") or rec.get("task_suite") or "custom")
        task = str(rec.get("task_name") or rec.get("env_name") or "unknown")
        if "/" in task and task.startswith(f"{track}/"):
            task = task[len(track) + 1 :]
        bucket = by_track_task.setdefault(track, {}).setdefault(
            task,
            {
                "track": track,
                "task_name": task,
                "episodes": 0,
                "valid_episodes": 0,
                "successes": 0,
                "errors": 0,
                "intention_sum": 0.0,
                "progress_sum": 0.0,
                "valid_intention_sum": 0.0,
                "valid_progress_sum": 0.0,
                "steps_sum": 0.0,
                "wall_time_sum": 0.0,
            },
        )
        ok = bool(rec.get("success", False))
        has_err = bool(rec.get("error"))
        intent_val = float(rec.get("intention_score", 0.0) or 0.0)
        prog_val = float(rec.get("progress_score", 0.0) or 0.0)
        bucket["episodes"] += 1
        bucket["successes"] += int(ok)
        bucket["errors"] += int(has_err)
        bucket["intention_sum"] += intent_val
        bucket["progress_sum"] += prog_val
        if not has_err:
            bucket["valid_episodes"] += 1
            bucket["valid_intention_sum"] += intent_val
            bucket["valid_progress_sum"] += prog_val
        bucket["steps_sum"] += float(rec.get("steps", 0.0) or 0.0)
        bucket["wall_time_sum"] += float(rec.get("wall_time_sec", 0.0) or 0.0)
        total_episodes += 1
        total_successes += int(ok)
        total_errors += int(has_err)

    track_order = [t for t in VLABENCH_TRACKS if t in by_track_task] + sorted(
        t for t in by_track_task if t not in VLABENCH_TRACKS
    )

    tracks_out: Dict[str, Dict[str, Any]] = {}
    for track in track_order:
        task_map = by_track_task[track]
        tasks_summary: Dict[str, Dict[str, Any]] = {}
        sr_list: List[float] = []
        valid_sr_list: List[float] = []
        intent_list: List[float] = []
        valid_intent_list: List[float] = []
        prog_list: List[float] = []
        valid_prog_list: List[float] = []
        tr_eps = 0
        tr_valid_eps = 0
        tr_succ = 0
        tr_errs = 0
        for task in sorted(task_map.keys()):
            b = task_map[task]
            eps = int(b["episodes"])
            valid_eps = int(b["valid_episodes"])
            succ = int(b["successes"])
            sr = (succ / eps) if eps else 0.0
            valid_sr = (succ / valid_eps) if valid_eps else 0.0
            intent = (b["intention_sum"] / eps) if eps else 0.0
            valid_intent = (b["valid_intention_sum"] / valid_eps) if valid_eps else 0.0
            prog = (b["progress_sum"] / eps) if eps else 0.0
            valid_prog = (b["valid_progress_sum"] / valid_eps) if valid_eps else 0.0
            ci_lo, ci_hi = wilson_ci_95(succ, eps)
            entry: Dict[str, Any] = {
                "episodes": eps,
                "valid_episodes": valid_eps,
                "successes": succ,
                "errors": int(b["errors"]),
                "success_rate": sr,
                "valid_success_rate": valid_sr,
                "wilson_ci_95": [ci_lo, ci_hi],
                "intention_score": intent,
                "valid_intention_score": valid_intent,
                "progress_score": prog,
                "valid_progress_score": valid_prog,
                "avg_steps": (b["steps_sum"] / eps) if eps else 0.0,
                "avg_wall_time_sec": (b["wall_time_sum"] / eps) if eps else 0.0,
            }
            if ref_table and track in ref_table and task in ref_table[track]:
                ref_sr = float(ref_table[track][task])
                entry["ref_success_rate"] = ref_sr
                entry["delta_vs_ref"] = sr - ref_sr
                entry["valid_delta_vs_ref"] = valid_sr - ref_sr
            tasks_summary[task] = entry
            sr_list.append(sr)
            valid_sr_list.append(valid_sr)
            intent_list.append(intent)
            valid_intent_list.append(valid_intent)
            prog_list.append(prog)
            valid_prog_list.append(valid_prog)
            tr_eps += eps
            tr_valid_eps += valid_eps
            tr_succ += succ
            tr_errs += int(b["errors"])

        n_tasks = len(sr_list)
        macro_sr = (sum(sr_list) / n_tasks) if n_tasks else 0.0
        macro_valid_sr = (sum(valid_sr_list) / n_tasks) if n_tasks else 0.0
        macro_intent = (sum(intent_list) / n_tasks) if n_tasks else 0.0
        macro_valid_intent = (sum(valid_intent_list) / n_tasks) if n_tasks else 0.0
        macro_prog = (sum(prog_list) / n_tasks) if n_tasks else 0.0
        macro_valid_prog = (sum(valid_prog_list) / n_tasks) if n_tasks else 0.0
        micro_sr = (tr_succ / tr_eps) if tr_eps else 0.0
        micro_valid_sr = (tr_succ / tr_valid_eps) if tr_valid_eps else 0.0
        micro_ci = list(wilson_ci_95(tr_succ, tr_eps))
        tr_entry: Dict[str, Any] = {
            "num_tasks": n_tasks,
            "episodes": tr_eps,
            "valid_episodes": tr_valid_eps,
            "successes": tr_succ,
            "errors": tr_errs,
            "macro_success_rate": macro_sr,
            "macro_valid_success_rate": macro_valid_sr,
            "macro_intention_score": macro_intent,
            "macro_valid_intention_score": macro_valid_intent,
            "macro_progress_score": macro_prog,
            "macro_valid_progress_score": macro_valid_prog,
            "micro_success_rate": micro_sr,
            "micro_valid_success_rate": micro_valid_sr,
            "micro_wilson_ci_95": micro_ci,
            "tasks": tasks_summary,
        }
        if ref_table and track in ref_table and "avg" in ref_table[track]:
            ref_avg = float(ref_table[track]["avg"])
            tr_entry["ref_macro_success_rate"] = ref_avg
            tr_entry["delta_vs_ref"] = macro_sr - ref_avg
            tr_entry["valid_delta_vs_ref"] = macro_valid_sr - ref_avg
        tracks_out[track] = tr_entry

    n_tracks = len(tracks_out)
    total_valid_episodes = total_episodes - total_errors
    overall_macro_sr = (
        sum(t["macro_success_rate"] for t in tracks_out.values()) / n_tracks if n_tracks else 0.0
    )
    overall_macro_valid_sr = (
        sum(t["macro_valid_success_rate"] for t in tracks_out.values()) / n_tracks if n_tracks else 0.0
    )
    overall_macro_intent = (
        sum(t["macro_intention_score"] for t in tracks_out.values()) / n_tracks if n_tracks else 0.0
    )
    overall_macro_valid_intent = (
        sum(t["macro_valid_intention_score"] for t in tracks_out.values()) / n_tracks if n_tracks else 0.0
    )
    overall_macro_prog = (
        sum(t["macro_progress_score"] for t in tracks_out.values()) / n_tracks if n_tracks else 0.0
    )
    overall_macro_valid_prog = (
        sum(t["macro_valid_progress_score"] for t in tracks_out.values()) / n_tracks if n_tracks else 0.0
    )
    overall_micro_sr = (total_successes / total_episodes) if total_episodes else 0.0
    overall_micro_valid_sr = (total_successes / total_valid_episodes) if total_valid_episodes else 0.0
    overall_ci = list(wilson_ci_95(total_successes, total_episodes))

    return {
        "benchmark": "vlabench",
        "reference_name": reference_name,
        "num_tracks": n_tracks,
        "episodes": total_episodes,
        "valid_episodes": total_valid_episodes,
        "successes": total_successes,
        "errors": total_errors,
        "overall_macro_success_rate": overall_macro_sr,
        "overall_macro_valid_success_rate": overall_macro_valid_sr,
        "overall_macro_intention_score": overall_macro_intent,
        "overall_macro_valid_intention_score": overall_macro_valid_intent,
        "overall_macro_progress_score": overall_macro_prog,
        "overall_macro_valid_progress_score": overall_macro_valid_prog,
        "overall_micro_success_rate": overall_micro_sr,
        "overall_micro_valid_success_rate": overall_micro_valid_sr,
        "overall_micro_wilson_ci_95": overall_ci,
        "tracks": tracks_out,
    }


def format_markdown(summary: Dict[str, Any]) -> str:
    """Format a VLABench summary dict as a concise Markdown report."""
    lines: List[str] = [
        "# VLABench Evaluation Summary",
        "",
        (
            f"- **Episodes**: {summary['episodes']} "
            f"(valid={summary.get('valid_episodes', summary['episodes'])}, "
            f"successes={summary['successes']}, errors={summary['errors']})"
        ),
        (
            f"- **Overall Macro Avg (across {summary['num_tracks']} tracks, all episodes)**: "
            f"SR={summary['overall_macro_success_rate'] * 100:.2f}%, "
            f"Intention={summary['overall_macro_intention_score'] * 100:.2f}%, "
            f"Progress={summary['overall_macro_progress_score'] * 100:.2f}%"
        ),
        (
            f"- **Overall Macro Avg (valid episodes, matching VLABench Evaluator)**: "
            f"SR={summary.get('overall_macro_valid_success_rate', summary['overall_macro_success_rate']) * 100:.2f}%, "
            f"Intention={summary.get('overall_macro_valid_intention_score', summary['overall_macro_intention_score']) * 100:.2f}%, "
            f"Progress={summary.get('overall_macro_valid_progress_score', summary['overall_macro_progress_score']) * 100:.2f}%"
        ),
        (
            f"- **Overall Micro Avg**: {summary['overall_micro_success_rate'] * 100:.2f}% "
            f"(95% Wilson CI: [{summary['overall_micro_wilson_ci_95'][0] * 100:.2f}%, "
            f"{summary['overall_micro_wilson_ci_95'][1] * 100:.2f}%])"
        ),
        "",
        "| Track | Tasks | Episodes | Macro SR | Micro SR (95% CI) | Intention | Progress | Ref SR | Delta |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for track, tr in summary["tracks"].items():
        ci = tr["micro_wilson_ci_95"]
        ref_str = f"{tr['ref_macro_success_rate'] * 100:.2f}%" if "ref_macro_success_rate" in tr else "—"
        delta_str = f"{tr['delta_vs_ref'] * 100:+.2f} pp" if "delta_vs_ref" in tr else "—"
        lines.append(
            f"| {track} | {tr['num_tasks']} | {tr['episodes']} | "
            f"{tr['macro_success_rate'] * 100:.2f}% | "
            f"{tr['micro_success_rate'] * 100:.2f}% [{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%] | "
            f"{tr['macro_intention_score'] * 100:.2f}% | "
            f"{tr['macro_progress_score'] * 100:.2f}% | {ref_str} | {delta_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for aggregating VLABench evaluation directories."""
    parser = argparse.ArgumentParser(description="Aggregate VLABench evaluation results.")
    parser.add_argument("--output-dir", required=True, help="Directory with results.jsonl or worker_*/results.jsonl")
    parser.add_argument("--reference", default="", help="Optional reference table name (e.g. pi05_primitive_10task)")
    parser.add_argument(
        "--first-k-episodes",
        type=int,
        default=None,
        help="Optional per-task cutoff keeping only 0 <= episode_idx < K (e.g. 10 for X-VLA first-10 progress)",
    )
    parser.add_argument("--json-out", default="", help="Optional path to write JSON summary")
    parser.add_argument("--md-out", default="", help="Optional path to write Markdown report")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    records = load_records(out_dir)
    summary = summarize_vlabench(
        records,
        reference_name=args.reference or None,
        first_k_episodes=args.first_k_episodes,
    )
    md = format_markdown(summary)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
