# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""RoboDojo Agent Track aggregation and leaderboard comparison.

Loads episode results from either:
- LoongForge ``results.jsonl`` (or a run directory containing ``results.jsonl`` or
  per-episode ``result.json`` files), or
- RoboDojo's native ``eval_result/RoboDojo/<task>/<policy>/.../_result.json`` tree.

Computes per-task and per-dimension ``(score, success_rate)`` following RoboDojo's
leaderboard protocol (https://robodojo-benchmark.com/leaderboard#agent) and renders
markdown comparison tables against community Agent Track solutions (including
``GPT-6 Astra`` and ``DeepSeek V4.1 Flash``, both overall and matched to the exact
subset of tasks evaluated locally).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from loongforge.embodied.agent.embodiments.robodojo.tasks import DIMENSION_TASKS, GENERALIZATION_TASKS, task_dimension

LEADERBOARD_JSON = Path(__file__).with_name("leaderboard_data.json")
MetricPair = Tuple[float, float]  # (score_0_to_100, success_rate_pct_0_to_100)


@dataclass(frozen=True)
class EpisodeSample:
    """One evaluated RoboDojo episode."""

    task: str
    layout_id: int
    success: bool
    score: float  # normalized [0.0, 1.0]


@dataclass
class RunSummary:
    """Aggregated RoboDojo metrics for one local evaluation run."""

    name: str
    per_task: Dict[str, Tuple[int, float, float]]  # task -> (episodes, score_pct, sr_pct)
    metrics: Dict[str, Optional[MetricPair]]
    total_episodes: int


def load_leaderboard() -> Dict[str, Any]:
    """Load the embedded RoboDojo Agent Track leaderboard snapshot."""
    return json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))


def load_episodes(path: Path, *, policy_filter: Optional[str] = None) -> List[EpisodeSample]:
    """Load episode samples from a LoongForge run or a RoboDojo ``eval_result`` tree."""
    path = Path(path)
    if path.is_file():
        if path.name == "_result.json":
            return _load_robodojo_result_json(path)
        if path.suffix == ".jsonl":
            return _load_loongforge_jsonl(path)
        return _load_loongforge_single_json(path)

    if not path.is_dir():
        raise FileNotFoundError(f"results path does not exist: {path}")

    jsonl = path / "results.jsonl"
    if jsonl.is_file():
        return _load_loongforge_jsonl(jsonl)

    lf_results = sorted(path.rglob("result.json"))
    if lf_results:
        samples: List[EpisodeSample] = []
        for fp in lf_results:
            samples.extend(_load_loongforge_single_json(fp))
        return samples

    rd_results = sorted(path.rglob("_result.json"))
    if rd_results:
        return _load_robodojo_tree(rd_results, policy_filter=policy_filter)

    return []


def _parse_loongforge_record(rec: Mapping[str, Any]) -> Optional[EpisodeSample]:
    task = rec.get("task")
    if task is None:
        return None
    success = bool(rec.get("success", False))
    raw_score = rec.get("score")
    score = float(raw_score) if raw_score is not None else (1.0 if success else 0.0)
    if score > 1.0:
        score = score / 100.0
    layout = int(rec.get("init_idx", rec.get("layout_id", 0)) or 0)
    return EpisodeSample(task=str(task), layout_id=layout, success=success, score=score)


def _load_loongforge_jsonl(fp: Path) -> List[EpisodeSample]:
    dedup: Dict[Tuple[str, int], EpisodeSample] = {}
    for line in fp.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        sample = _parse_loongforge_record(json.loads(line))
        if sample is not None:
            dedup[(sample.task, sample.layout_id)] = sample
    return list(dedup.values())


def _load_loongforge_single_json(fp: Path) -> List[EpisodeSample]:
    sample = _parse_loongforge_record(json.loads(fp.read_text(encoding="utf-8")))
    return [sample] if sample is not None else []


def _load_robodojo_result_json(fp: Path, *, task_override: Optional[str] = None) -> List[EpisodeSample]:
    data = json.loads(fp.read_text(encoding="utf-8"))
    details = data.get("details") or {}
    # RoboDojo path: .../<task>/<policy>/<embodiment>/<seed>_.../<timestamp>/_result.json
    task = task_override or (fp.parents[4].name if len(fp.parents) >= 5 else "unknown")
    samples: List[EpisodeSample] = []
    for key, entry in details.items():
        if not isinstance(entry, Mapping):
            continue
        try:
            layout = int(entry.get("layout_id", key))
        except (TypeError, ValueError):
            layout = 0
        success = bool(entry.get("success", False))
        score = float(entry.get("score", 1.0 if success else 0.0) or 0.0)
        samples.append(EpisodeSample(task=task, layout_id=layout, success=success, score=score))
    return samples


def _load_robodojo_tree(result_files: Sequence[Path], *, policy_filter: Optional[str] = None) -> List[EpisodeSample]:
    # Keep the latest timestamp folder per (task, policy, embodiment, run_dir).
    latest: Dict[Tuple[str, str, str, str], Tuple[str, Path]] = {}
    for fp in result_files:
        if len(fp.parents) < 5:
            continue
        ts_name = fp.parent.name
        run_name = fp.parents[1].name
        emb_name = fp.parents[2].name
        policy_name = fp.parents[3].name
        task_name = fp.parents[4].name
        if policy_filter and policy_name != policy_filter:
            continue
        key = (task_name, policy_name, emb_name, run_name)
        if key not in latest or ts_name > latest[key][0]:
            latest[key] = (ts_name, fp)
    samples: List[EpisodeSample] = []
    for (task_name, _, _, _), (_, fp) in sorted(latest.items()):
        samples.extend(_load_robodojo_result_json(fp, task_override=task_name))
    return samples


def _mean_pair(pairs: Iterable[MetricPair]) -> Optional[MetricPair]:
    items = list(pairs)
    if not items:
        return None
    return (
        round(sum(s for s, _ in items) / len(items), 2),
        round(sum(sr for _, sr in items) / len(items), 2),
    )


def aggregate_run(name: str, samples: Sequence[EpisodeSample]) -> RunSummary:
    """Aggregate episodes into RoboDojo per-task, per-dimension and Agent-Track averages."""
    by_task: Dict[str, List[EpisodeSample]] = {}
    for s in samples:
        by_task.setdefault(s.task, []).append(s)

    per_task: Dict[str, Tuple[int, float, float]] = {}
    for task, eps in sorted(by_task.items()):
        n = len(eps)
        score_pct = sum(e.score for e in eps) / n * 100.0
        sr_pct = sum(1 for e in eps if e.success) / n * 100.0
        per_task[task] = (n, round(score_pct, 2), round(sr_pct, 2))

    gen_std_pairs = [
        (per_task[t][1], per_task[t][2]) for t in DIMENSION_TASKS["generalization"] if t in per_task
    ]
    gen_rand_pairs = [
        (per_task[f"{t}_random"][1], per_task[f"{t}_random"][2])
        for t in DIMENSION_TASKS["generalization"]
        if f"{t}_random" in per_task
    ]
    gen_std = _mean_pair(gen_std_pairs)
    gen_rand = _mean_pair(gen_rand_pairs)
    gen_halves = [p for p in (gen_std, gen_rand) if p is not None]
    generalization = _mean_pair(gen_halves)

    precision = _mean_pair((per_task[t][1], per_task[t][2]) for t in DIMENSION_TASKS["precision"] if t in per_task)
    long_horizon = _mean_pair(
        (per_task[t][1], per_task[t][2]) for t in DIMENSION_TASKS["long-horizon"] if t in per_task
    )
    memory = _mean_pair((per_task[t][1], per_task[t][2]) for t in DIMENSION_TASKS["memory"] if t in per_task)
    open_dim = _mean_pair((per_task[t][1], per_task[t][2]) for t in DIMENSION_TASKS["open"] if t in per_task)

    core_dims = [p for p in (generalization, precision, long_horizon, memory) if p is not None]
    avg_wo_open = _mean_pair(core_dims)
    all_dims = [p for p in (generalization, precision, long_horizon, memory, open_dim) if p is not None]
    avg_all = _mean_pair(all_dims)

    metrics: Dict[str, Optional[MetricPair]] = {
        "generalization_std": gen_std,
        "generalization_rand": gen_rand,
        "generalization": generalization,
        "precision": precision,
        "long_horizon": long_horizon,
        "memory": memory,
        "open": open_dim,
        "avg_wo_open": avg_wo_open,
        "avg_all": avg_all,
    }
    return RunSummary(name=name, per_task=per_task, metrics=metrics, total_episodes=len(samples))


def _fmt_pair(pair: Optional[Sequence[float]]) -> str:
    if pair is None:
        return "-"
    return f"{pair[0]:.2f} / {pair[1]:.2f}%"


def _fmt_delta(ours: float, ref: float) -> str:
    diff = ours - ref
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.2f}"


def format_leaderboard_table(
    runs: Sequence[RunSummary] = (),
    *,
    include_starred: bool = False,
    leaderboard: Optional[Mapping[str, Any]] = None,
) -> str:
    """Format the RoboDojo Agent Track leaderboard with local runs ranked alongside community entries."""
    lb = load_leaderboard() if leaderboard is None else leaderboard
    mode_label = "RoboDojo-Agent* (Mixed: includes * rule-deviation entries)" if include_starred else "RoboDojo-Agent (Separate: compliant entries)"

    rows: List[Tuple[float, str, str, str, Dict[str, Optional[Sequence[float]]]]] = []
    for entry in lb["entries"]:
        if entry.get("starred") and not include_starred:
            continue
        label = f"{entry['model']}*" if entry.get("starred") else entry["model"]
        m = entry["metrics"]
        avg = m.get("avg_wo_open")
        sort_val = float(avg[0]) if avg is not None else -1.0
        rows.append((sort_val, label, entry["team"], entry["category"], m))

    for run in runs:
        avg = run.metrics.get("avg_wo_open") or run.metrics.get("avg_all")
        sort_val = float(avg[0]) if avg is not None else -1.0
        n_tasks = len(run.per_task)
        rows.append(
            (
                sort_val,
                f"**{run.name}**",
                f"Local ({n_tasks} tasks, {run.total_episodes} eps)",
                "agent",
                run.metrics,
            )
        )

    rows.sort(key=lambda r: (-r[0], r[1]))

    lines = [
        f"## {mode_label}",
        "",
        f"Reference snapshot: `{lb['source']}` ({lb['snapshot_date']}). Format: `Score / SR%`.",
        "",
        "| Rank | Model | Team / Source | Type | Gen (Std) | Gen (Rand) | Precision | Long-Horizon | Memory | Open | **Avg (w/o Open)** | Avg (All) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, (_, label, team, cat, m) in enumerate(rows, start=1):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(rank),
                    label,
                    team,
                    cat,
                    _fmt_pair(m.get("generalization_std")),
                    _fmt_pair(m.get("generalization_rand")),
                    _fmt_pair(m.get("precision")),
                    _fmt_pair(m.get("long_horizon")),
                    _fmt_pair(m.get("memory")),
                    _fmt_pair(m.get("open")),
                    f"**{_fmt_pair(m.get('avg_wo_open'))}**",
                    _fmt_pair(m.get("avg_all")),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def format_baseline_comparison(
    run: RunSummary,
    *,
    baselines: Sequence[str] = ("GPT-6 Astra", "DeepSeek V4.1 Flash"),
    leaderboard: Optional[Mapping[str, Any]] = None,
) -> str:
    """Compare one local run against reference baselines on the exact subset of tasks evaluated."""
    lb = load_leaderboard() if leaderboard is None else leaderboard
    per_task_ref: Mapping[str, Mapping[str, Sequence[float]]] = lb.get("per_task_baselines", {})
    evaluated_tasks = sorted(run.per_task)
    if not evaluated_tasks:
        return f"## {run.name}\n\nNo evaluated episodes found."

    lines = [
        f"## Per-Task & Matched-Subset Comparison: {run.name}",
        "",
        f"Evaluated `{len(evaluated_tasks)}` task config(s), `{run.total_episodes}` episode(s).",
        "",
        "### Matched-Subset Summary (averaged over tasks shared with each baseline)",
        "",
        "| Baseline | Shared Tasks | Ours (Score / SR%) | Baseline (Score / SR%) | Δ Score | Δ SR (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for base_name in baselines:
        ref_map = per_task_ref.get(base_name, {})
        shared = [t for t in evaluated_tasks if t in ref_map]
        if not shared:
            lines.append(f"| {base_name} | 0 | - | - | - | - |")
            continue
        ours_score = sum(run.per_task[t][1] for t in shared) / len(shared)
        ours_sr = sum(run.per_task[t][2] for t in shared) / len(shared)
        ref_score = sum(ref_map[t][0] for t in shared) / len(shared)
        ref_sr = sum(ref_map[t][1] for t in shared) / len(shared)
        lines.append(
            f"| {base_name} | {len(shared)} | {ours_score:.2f} / {ours_sr:.2f}% | "
            f"{ref_score:.2f} / {ref_sr:.2f}% | {_fmt_delta(ours_score, ref_score)} | {_fmt_delta(ours_sr, ref_sr)} |"
        )

    lines.extend(["", "### Per-Task Breakdown", ""])
    header = ["Task", "Dimension", "N", "Ours (Score / SR%)"]
    for base_name in baselines:
        header.append(f"{base_name}")
        header.append(f"Δ vs {base_name}")
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| --- | --- | ---: | " + " | ".join(["---:"] * (len(header) - 3)) + " |")

    for task in evaluated_tasks:
        n, score, sr = run.per_task[task]
        dim = task_dimension(task) or "-"
        if task.endswith("_random"):
            dim = f"{dim} (rand)"
        elif task in GENERALIZATION_TASKS:
            dim = f"{dim} (std)"
        cells = [f"`{task}`", dim, str(n), f"{score:.2f} / {sr:.2f}%"]
        for base_name in baselines:
            ref = per_task_ref.get(base_name, {}).get(task)
            if ref is None:
                cells.extend(["-", "-"])
            else:
                cells.append(f"{ref[0]:.2f} / {ref[1]:.2f}%")
                cells.append(f"{_fmt_delta(score, ref[0])} / {_fmt_delta(sr, ref[1])}%")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_comparison_report(
    runs: Sequence[RunSummary],
    *,
    include_starred: bool = False,
    baselines: Sequence[str] = ("GPT-6 Astra", "DeepSeek V4.1 Flash"),
) -> str:
    """Full Markdown report combining the Agent Track leaderboard and per-run baseline comparisons."""
    lb = load_leaderboard()
    sections = [format_leaderboard_table(runs, include_starred=include_starred, leaderboard=lb)]
    for run in runs:
        sections.append(format_baseline_comparison(run, baselines=baselines, leaderboard=lb))
    return "\n\n".join(sections) + "\n"
