# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark-aware planning: turn a run config into the shards the coordinator dispatches.

Dispatching is benchmark-agnostic (a shard is just a subprocess with some config
overrides), but *how you slice a benchmark into units* is not: LIBERO is a
suite x task x episode grid, RoboTwin slices by seed, CALVIN by sequence count,
SimplerEnv/ManiSkill run a single episode per invocation.

So a shard is a plain ``{"id", "overrides", "expected"}`` record -- an id for
attribution, a config override patch, and how many episodes it must produce --
and one planner per benchmark family produces them. The family key comes from
``benchmark_family``, the same function ``run.py`` uses to pick a runner, so
"which runner" and "how to shard" cannot drift apart.
"""

from __future__ import annotations

import pathlib
from typing import Any, Callable, Dict, List, Tuple

import yaml

Shard = Dict[str, Any]
Planner = Callable[[Dict[str, Any], int], List[Shard]]


def benchmark_family(config: Dict[str, Any]) -> str:
    """Normalise ``benchmark.name`` to the family that owns this config."""
    benchmark = config.get("benchmark") or {}
    if not isinstance(benchmark, dict):
        raise ValueError("benchmark section must be a mapping")
    name = str(benchmark.get("name") or "").lower()
    if name == "libero" or name.startswith("libero_"):
        return "libero"
    if name in {"calvin", "simplerenv", "robotwin", "maniskill", "robolab", "robodojo", "molmospaces", "robocasa365"}:
        return name
    raise ValueError(f"Unsupported benchmark.name: {benchmark.get('name')!r}")


def chunk_size(total_episodes: int, total_workers: int, units_per_slot: int = 4) -> int:
    """Episodes per shard so there are ~``units_per_slot`` shards per worker slot."""
    target = max(1, total_workers) * max(1, units_per_slot)
    return max(1, -(-max(1, total_episodes) // target))  # ceil division


def _ranges(start: int, count: int, chunk: int) -> List[Tuple[int, int]]:
    """Split ``count`` items from ``start`` into contiguous ``(start, count)`` chunks."""
    out: List[Tuple[int, int]] = []
    offset = start
    while offset < start + count:
        size = min(chunk, start + count - offset)
        out.append((offset, size))
        offset += size
    return out


def _benchmark(config: Dict[str, Any]) -> Dict[str, Any]:
    return config.get("benchmark") or {}


def _seed_mode(config: Dict[str, Any]) -> str:
    """Env seeding granularity (``per_episode`` default, ``per_task`` official FastWAM)."""
    return str(_benchmark(config).get("env_seed_mode") or "per_episode")


def _scene_snapshot_dir(config: Dict[str, Any]) -> str:
    """Directory of pre-reset RNG snapshots (empty = not configured)."""
    return str(_benchmark(config).get("scene_snapshot_dir") or "")


def _suites(config: Dict[str, Any]) -> List[str]:
    """Suites to evaluate: ``benchmark.suites`` (list) or the single ``benchmark.suite``."""
    benchmark = _benchmark(config)
    suites = benchmark.get("suites")
    if suites:
        return [str(s) for s in suites]
    return [str(benchmark.get("suite") or benchmark.get("name"))]


def _libero_task_ids(config: Dict[str, Any], suite: str) -> List[int]:
    """Task list for a LIBERO suite (explicit ``task_ids`` or the suite's own task count)."""
    benchmark = _benchmark(config)
    explicit = benchmark.get("task_ids")
    if explicit:
        return [int(task) for task in explicit]
    from libero.libero import benchmark as libero_benchmark  # only the eval env has this

    n_tasks = libero_benchmark.get_benchmark_dict()[suite]().n_tasks
    max_tasks = int(benchmark.get("max_tasks") or 0)
    if max_tasks > 0:
        n_tasks = min(n_tasks, max_tasks)
    return list(range(n_tasks))


def plan_libero(config: Dict[str, Any], total_workers: int) -> List[Shard]:
    """LIBERO: suite x task x episode, chunked so a fast slot can steal work."""
    benchmark = _benchmark(config)
    episodes_per_task = int(benchmark.get("episodes_per_task") or 1)
    per_suite = [(suite, _libero_task_ids(config, suite)) for suite in _suites(config)]
    total = max(1, sum(len(tasks) for _, tasks in per_suite) * max(1, episodes_per_task))
    chunk = chunk_size(total, total_workers)
    # Explicit chunk size: one worker runs several episodes in the same process,
    # amortising the torch/robosuite import that otherwise dominates short units.
    explicit_chunk = int(benchmark.get("episodes_per_chunk") or 0)
    if explicit_chunk > 0:
        chunk = max(1, explicit_chunk)
    overrides = benchmark.get("suite_overrides") or {}
    # Optional: run several tasks in one worker process. LIBERO's official
    # protocol is one episode per task, so without this every episode pays a
    # fresh torch/robosuite import (dominant on a slow shared filesystem).
    # Default 1 keeps the original one-task-per-shard plan.
    tasks_per_unit = max(1, int(benchmark.get("tasks_per_unit") or 1))
    shards: List[Shard] = []
    for suite, tasks in per_suite:
        # In per_task mode the env is seeded once per process and reused, so the
        # scene an episode sees is (run.seed, reset count in this process).
        # Splitting a task across processes would replay the first scenes, so
        # one task must map to exactly one shard.
        suite_mode = str((overrides.get(suite) or {}).get("env_seed_mode") or _seed_mode(config))
        # With RNG snapshots every episode restores its own pre-reset state, so the
        # normal episode-level chunking is safe even under per_task.
        if suite_mode == "per_task" and not _scene_snapshot_dir(config):
            suite_chunk = max(1, episodes_per_task)
            group_size = 1
        else:
            suite_chunk = chunk
            group_size = tasks_per_unit
        for start in range(0, len(tasks), group_size):
            group = tasks[start:start + group_size]
            for offset, count in _ranges(0, episodes_per_task, suite_chunk):
                patch = {
                    "suite": suite,
                    "task_ids": group,
                    "episode_offset": offset,
                    "episodes_per_task": count,
                }
                patch.update(overrides.get(suite) or {})
                task_label = f"{group[0]}" if len(group) == 1 else f"{group[0]}-{group[-1]}"
                shards.append(
                    {
                        "id": f"{suite}/task={task_label}/eps={offset}-{offset + count - 1}",
                        "overrides": {"benchmark": patch},
                        "expected": count * len(group),
                        "_schedule_group": suite,
                        "_estimated_cost": int(
                            patch.get("max_steps")
                            or benchmark.get("max_steps")
                            or {"libero_10": 700}.get(suite, 400)
                        ),
                    }
                )
    return _order_shards(shards, config)


def plan_episode_indexed(config: Dict[str, Any], total_workers: int) -> List[Shard]:
    """SimplerEnv / ManiSkill: the runner plays exactly one episode per invocation."""
    benchmark = _benchmark(config)
    task = str(benchmark.get("task_name") or benchmark.get("suite") or benchmark.get("name"))
    episodes = int(benchmark.get("episodes_per_task") or benchmark.get("num_episodes") or 1)
    start = int(benchmark.get("episode_offset") or 0)
    return [
        {
            "id": f"{task}/episode={episode}",
            "overrides": {"benchmark": {"task_name": task, "episode_idx": episode}},
            "expected": 1,
        }
        for episode in range(start, start + episodes)
    ]


def _robotwin_all_tasks(config: Dict[str, Any]) -> List[str]:
    """Task names from RoboTwin's official per-task step-limit file."""
    root = (config.get("env") or {}).get("robotwin_root")
    if not root:
        raise ValueError(
            "benchmark.tasks='all' requires env.robotwin_root to locate task_config/_eval_step_limit.yml"
        )
    path = pathlib.Path(root) / "task_config" / "_eval_step_limit.yml"
    if not path.is_file():
        raise ValueError(f"RoboTwin step-limit file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return sorted(str(name) for name in data)


def _robotwin_step_limits(config: Dict[str, Any]) -> Dict[str, int]:
    """Official per-task step limits (empty when the file is unavailable)."""
    root = (config.get("env") or {}).get("robotwin_root")
    if not root:
        return {}
    path = pathlib.Path(root) / "task_config" / "_eval_step_limit.yml"
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(name): int(value) for name, value in data.items() if value is not None}


def _interleave(per_task: List[List[Shard]]) -> List[Shard]:
    """Round-robin across tasks so the first wave mixes every task."""
    out: List[Shard] = []
    depth = max((len(items) for items in per_task), default=0)
    for index in range(depth):
        for items in per_task:
            if index < len(items):
                out.append(items[index])
    return out


def _order_shards(shards: List[Shard], config: Dict[str, Any]) -> List[Shard]:
    """Apply the benchmark-independent dispatch order to prepared shards."""
    order = str(_benchmark(config).get("plan_order") or "task").strip().lower()
    groups: Dict[str, List[Shard]] = {}
    for shard in shards:
        group = str(shard.get("_schedule_group") or shard["id"])
        groups.setdefault(group, []).append(shard)
    per_group = list(groups.values())
    if order == "task":
        ordered = [shard for group in per_group for shard in group]
    elif order == "interleave":
        ordered = _interleave(per_group)
    elif order in ("lpt", "lpt_long"):
        per_group.sort(
            key=lambda group: -max(float(item.get("_estimated_cost", 0)) for item in group)
        )
        if order == "lpt":
            ordered = _interleave(per_group)
        else:
            threshold = int(_benchmark(config).get("long_task_steps") or 0)
            long_groups = [
                group for group in per_group
                if max(float(item.get("_estimated_cost", 0)) for item in group) >= threshold
            ]
            short_groups = [group for group in per_group if group not in long_groups]
            ordered = _interleave(long_groups) + _interleave(short_groups)
    else:
        raise ValueError(
            "benchmark.plan_order must be one of ['task', 'interleave', 'lpt', 'lpt_long'], "
            f"got {order!r}"
        )
    for shard in ordered:
        shard.pop("_schedule_group", None)
        shard.pop("_estimated_cost", None)
    return ordered


def robotwin_tasks(config: Dict[str, Any]) -> List[str]:
    """Resolve the task list for a RoboTwin run.

    Accepts ``benchmark.tasks`` (a list or one string, ``all``/``*`` expands to the
    official task set) and falls back to the single ``benchmark.task_name``.
    """
    benchmark = _benchmark(config)
    tasks = benchmark.get("tasks")
    if isinstance(tasks, str):
        tasks = [tasks]
    if tasks:
        names = [str(task) for task in tasks]
        if len(names) == 1 and names[0].strip().lower() in {"all", "*"}:
            names = _robotwin_all_tasks(config)
        seen: set = set()
        return [name for name in names if not (name in seen or seen.add(name))]
    task = str(benchmark.get("task_name") or "")
    return [task] if task else []


def plan_robotwin(config: Dict[str, Any], total_workers: int) -> List[Shard]:
    """RoboTwin: task x task-config x seed range (episodes are seeds, not an index).

    ``benchmark.tasks`` (or ``"all"``) fans one run out over several tasks; each
    task gets its own seed range and its own ``seed_stride``.

    ``seed_stride`` is the width of one full round (all shard blocks). The runner
    advances by it when a seed is unstable, so the retry lands in that shard's
    next block instead of crossing into a neighbour's seed range.
    """
    benchmark = _benchmark(config)
    tasks = robotwin_tasks(config)
    if not tasks:
        raise ValueError("robotwin planning needs benchmark.task_name or benchmark.tasks")
    task_config = str(benchmark.get("task_config") or "demo_clean")
    episodes = int(benchmark.get("episodes_per_task") or benchmark.get("test_num") or 1)
    # Consume mode takes its seeds from the cache, so start_seed (a seed value) no
    # longer applies; shard ranges must start at cache index 0 instead of at
    # whatever seed the caller configured.
    consume_cache = bool(benchmark.get("offline_expert_check"))
    start = int(
        benchmark.get("episode_offset")
        or (0 if consume_cache else benchmark.get("start_seed") or 0)
    )
    # An explicit episode chunk keeps one worker process on the same task (helps
    # amortise RoboTwin's import cost); otherwise spread every task wide.
    chunk_override = int(benchmark.get("episodes_per_chunk") or 0)
    # Offline expert-check scan may be split across workers: each shard walks its
    # own residue class of the candidate seed space (start+i, stride=k) and writes
    # a part file; a merge step joins the parts afterwards.
    scan_shards = int(benchmark.get("offline_expert_check_scan_shards") or 1)
    limits = _robotwin_step_limits(config)
    # k=1 is the non-sharded case of the same scheme: one shard, stride 1.
    if benchmark.get("offline_expert_check_scan"):
        per_task = []
        for task in tasks:
            per_shard = -(-episodes // scan_shards)
            per_task.append(
                [
                    {
                        "id": f"{task}/{task_config}/scan-part{i}",
                        "overrides": {
                            "benchmark": {
                                "task_name": task,
                                "task_config": task_config,
                                "start_seed": start + i,
                                "test_num": per_shard,
                                "seed_stride": scan_shards,
                                "offline_expert_check_part": i,
                            }
                        },
                        "expected": per_shard,
                        "_schedule_group": task,
                        "_estimated_cost": limits.get(task, 0),
                    }
                    for i in range(scan_shards)
                ]
            )
    else:
        # A few tasks dominate the makespan (1,200-1,700 step limits are 2-4x a
        # 400-step task). Giving only those a finer chunk keeps the last unit's
        # tail short instead of paying it on every task.
        long_steps = int(benchmark.get("long_task_steps") or 0)
        long_chunk = int(benchmark.get("long_task_episodes_per_chunk") or 0)
        per_task = []
        for task in tasks:
            chunk = chunk_override
            if long_chunk > 0 and long_steps > 0 and limits.get(task, 0) >= long_steps:
                chunk = long_chunk
            if chunk <= 0:
                chunk = chunk_size(episodes, total_workers)
            ranges = list(_ranges(start, episodes, chunk))
            # One unit = one sequential seed walk: an unstable scene advances to
            # the next seed (+1), exactly like the legacy single-process run.
            # With several units each walks its own block and skips past the
            # other blocks, so it advances by the full stride instead.
            seed_stride = 1 if len(ranges) == 1 else len(ranges) * chunk
            per_task.append(
                [
                    {
                        "id": f"{task}/{task_config}/seed={seed}-{seed + count - 1}",
                        "overrides": {
                            "benchmark": {
                                "task_name": task,
                                "task_config": task_config,
                                "start_seed": seed,
                                "test_num": count,
                                "seed_stride": seed_stride,
                                # Explicit cache index for consume mode; keeps
                                # start_seed meaning a seed value everywhere.
                                **(
                                    {"offline_expert_check_offset": seed}
                                    if consume_cache
                                    else {}
                                ),
                            }
                        },
                        "expected": count,
                        "_schedule_group": task,
                        "_estimated_cost": limits.get(task, 0),
                    }
                    for seed, count in ranges
                ]
            )

    return _order_shards([shard for items in per_task for shard in items], config)


def plan_calvin(config: Dict[str, Any], total_workers: int) -> List[Shard]:
    """CALVIN: task-suite x sequence count.

    One shard only -- the runner takes ``num_sequences`` from the front of the
    sequence list and has no offset, so it cannot be sliced further yet.
    """
    benchmark = _benchmark(config)
    suite = str(benchmark.get("task_suite_name") or benchmark.get("suite") or "task_D_D")
    sequences = int(benchmark.get("num_sequences") or benchmark.get("episodes_per_task") or 1)
    return [
        {
            "id": f"{suite}/sequences=0-{sequences - 1}",
            "overrides": {"benchmark": {"task_suite_name": suite, "num_sequences": sequences}},
            "expected": sequences,
        }
    ]


def robolab_tasks(config: Dict[str, Any]) -> List[str]:
    """Resolve the RoboLab task list from ``benchmark.tasks`` or ``benchmark.task_name``."""
    benchmark = _benchmark(config)
    tasks = benchmark.get("tasks")
    if isinstance(tasks, str):
        tasks = [tasks]
    if tasks:
        seen: set = set()
        return [str(task) for task in tasks if not (task in seen or seen.add(task))]
    task = str(benchmark.get("task_name") or "")
    if not task:
        raise ValueError("robolab planning needs benchmark.task_name or benchmark.tasks")
    return [task]


def plan_robolab(config: Dict[str, Any], total_workers: int) -> List[Shard]:
    """RoboLab: one shard per task, ``episodes_per_task`` episodes inside it.

    RoboLab steps ``num_envs`` environments in lockstep inside one Isaac Sim
    process and resets them together once per run, so a task is the natural
    unit: the shard pins ``num_envs`` / ``num_runs`` / ``seed`` and the runner
    emits one record per (run, env). Splitting a task across processes would
    replay the same scene sequence, which is exactly the ``per_task`` trap.
    """
    benchmark = _benchmark(config)
    tasks = robolab_tasks(config)
    num_envs = max(1, int(benchmark.get("num_envs") or 1))
    episodes = int(benchmark.get("episodes_per_task") or num_envs)
    if episodes % num_envs:
        raise ValueError(
            f"robolab episodes_per_task={episodes} must be a multiple of num_envs={num_envs} "
            "(episodes = num_envs * num_runs)"
        )
    runs = episodes // num_envs
    offset = int(benchmark.get("episode_offset") or 0)
    if benchmark.get("seed") is not None:
        base_seed = int(benchmark["seed"])
    else:
        base_seed = int((config.get("run") or {}).get("seed") or 0)
    return [
        {
            "id": f"{task}/seed={base_seed + offset}",
            "overrides": {
                "benchmark": {
                    "task_name": task,
                    "seed": base_seed + offset,
                    "num_envs": num_envs,
                    "num_runs": runs,
                }
            },
            "expected": episodes,
        }
        for task in tasks
    ]


def robocasa365_tasks(config: Dict[str, Any]) -> List[str]:
    """Resolve the RoboCasa365 task list from ``benchmark.tasks`` or ``benchmark.task_name``."""
    from loongforge.evaluation.embodied.adapters.robocasa365 import resolve_robocasa365_tasks

    benchmark = _benchmark(config)
    return resolve_robocasa365_tasks(benchmark.get("tasks"), str(benchmark.get("task_name") or ""))


def _robocasa365_seed_mode(config: Dict[str, Any]) -> str:
    """Resolve ``benchmark.env_seed_mode`` for RoboCasa365 (defaults to ``per_task``)."""
    mode = str(_benchmark(config).get("env_seed_mode") or "per_task").strip().lower()
    if mode not in {"per_task", "per_episode"}:
        raise ValueError(
            f"benchmark.env_seed_mode must be 'per_task' or 'per_episode', got {mode!r}"
        )
    return mode


def plan_robocasa365(config: Dict[str, Any], total_workers: int) -> List[Shard]:
    """RoboCasa365: task or episode-chunk shards ordered by horizon.

    In default ``per_task`` mode without ``benchmark.scene_snapshot_dir``, each
    task stays in a single shard (``episode_offset=0``) so sequential resets
    preserve the official RNG stream. With ``benchmark.scene_snapshot_dir`` (or
    ``env_seed_mode: per_episode``), tasks split by ``episodes_per_chunk`` and
    optional ``long_task_steps`` / ``long_task_episodes_per_chunk`` so heavy
    4,350-step tasks fan out across slots under ``plan_order: lpt_long``.
    """
    from loongforge.evaluation.embodied.adapters.robocasa365 import get_robocasa365_horizon

    benchmark = _benchmark(config)
    tasks = robocasa365_tasks(config)
    episodes = max(1, int(benchmark.get("episodes_per_task") or 50))
    if benchmark.get("seed") is not None:
        base_seed = int(benchmark["seed"])
    else:
        base_seed = int((config.get("run") or {}).get("seed") or 0)
    seed_mode = _robocasa365_seed_mode(config)
    can_split = bool(_scene_snapshot_dir(config)) or seed_mode == "per_episode"
    chunk_override = int(benchmark.get("episodes_per_chunk") or 0)
    long_steps = int(benchmark.get("long_task_steps") or 0)
    long_chunk = int(benchmark.get("long_task_episodes_per_chunk") or 0)
    auto_chunk = min(episodes, chunk_size(episodes * max(1, len(tasks)), total_workers))

    shards: List[Shard] = []
    for task in tasks:
        try:
            horizon = get_robocasa365_horizon(task, fallback_to_pkg=False)
        except ValueError:
            horizon = int(benchmark.get("max_steps") or 1000)
        if not can_split:
            ranges = [(0, episodes)]
        else:
            chunk = chunk_override
            if long_chunk > 0 and long_steps > 0 and horizon >= long_steps:
                chunk = long_chunk
            if chunk <= 0:
                chunk = auto_chunk
            ranges = list(_ranges(0, episodes, min(episodes, max(1, chunk))))
        for offset, count in ranges:
            shards.append(
                {
                    "id": f"{task}/eps={offset}-{offset + count - 1}",
                    "overrides": {
                        "benchmark": {
                            "task_name": task,
                            "episode_offset": offset,
                            "episodes_per_task": count,
                            "seed": base_seed,
                        }
                    },
                    "expected": count,
                    "_schedule_group": task,
                    "_estimated_cost": horizon,
                }
            )
    return _order_shards(shards, config)


PLANNERS: Dict[str, Planner] = {
    "libero": plan_libero,
    "calvin": plan_calvin,
    "robotwin": plan_robotwin,
    "simplerenv": plan_episode_indexed,
    "maniskill": plan_episode_indexed,
    "robolab": plan_robolab,
    "molmospaces": plan_episode_indexed,
    "robocasa365": plan_robocasa365,
}


def _assert_per_task_not_split(config: Dict[str, Any], shards: List[Shard]) -> None:
    """Reject a plan that spreads one task over several processes in ``per_task`` mode.

    The planner already keeps one task per shard here; this is the backstop for a
    hand-built or future planner, where the split would silently change scenes.
    A configured snapshot directory makes the split safe, so it is allowed.
    """
    if _scene_snapshot_dir(config):
        return
    family = benchmark_family(config)
    default_mode = _robocasa365_seed_mode(config) if family == "robocasa365" else _seed_mode(config)
    seen = set()
    for shard in shards:
        patch = (shard.get("overrides") or {}).get("benchmark") or {}
        mode = str(patch.get("env_seed_mode") or default_mode)
        if mode != "per_task":
            continue
        if family == "robocasa365":
            key: Tuple[Any, ...] = (patch.get("task_name"),)
        else:
            key = (patch.get("suite"), tuple(patch.get("task_ids") or ()))
        if int(patch.get("episode_offset") or 0) > 0 or key in seen:
            raise ValueError(
                "env_seed_mode='per_task' cannot split a task across processes: "
                f"shard {shard.get('id')!r} would replay earlier scenes. "
                "Use one shard per task (episode_offset=0) or per_episode seeding."
            )
        seen.add(key)


def plan_shards(config: Dict[str, Any], total_workers: int) -> List[Shard]:
    """Shards for this config, via the planner for its benchmark family."""
    family = benchmark_family(config)
    if family == "robodojo":
        from loongforge.evaluation.embodied.orchestrator.runners.robodojo import planning as robodojo_planning

        return robodojo_planning.plan_robodojo(config, total_workers)
    shards = PLANNERS[family](config, total_workers)
    if family in {"libero", "robocasa365"}:
        _assert_per_task_not_split(config, shards)
    return shards
