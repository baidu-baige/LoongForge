# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Official RoboDojo simulation task inventory and capability dimensions.

Matches ``scripts/internal/task_inventory.py`` and ``summarize_result.py`` in
https://github.com/RoboDojo-Benchmark/RoboDojo: 42 canonical tasks across five
capability dimensions, plus 12 ``_random`` variants under Generalization (54
runnable task configs total).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

DIMENSION_TASKS: Dict[str, Tuple[str, ...]] = {
    "generalization": (
        "stack_bowls",
        "push_T",
        "pack_objects_into_box",
        "fold_clothes",
        "hang_mugs",
        "sweep_blocks",
        "pour_liquid_into_cup",
        "make_toast",
        "arrange_largest_number",
        "sort_nesting_dolls_by_size",
        "store_laptop_and_headphones",
        "stack_blocks",
    ),
    "precision": (
        "fasten_screws",
        "plug_in_charger",
        "insert_tubes",
        "pour_balls_into_vase",
        "play_Xylophone",
        "deposit_coin",
        "insert_key",
        "build_tower",
    ),
    "long-horizon": (
        "put_bottles_into_dustbin",
        "fill_pen_holder",
        "classify_objects",
        "play_tic_tac_toe",
        "fill_egg_holder",
        "organize_table",
        "make_kong",
        "play_stacking_toy",
    ),
    "memory": (
        "cover_blocks",
        "match_and_pick_from_conveyor",
        "swap_blocks",
        "swap_T",
        "press_by_number",
        "imitate_sorting_sequence",
    ),
    "open": (
        "align_blocks",
        "general_pickup",
        "stack_blocks_by_language",
        "solve_equation",
        "classify_objects_by_language",
        "pick_from_conveyor_by_image",
        "store_tools_in_toolbox",
        "pour_by_language",
    ),
}

DIMENSION_ALIASES: Dict[str, str] = {
    "gen": "generalization",
    "generalisation": "generalization",
    "generalization_std": "generalization",
    "generalization_rand": "generalization",
    "mem": "memory",
    "prec": "precision",
    "long": "long-horizon",
    "long_horizon": "long-horizon",
    "longhorizon": "long-horizon",
    "open-ended": "open",
    "open_ended": "open",
    "openended": "open",
}

GENERALIZATION_TASKS = frozenset(DIMENSION_TASKS["generalization"])
ALL_BASE_TASKS: Tuple[str, ...] = tuple(task for tasks in DIMENSION_TASKS.values() for task in tasks)
ALL_RANDOM_TASKS: Tuple[str, ...] = tuple(f"{task}_random" for task in DIMENSION_TASKS["generalization"])
ALL_RUNNABLE_TASKS: Tuple[str, ...] = ALL_BASE_TASKS + ALL_RANDOM_TASKS

# Official RoboDojo episode counts per seed: 25 std + 25 random for Generalization, 50 for others.
PAIRED_HALF_EPISODES = 25
STANDALONE_EPISODES = 50


def normalize_dimension(name: str) -> str:
    """Resolve aliases to a canonical capability dimension name."""
    key = name.strip().lower()
    key = DIMENSION_ALIASES.get(key, key)
    if key not in DIMENSION_TASKS:
        raise ValueError(f"unknown RoboDojo dimension {name!r}; choose from {', '.join(DIMENSION_TASKS)}")
    return key


def task_dimension(task_name: str) -> Optional[str]:
    """Capability dimension of a base or ``_random`` task, or None if unknown."""
    base = task_name[:-7] if task_name.endswith("_random") else task_name
    for dimension, tasks in DIMENSION_TASKS.items():
        if base in tasks:
            return dimension
    return None


def default_episode_count(task_name: str) -> int:
    """Official episode count per seed for one runnable task config."""
    base = task_name[:-7] if task_name.endswith("_random") else task_name
    return PAIRED_HALF_EPISODES if base in GENERALIZATION_TASKS else STANDALONE_EPISODES


def tasks_for_suite(suite: str, *, include_random: bool = True) -> List[str]:
    """Expand a suite/dimension specifier into an ordered list of runnable task names.

    Supported ``suite`` values:
    - ``"robodojo"`` / ``"all"``: all 42 base tasks (+ 12 ``_random`` variants if ``include_random``)
    - ``"agent"`` / ``"wo_open"``: the 4 Agent-Track primary dimensions (excluding ``open``)
    - ``"generalization_std"`` / ``"generalization_rand"``: standard or random half only
    - any canonical dimension name or alias (e.g. ``"memory"``, ``"long_horizon"``),
      or a comma-separated combination of them.
    """
    key = suite.strip().lower()
    if key in ("robodojo", "all"):
        tasks = list(ALL_BASE_TASKS)
        if include_random:
            tasks.extend(ALL_RANDOM_TASKS)
        return tasks
    if key in ("agent", "wo_open", "without_open"):
        dims = ("generalization", "precision", "long-horizon", "memory")
        tasks = [t for d in dims for t in DIMENSION_TASKS[d]]
        if include_random:
            tasks.extend(ALL_RANDOM_TASKS)
        return tasks
    if key == "generalization_std":
        return list(DIMENSION_TASKS["generalization"])
    if key == "generalization_rand":
        return list(ALL_RANDOM_TASKS)

    result: List[str] = []
    for part in suite.split(","):
        part = part.strip()
        if not part:
            continue
        low = part.lower()
        if low == "generalization_std":
            result.extend(DIMENSION_TASKS["generalization"])
        elif low == "generalization_rand":
            result.extend(ALL_RANDOM_TASKS)
        else:
            dim = normalize_dimension(part)
            result.extend(DIMENSION_TASKS[dim])
            if dim == "generalization" and include_random:
                result.extend(ALL_RANDOM_TASKS)
    return result


def resolve_task_selection(suite: str, tasks_spec: Optional[str], *, include_random: bool = True) -> List[str]:
    """Resolve ``--tasks`` for RoboDojo: explicit names, ``all``, or index ranges into ``suite``."""
    pool = tasks_for_suite(suite, include_random=include_random)
    if not tasks_spec or tasks_spec.strip().lower() == "all":
        return pool
    known = set(ALL_RUNNABLE_TASKS)
    selected: List[str] = []
    for raw in tasks_spec.split(","):
        token = raw.strip()
        if not token:
            continue
        if token in known:
            selected.append(token)
        elif "-" in token and all(p.isdigit() for p in token.split("-", 1)):
            low, high = (int(p) for p in token.split("-", 1))
            for idx in range(low, high + 1):
                selected.append(pool[idx])
        elif token.isdigit():
            selected.append(pool[int(token)])
        else:
            # Allow forward compatibility for custom / newly added RoboDojo tasks.
            selected.append(token)
    return selected
