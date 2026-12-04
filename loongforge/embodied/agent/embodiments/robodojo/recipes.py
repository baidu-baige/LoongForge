# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Loader for official RoboDojo per-task wiki recipes (dimension, description, scoring ladder)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, Optional

BUNDLED_RECIPE_DIR = Path(__file__).with_name("recipes")


def use_task_recipe(env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether to include the per-task recipe (default True; disable with LOONGFORGE_AGENT_USE_RECIPE=0)."""
    mapping = os.environ if env is None else env
    raw = (mapping.get("LOONGFORGE_AGENT_USE_RECIPE") or mapping.get("L4_INSPECT_USE_RECIPE") or "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def load_task_recipe(
    task_name: Optional[str],
    *,
    robodojo_root: Optional[os.PathLike | str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Return the official RoboDojo wiki recipe markdown for ``task_name``, or None if unavailable.

    ``*_random`` variants share the base task's recipe. Checks ``<robodojo_root>/XPolicyLab/policy/
    GPT_6_Astra_Direct_EEF/inspect/recipes`` first, falling back to the bundled recipes directory.
    """
    if not task_name or not use_task_recipe(env):
        return None
    if Path(task_name).name != task_name:
        return None
    base = task_name[:-7] if task_name.endswith("_random") else task_name
    filename = f"{base}.md"

    candidates = []
    root = robodojo_root or (os.environ if env is None else env).get("ROBODOJO_ROOT")
    if root:
        candidates.append(
            Path(root) / "XPolicyLab" / "policy" / "GPT_6_Astra_Direct_EEF" / "inspect" / "recipes" / filename
        )
    candidates.append(BUNDLED_RECIPE_DIR / filename)

    for path in candidates:
        if path.is_file():
            return path.read_text(encoding="utf-8").strip()
    return None
