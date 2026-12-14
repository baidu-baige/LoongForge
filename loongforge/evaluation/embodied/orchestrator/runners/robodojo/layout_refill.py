# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Keep official layout IDs, but allocate replacements across concurrent RoboDojo shards."""

from __future__ import annotations

import fcntl
import json
import os
import re
from functools import wraps
from pathlib import Path

from . import sim_patches

PLAN_ENV = "LOONGFORGE_ROBODOJO_LAYOUT_PLAN"
_TARGET = "env.seed_manager.seed_manager"
_FINGERPRINTS = {
    "SeedManager.init_eval": "1690e46b7788ed20",
    "SeedManager.get_seeds": "0bd25e4506368203",
}


def available_layouts(directory: Path, task: str) -> list[int]:
    """Official IDs index numerically sorted files; the filename suffix is not the ID."""
    pattern = re.compile(rf"{re.escape(task)}_\d+\.json")
    return list(range(sum(bool(pattern.fullmatch(path.name)) for path in directory.iterdir())))


def take_spares(path: Path, owner: str, candidates: list[int], count: int) -> list[int]:
    """Atomically give a layout to one shard for the lifetime of this round.

    A retry uses the same owner. Already completed or abandoned layouts were filtered by
    the official resume manifest before this function is called. A different shard can
    never replay a claim, even if the first process died before persisting its results.
    """
    if count <= 0 or not candidates:
        return []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        claims = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        selected = [i for i in candidates if claims.get(str(i)) == owner][:count]
        selected += [i for i in candidates if str(i) not in claims][:count - len(selected)]
        if any(str(i) not in claims for i in selected):
            claims.update({str(i): owner for i in selected})
            temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            temp.write_text(json.dumps(claims, sort_keys=True), encoding="utf-8")
            os.replace(temp, path)
        return selected


def _apply(module) -> None:
    init_eval = module.SeedManager.init_eval
    get_seeds = module.SeedManager.get_seeds

    @wraps(init_eval)
    def init(self, completed_layout_ids=None, abandoned_layout_ids=None):
        init_eval(self, completed_layout_ids, abandoned_layout_ids)
        self._loongforge_refill = None
        plan_path = os.environ.get(PLAN_ENV)
        if not plan_path:
            return
        plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
        if (
            plan["run_id"] != os.environ.get("ROBODOJO_RUN_ID")
            or plan["task_name"] != self.task_name
            or plan["env_cfg_type"] != self.config_name
            or plan["seed"] != self.eval_seed
        ):
            raise ValueError("RoboDojo refill plan does not match the official seed manager")
        eligible = set(plan["fallback_layout_ids"])
        done = set(completed_layout_ids or ())
        missing = [layout for layout in plan["layout_ids"] if layout not in done]
        # Use the same slots as the runner. Filter already-filled slots here, not in
        # the official abandoned list: a refill does not imply a PhysX abandonment.
        primary = set(missing[len(done & eligible):])
        candidates = [i for i in self.seed_list if i in eligible]
        self.seed_list = [i for i in self.seed_list if i in primary]
        self.ed_idx = len(self.seed_list)
        self._loongforge_refill = (Path(plan["pool"]), plan["run_id"], candidates)

    @wraps(get_seeds)
    def get(self, max_count=None):
        refill = getattr(self, "_loongforge_refill", None)
        if refill is not None and max_count is not None:
            pool, owner, candidates = refill
            need = min(self.num_envs, int(max_count)) - (self.ed_idx - self.idx)
            selected = take_spares(pool, owner, candidates, need)
            if selected:
                self.seed_list.extend(selected)
                self.ed_idx = len(self.seed_list)
                claimed = set(selected)
                candidates[:] = [i for i in candidates if i not in claimed]
        return get_seeds(self, max_count)

    module.SeedManager.init_eval = init
    module.SeedManager.get_seeds = get


def install() -> None:
    """Enable the scheduling hook independently of the optional sim optimizations."""
    sim_patches.register("layout_refill", _TARGET, _apply, _FINGERPRINTS)
    sim_patches.install(["layout_refill"])
