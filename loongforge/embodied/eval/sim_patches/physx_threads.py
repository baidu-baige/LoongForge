# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``physx_threads``: give PhysX more than one CPU worker thread in the sim process.

RoboDojo steps physics on the CPU (``env/environment/base_env.py``:
``DEFAULT_SIM_DEVICE = "cpu"``), and the environments of one Kit are independent physics
islands, so PhysX can step them in parallel. It does not: nothing in the RoboDojo or Isaac Lab
configuration sets the worker-thread count, so the carb default applies and a Kit's main
thread does the stepping. Measured on the FastWAM full sweep (``docs/bottleneck_and_plan.md``
§3.1): ``take_action`` is ~92% of a batch after the P0 switches, and py-spy attributes 59.6% of
it to the PhysX step itself; a node-wide 9.3 of 192 cores were in use.

Isaac Sim reads ``/persistent/physics/numThreads`` when the PhysX scene is created
(``isaacsim/core/api/physics_context/physics_context.py``: it sets that key from
``sim_params["worker_thread_count"]``). Isaac Lab's ``SimulationContext`` applies its carb
physics settings in ``_apply_physics_settings()`` -- before the scene exists -- so appending
the key there lands in time without touching the checkout or the command line. The value comes
from ``LOONGFORGE_ROBODOJO_PHYSX_THREADS`` (runner: ``benchmark.physx_threads``); the patch
reads the setting back and prints it on stderr next to the value it replaced, so a round's log
shows both the carb default and what PhysX actually got.

Threading can change the order floating-point contributions are summed, so trajectories may
differ from the single-threaded ones. That is why this patch is its own switch: the loop
compares an arm with it against an arm without it, and the success rate has to stay inside the
confidence interval against the official full run.
"""

from __future__ import annotations

import os
import sys
from typing import Any

from loongforge.embodied.eval.sim_patches import register

MODULE = "isaaclab.sim.simulation_context"
SETTING = "/persistent/physics/numThreads"
ENV_VAR = "LOONGFORGE_ROBODOJO_PHYSX_THREADS"

FINGERPRINTS = {"SimulationContext._apply_physics_settings": "37e61ce9366c4df0"}


def apply(module: Any) -> None:
    """Set the PhysX worker-thread count while Isaac Lab applies its carb physics settings."""
    threads = int(os.environ.get(ENV_VAR, "0") or 0)
    if threads <= 0:
        raise RuntimeError(
            f"{ENV_VAR} must be a positive thread count when the physx_threads patch is on; "
            "the runner sets it from benchmark.physx_threads"
        )
    original = module.SimulationContext._apply_physics_settings

    def _apply_physics_settings(self):
        original(self)
        before = self.carb_settings.get(SETTING)
        self.carb_settings.set_int(SETTING, threads)
        got = self.carb_settings.get(SETTING)
        print(
            f"[loongforge sim patch] {SETTING}={got} (asked for {threads}, was {before})",
            file=sys.stderr,
            flush=True,
        )
        if int(got) != threads:
            raise RuntimeError(f"{SETTING} stayed at {got}; PhysX would keep its default thread count")

    module.SimulationContext._apply_physics_settings = _apply_physics_settings


register("physx_threads", MODULE, apply, FINGERPRINTS)
