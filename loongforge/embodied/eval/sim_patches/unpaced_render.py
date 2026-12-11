# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``unpaced_render``: remove Kit wall-clock rate limiting during manually stepped renders.

RoboDojo steps Isaac Sim manually with ``manual_step_size == sim.get_rendering_dt()``, yet Kit
keeps ``/app/runLoops/main/rateLimitEnabled`` active (defaulting to wall-clock FPS pacing). When
a render finishes faster than the configured frequency limit, ``sim.render()`` sleeps out the
remainder of the wall-clock frame. Temporarily disabling ``rateLimitEnabled`` strictly across
``BaseEnv.render()`` removes that wall-clock sleep while asserting that manual step mode,
rendering dt, and physics step index remain identical.

This module is imported inside RoboDojo's Isaac Sim process, so it uses only the stdlib and the
patch registry next to it -- nothing that pulls in torch, Megatron or any training dependency.
"""

from __future__ import annotations

import math
import sys
from typing import Any

from loongforge.embodied.eval.sim_patches import register

MODULE = "env.environment.base_env"
_RATE_LIMIT_KEY = "/app/runLoops/main/rateLimitEnabled"
FINGERPRINTS = {
    "BaseEnv.render": "92ff088a29cf5110",
}

_REPORTED = False


def _render_unpaced(sim: Any) -> None:
    """Invoke ``sim.render()`` with wall-clock rate limiting disabled, preserving step invariants."""
    global _REPORTED
    import carb.settings
    import omni.kit.loop._loop as omni_loop

    loop = omni_loop.acquire_loop_interface()
    rendering_dt = sim.get_rendering_dt()
    if not loop.get_manual_mode() or not math.isclose(
        loop.get_manual_step_size(), rendering_dt, rel_tol=1e-9, abs_tol=1e-12
    ):
        raise RuntimeError(
            "unpaced_render requires manual loop mode with step size equal to rendering_dt"
        )
    settings = carb.settings.get_settings()
    previous = settings.get(_RATE_LIMIT_KEY)
    if not isinstance(previous, bool):
        raise RuntimeError(
            f"unpaced_render expected bool for {_RATE_LIMIT_KEY}, got {previous!r}"
        )
    physics_step = sim.current_time_step_index
    try:
        settings.set_bool(_RATE_LIMIT_KEY, False)
        sim.render()
    finally:
        settings.set_bool(_RATE_LIMIT_KEY, previous)
    if sim.current_time_step_index != physics_step or not math.isclose(
        sim.get_rendering_dt(), rendering_dt, rel_tol=1e-9, abs_tol=1e-12
    ):
        raise RuntimeError(
            "unpaced_render detected unexpected physics step or rendering_dt drift across render()"
        )
    if not _REPORTED:
        print(
            f"[loongforge sim patch] unpaced_render active "
            f"(rateLimitEnabled was {previous}, manual_step_size={rendering_dt})",
            file=sys.stderr,
            flush=True,
        )
        _REPORTED = True


def apply(module: Any) -> None:
    """Replace ``BaseEnv.render`` with an unpaced equivalent."""

    def _patched_render(self: Any) -> None:
        if self.sim is not None:
            _render_unpaced(self.sim.sim)

    module.BaseEnv.render = _patched_render


register("unpaced_render", MODULE, apply, FINGERPRINTS)
