# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``usd_ui_listeners_off``: stop UI-only USD change listeners in the headless sim process.

RoboDojo runs physics on the CPU without Fabric, so every physics substep writes the rigid-body
poses back to USD, and every write is an ``Usd.Notice.ObjectsChanged`` delivered to each Python
listener on the stage. The Kit experience RoboDojo launches (``isaaclab.python.kit``) brings the
full editor UI even with ``--headless``, and two of its listeners walk every changed path of
every notice for caches nothing reads in an evaluation (py-spy, 11-23, share of ``take_action``):

- ``omni.usd`` ``PrimCaching._on_usd_changed`` (11.4%): per-prim-type caches behind editor
  widgets (viewport camera menu, material library, property panels).
- ``omni.kit.widget.stage`` ``StageModel._on_objects_changed`` (2.0%): the Stage window's tree.

Disabling the extensions instead is not possible: ``isaacsim.replicator.behavior`` (which
RoboDojo enables) depends on the stage window, and half the Isaac stack depends on the property
window. So this patch leaves the extensions loaded and only silences the two callbacks: the
class methods become no-ops (listeners registered later bind the no-op), and the listeners the
UI already registered are revoked. Nothing in physics, rendering or the episode loop reads these
caches; the loop checks that action trajectories stay identical to the unpatched run.

Applied when RoboDojo's ``env.environment.base_env`` is imported: by then Kit has started its
extensions (so the UI objects exist) and the simulation stage has not been populated yet.
"""

from __future__ import annotations

import gc
import sys
from typing import Any

from loongforge.embodied.eval.sim_patches import check_fingerprints, register

MODULE = "env.environment.base_env"
PRIM_CACHING_MODULE = "omni.usd._impl.utils"
STAGE_MODEL_MODULE = "omni.kit.widget.stage.stage_model"

PRIM_CACHING_FINGERPRINTS = {
    "PrimCaching._on_usd_changed": "159d6dcea82a9ab1",
    "PrimCaching._on_stage_opened": "6b9e2031c49f3b08",
}
STAGE_MODEL_FINGERPRINTS = {"StageModel._on_objects_changed": "d342bc2b0f8d3c19"}


def _revoke(cls: type, attr: str) -> int:
    """Revoke the ObjectsChanged listener ``attr`` held by every live instance of ``cls``."""
    count = 0
    for obj in gc.get_objects():
        # type(), not isinstance(): isinstance consults __class__, which some lazy objects
        # in a Kit process compute (and warn about) on access.
        if not issubclass(type(obj), cls):
            continue
        listener = getattr(obj, attr, None)
        if listener is not None:
            listener.Revoke()
            setattr(obj, attr, None)
            count += 1
    return count


def apply(module: Any) -> None:
    """Silence the two UI listeners; the target module is only the timing trigger."""
    del module
    utils = sys.modules.get(PRIM_CACHING_MODULE)
    if utils is None:
        raise RuntimeError(f"{PRIM_CACHING_MODULE} is not loaded; Kit did not start omni.usd as expected")
    check_fingerprints(utils, PRIM_CACHING_FINGERPRINTS)
    utils.PrimCaching._on_usd_changed = lambda self, notice, stage: None
    revoked = {"PrimCaching": _revoke(utils.PrimCaching, "_notice_listener")}

    stage_model = sys.modules.get(STAGE_MODEL_MODULE)
    if stage_model is not None:  # absent when the Stage window extension is not enabled
        check_fingerprints(stage_model, STAGE_MODEL_FINGERPRINTS)
        stage_model.StageModel._on_objects_changed = lambda self, notice, stage: None
        revoked["StageModel"] = _revoke(stage_model.StageModel, "_StageModel__stage_listener")
    print(f"[loongforge sim patch] usd_ui_listeners_off revoked {revoked}", file=sys.stderr, flush=True)


register("usd_ui_listeners_off", MODULE, apply, {})
