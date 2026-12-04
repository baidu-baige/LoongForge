# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``usd_extra_listeners_off``: silence remaining UI/scripting USD notice listeners in headless eval.

Extends ``usd_ui_listeners_off`` (which silences ``PrimCaching`` and ``StageModel``) by removing
the remaining editor UI / unused scripting ``Usd.Notice.ObjectsChanged`` Python callbacks that wake
up on every CPU PhysX substep when Fabric is disabled:

- ``omni.kit.scripting.scripts.script_manager.ScriptManager._on_usd_objects_changed``
  (RoboDojo only imports ``create_mdl_material`` from ``isaacsim.replicator.behavior`` and attaches
  no ``omni:scripting:scripts`` prims).
- ``omni.kit.viewport_widgets_manager.manager.ViewportWidgetsManager._on_objects_changed``
- ``omni.kit.viewport.menubar.camera.camera_menu_container._CameraList.__on_usd_changed``
- ``omni.kit.viewport.menubar.core.utils.usd_watch._USDWatch._on_usd_changed``
- ``omni.usd._impl.watcher.UsdWatcher._on_prim_change``: semantically lossless fast-path that
  checks ``_path_to_callbacks`` before calling ``notice.GetResyncedPaths()`` /
  ``notice.GetChangedInfoOnlyPaths()`` (avoiding C++->Python SdfPath list copies when no
  subscribers are registered, while still dispatching faithfully if any subscriber exists).
"""

from __future__ import annotations

import gc
import sys
from typing import Any, Dict

from loongforge.embodied.eval.sim_patches import check_fingerprints, register

MODULE = "env.environment.base_env"

SCRIPT_MANAGER_MODULE = "omni.kit.scripting.scripts.script_manager"
VIEWPORT_WIDGETS_MODULE = "omni.kit.viewport_widgets_manager.manager"
CAMERA_MENU_MODULE = "omni.kit.viewport.menubar.camera.camera_menu_container"
MENUBAR_WATCH_MODULE = "omni.kit.viewport.menubar.core.utils.usd_watch"
USD_WATCHER_MODULE = "omni.usd._impl.watcher"

SCRIPT_MANAGER_FINGERPRINTS = {
    "ScriptManager._on_usd_objects_changed": "f75e2dcfd680ca74",
}
VIEWPORT_WIDGETS_FINGERPRINTS = {
    "ViewportWidgetsManager._on_objects_changed": "f228c3f6d679461b",
}
CAMERA_MENU_FINGERPRINTS = {
    "_CameraList._CameraList__on_usd_changed": "2e095df26098f102",
}
MENUBAR_WATCH_FINGERPRINTS = {
    "_USDWatch._on_usd_changed": "7c536b0a4690a57d",
}
USD_WATCHER_FINGERPRINTS = {
    "UsdWatcher._on_prim_change": "a4d4dd80a6f9c3d8",
}


def _revoke(cls: type, attr: str) -> int:
    """Revoke the ObjectsChanged listener ``attr`` held by every live instance of ``cls``."""
    count = 0
    for obj in gc.get_objects():
        if not issubclass(type(obj), cls):
            continue
        listener = getattr(obj, attr, None)
        if listener is not None:
            listener.Revoke()
            setattr(obj, attr, None)
            count += 1
    return count


def _fast_on_prim_change(self: Any, notice: Any, stage: Any) -> None:
    """Skip C++->Python SdfPath list conversion when a dispatcher has no subscribers."""
    del stage
    resync = getattr(self, "_resync_dispatcher", None)
    if resync is not None and getattr(resync, "_path_to_callbacks", None):
        resync.on_changes(notice.GetResyncedPaths())
    info = getattr(self, "_change_info_only_dispatcher", None)
    if info is not None and getattr(info, "_path_to_callbacks", None):
        info.on_changes(notice.GetChangedInfoOnlyPaths())


def _rebind_usd_watcher(watcher_mod: Any) -> int:
    """Re-register live ``UsdWatcher`` stage listeners so they invoke ``_fast_on_prim_change``."""
    cls = watcher_mod.UsdWatcher
    tf_mod = getattr(watcher_mod, "Tf", None)
    usd_mod = getattr(watcher_mod, "Usd", None)
    count = 0
    for obj in gc.get_objects():
        if not issubclass(type(obj), cls):
            continue
        old = getattr(obj, "_objects_changed", None)
        if old is not None:
            old.Revoke()
            stage = getattr(obj, "_stage", None)
            if stage is not None and tf_mod is not None and usd_mod is not None:
                obj._objects_changed = tf_mod.Notice.Register(
                    usd_mod.Notice.ObjectsChanged, obj._on_prim_change, stage
                )
            else:
                obj._objects_changed = None
            count += 1
    return count


def apply(module: Any) -> None:
    """Silence optional UI/scripting listeners and fast-guard UsdWatcher."""
    del module
    stats: Dict[str, int] = {}

    script_mod = sys.modules.get(SCRIPT_MANAGER_MODULE)
    if script_mod is not None:
        check_fingerprints(script_mod, SCRIPT_MANAGER_FINGERPRINTS)
        script_mod.ScriptManager._on_usd_objects_changed = lambda self, objects_changed, stage: None
        stats["ScriptManager"] = _revoke(script_mod.ScriptManager, "_usd_listener")

    widgets_mod = sys.modules.get(VIEWPORT_WIDGETS_MODULE)
    if widgets_mod is not None:
        check_fingerprints(widgets_mod, VIEWPORT_WIDGETS_FINGERPRINTS)
        widgets_mod.ViewportWidgetsManager._on_objects_changed = lambda self, notice, stage: None
        stats["ViewportWidgetsManager"] = _revoke(
            widgets_mod.ViewportWidgetsManager, "_stage_changed_subscription"
        )

    cam_mod = sys.modules.get(CAMERA_MENU_MODULE)
    if cam_mod is not None:
        check_fingerprints(cam_mod, CAMERA_MENU_FINGERPRINTS)
        cam_mod._CameraList._CameraList__on_usd_changed = lambda self, notice, stage: None
        stats["CameraList"] = _revoke(cam_mod._CameraList, "_CameraList__listener")

    watch_mod = sys.modules.get(MENUBAR_WATCH_MODULE)
    if watch_mod is not None:
        check_fingerprints(watch_mod, MENUBAR_WATCH_FINGERPRINTS)
        watch_mod._USDWatch._on_usd_changed = lambda self, notice, stage: None
        stats["MenubarUSDWatch"] = _revoke(watch_mod._USDWatch, "_USDWatch__listener")

    watcher_mod = sys.modules.get(USD_WATCHER_MODULE)
    if watcher_mod is not None:
        check_fingerprints(watcher_mod, USD_WATCHER_FINGERPRINTS)
        watcher_mod.UsdWatcher._on_prim_change = _fast_on_prim_change
        stats["UsdWatcherRebound"] = _rebind_usd_watcher(watcher_mod)

    if not stats:
        raise RuntimeError(
            "usd_extra_listeners_off found none of the expected Kit listener modules in sys.modules"
        )
    print(f"[loongforge sim patch] usd_extra_listeners_off {stats}", file=sys.stderr, flush=True)


register("usd_extra_listeners_off", MODULE, apply, {})
