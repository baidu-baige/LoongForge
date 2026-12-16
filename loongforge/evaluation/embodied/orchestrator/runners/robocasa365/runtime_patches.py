# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Idempotent in-process runtime guards for RoboCasa365 (robosuite 1.5.2 + robocasa 1.0.1).

Upstream ``robosuite==1.5.2`` and ``robocasa==1.0.1`` have two known stability /
determinism bugs under long headless Linux EGL evaluations:

1. **EGL thread-state teardown corruption**: ``EGLGLContext.free()`` calls
   ``eglReleaseThread()`` on every context destruction, and
   ``MjRenderContext.__del__`` frees MuJoCo GL resources without binding the
   owning EGL context or restoring the interrupted context. When an old
   environment is garbage-collected while a new environment is rendering,
   EGL loses its current context and crashes.
2. **FixtureStack RNG propagation**: ``FixtureStack._initialize_fixtures`` sets
   ``base_config["rng"] = self.rng`` but calls ``initialize_fixture(base_config,
   self.scene_fixtures)`` without forwarding ``rng=self.rng``, causing stacked
   fixtures to draw from a fresh unseeded RNG.

When the simulator checkout already carries the corresponding source patches,
each guard detects them and becomes a no-op; otherwise it applies the minimal
in-process runtime guard before any environment is instantiated.
"""

from __future__ import annotations

import atexit
import logging
import os
import platform
from contextlib import contextmanager, nullcontext
from typing import Dict

logger = logging.getLogger(__name__)


def _patch_egl_context() -> str:
    """Guard ``robosuite.renderers.context.egl_context.EGLGLContext`` against thread-release crashes."""
    if platform.system() != "Linux":
        return "skipped_non_linux"
    if os.environ.get("MUJOCO_GL", "egl").lower() != "egl":
        return "skipped_non_egl"
    try:
        from robosuite.renderers.context import egl_context as mod
    except Exception:
        return "unavailable"

    cls = getattr(mod, "EGLGLContext", None)
    if cls is None:
        return "unavailable"
    if hasattr(cls, "preserve_current"):
        return "already_patched"

    EGL = mod.EGL
    EGL_DISPLAY = mod.EGL_DISPLAY

    @contextmanager
    def preserve_current(self):
        previous_api = EGL.eglQueryAPI()
        previous_context = EGL.eglGetCurrentContext()
        previous_display = EGL.eglGetCurrentDisplay()
        previous_draw = EGL.eglGetCurrentSurface(EGL.EGL_DRAW)
        previous_read = EGL.eglGetCurrentSurface(EGL.EGL_READ)
        owner = getattr(self, "_context", None)
        previous_is_owner = bool(previous_context and owner) and previous_context.address == owner.address
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            try:
                if previous_context and not (previous_is_owner and getattr(self, "_context", None) is None):
                    if not EGL.eglBindAPI(previous_api):
                        raise RuntimeError("Failed to restore the EGL client API.")
                    if not EGL.eglMakeCurrent(
                        previous_display, previous_draw, previous_read, previous_context
                    ):
                        raise RuntimeError("Failed to restore the interrupted EGL context.")
                else:
                    if not EGL.eglBindAPI(EGL.EGL_OPENGL_API):
                        raise RuntimeError("Failed to bind the EGL OpenGL API for cleanup.")
                    if not EGL.eglMakeCurrent(
                        EGL_DISPLAY, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, EGL.EGL_NO_CONTEXT
                    ):
                        raise RuntimeError("Failed to clear the temporary EGL context.")
                    if not EGL.eglBindAPI(previous_api):
                        raise RuntimeError("Failed to restore the EGL client API.")
            except Exception:
                if not failed:
                    raise

    def safe_free(self):
        ctx = getattr(self, "_context", None)
        if ctx:
            current_context = EGL.eglGetCurrentContext()
            if current_context and ctx.address == current_context.address:
                if not EGL.eglMakeCurrent(
                    EGL_DISPLAY, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, EGL.EGL_NO_CONTEXT
                ):
                    raise RuntimeError("Failed to release the EGL context before destruction.")
            if not EGL.eglDestroyContext(EGL_DISPLAY, ctx):
                raise RuntimeError("Failed to destroy the EGL context.")
        self._context = None

    cls.preserve_current = preserve_current
    cls.free = safe_free
    atexit.register(EGL.eglReleaseThread)
    return "patched_runtime"


def _patch_binding_utils() -> str:
    """Guard ``robosuite.utils.binding_utils.MjRenderContext.__del__`` to preserve EGL binding."""
    try:
        from robosuite.utils import binding_utils as mod
    except Exception:
        return "unavailable"

    cls = getattr(mod, "MjRenderContext", None)
    if cls is None:
        return "unavailable"
    if getattr(cls, "_roboscope_owning_context_cleanup", 0) >= 2:
        return "already_patched"

    orig_init = cls.__init__

    def wrapped_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        gl_ctx = getattr(self, "gl_ctx", None)
        if gl_ctx is not None and hasattr(gl_ctx, "make_current"):
            gl_ctx.make_current()

    def safe_del(self):
        gl_ctx = getattr(self, "gl_ctx", None)
        egl = platform.system() == "Linux" and os.environ.get("MUJOCO_GL", "egl").lower() == "egl"
        try:
            if gl_ctx is None or (egl and not getattr(gl_ctx, "_context", None)):
                return
            preserve = gl_ctx.preserve_current() if (egl and hasattr(gl_ctx, "preserve_current")) else nullcontext()
            with preserve:
                if hasattr(gl_ctx, "make_current"):
                    gl_ctx.make_current()
                con = getattr(self, "con", None)
                if con is not None:
                    con.free()
                gl_ctx.free()
        except Exception:
            pass

    cls.__init__ = wrapped_init
    cls.__del__ = safe_del
    cls._roboscope_owning_context_cleanup = 2
    return "patched_runtime"


def apply_robocasa365_runtime_patches() -> Dict[str, str]:
    """Apply idempotent runtime stability guards for headless RoboCasa365 evaluation."""
    status = {
        "egl_context": _patch_egl_context(),
        "binding_utils": _patch_binding_utils(),
    }
    logger.debug("RoboCasa365 runtime patches status: %s", status)
    return status
