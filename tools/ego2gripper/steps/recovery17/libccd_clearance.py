# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Optimization-only alternativeMuJoCoGJKdistance; nativevalidatorunchanged."""

import mujoco
import numpy as np


def geom_gap_gradient(model, data, g1, g2, vadr, max_distance):
    original = int(model.opt.disableflags)
    try:
        model.opt.disableflags = original | int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        line = np.zeros(6)
        gap = float(mujoco.mj_geomDistance(model, data, int(g1), int(g2), float(max_distance), line))
    finally:
        model.opt.disableflags = original
    gradient = np.zeros(len(vadr))
    if gap >= max_distance or abs(gap) < 1e-10:
        return gap, gradient
    normal = (line[3:] - line[:3]) / gap
    length = np.linalg.norm(normal)
    if not np.isfinite(length) or length < 0.5:
        raise ValueError("InvalidLIBCCDdistancewitness")
    normal /= length
    j1 = np.zeros((3, model.nv))
    j2 = np.zeros_like(j1)
    mujoco.mj_jac(model, data, j1, None, line[:3], int(model.geom_bodyid[g1]))
    mujoco.mj_jac(model, data, j2, None, line[3:], int(model.geom_bodyid[g2]))
    return gap, normal @ (j2 - j1)[:, vadr]
