# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Signed closest-surface distance and joint derivative for MuJoCo geoms."""

import mujoco
import numpy as np


def geom_gap_gradient(model, data, geom1, geom2, vadr, max_distance):
    segment = np.zeros(6)
    gap = float(mujoco.mj_geomDistance(model, data, int(geom1), int(geom2), float(max_distance), segment))
    gradient = np.zeros(len(vadr))
    if gap >= max_distance:
        return gap, gradient
    # MuJoCo's surface segment is signed: the endpoints reverse under overlap.
    if abs(gap) < 1e-10:
        return gap, gradient
    normal = (segment[3:] - segment[:3]) / gap
    if not np.isfinite(normal).all() or np.linalg.norm(normal) < 0.5:
        raise ValueError("Invalid closest-surface segment")
    normal /= np.linalg.norm(normal)
    jac1 = np.zeros((3, model.nv))
    jac2 = np.zeros_like(jac1)
    mujoco.mj_jac(model, data, jac1, None, segment[:3], int(model.geom_bodyid[geom1]))
    mujoco.mj_jac(model, data, jac2, None, segment[3:], int(model.geom_bodyid[geom2]))
    gradient[:] = normal @ (jac2 - jac1)[:, vadr]
    return gap, gradient
