# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Optimizer-only FCL convex distance oracle; physical validation unchanged."""

import mujoco
import numpy as np
import fcl
import trimesh


class ConvexDistances:
    def __init__(self, model):
        self.model = model
        self.objects = {}
        self.positions = {}
        for g in range(model.ngeom):
            kind = model.geom_type[g]
            size = model.geom_size[g]
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mid = int(model.geom_dataid[g])
                va = int(model.mesh_vertadr[mid])
                vn = int(model.mesh_vertnum[mid])
                hull = trimesh.convex.convex_hull(np.asarray(model.mesh_vert[va : va + vn], dtype=float))
                faces = np.column_stack([np.full(len(hull.faces), 3), hull.faces]).ravel().astype(np.int32)
                shape = fcl.Convex(np.asarray(hull.vertices, dtype=np.float64), len(hull.faces), faces)
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                shape = fcl.Box(*map(float, 2 * size))
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                shape = fcl.Sphere(float(size[0]))
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                shape = fcl.Capsule(float(size[0]), float(size[1] * 2))
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                shape = fcl.Cylinder(float(size[0]), float(size[1] * 2))
            else:
                continue
            self.objects[g] = fcl.CollisionObject(shape)

    def query(self, data, a, b, maximum):
        if a not in self.objects or b not in self.objects:
            segment = np.zeros(6)
            gap = float(mujoco.mj_geomDistance(self.model, data, a, b, maximum, segment))
            return gap, segment[:3], segment[3:]
        for g in [a, b]:
            pose = np.r_[data.geom_xpos[g], data.geom_xmat[g]]
            if g not in self.positions or not np.array_equal(pose, self.positions[g]):
                self.objects[g].setTransform(fcl.Transform(data.geom_xmat[g].reshape(3, 3), data.geom_xpos[g]))
                self.positions[g] = pose.copy()
        result = fcl.DistanceResult()
        gap = float(
            fcl.distance(
                self.objects[a],
                self.objects[b],
                fcl.DistanceRequest(
                    enable_nearest_points=True, enable_signed_distance=True, gjk_solver_type=fcl.GJKSolverType.GST_INDEP
                ),
                result,
            )
        )
        if not np.isfinite(gap):
            raise ValueError("Nonfinite convex distance")
        p1, p2 = map(np.asarray, result.nearest_points)
        if gap < maximum and abs(gap) > 1e-8:
            mismatch = abs(np.linalg.norm(p2 - p1) - abs(gap))
            if mismatch > 5e-6:
                raise ValueError(("Convex witnesses disagree", gap, mismatch))
        return gap, p1, p2


_cache = {}


def geom_gap_gradient(model, data, geom1, geom2, vadr, max_distance):
    key = id(model)
    if key not in _cache:
        _cache[key] = ConvexDistances(model)
    gap, p1, p2 = _cache[key].query(data, int(geom1), int(geom2), max_distance)
    gradient = np.zeros(len(vadr))
    if gap >= max_distance or abs(gap) < 1e-9:
        return gap, gradient
    normal = (p2 - p1) / gap
    length = np.linalg.norm(normal)
    if length < 0.5:
        raise ValueError("Undefined convex distance gradient")
    normal /= length
    j1 = np.zeros((3, model.nv))
    j2 = np.zeros_like(j1)
    mujoco.mj_jac(model, data, j1, None, p1, int(model.geom_bodyid[geom1]))
    mujoco.mj_jac(model, data, j2, None, p2, int(model.geom_bodyid[geom2]))
    return gap, normal @ (j2 - j1)[:, vadr]
