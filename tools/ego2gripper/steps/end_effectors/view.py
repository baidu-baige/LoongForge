# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Search clearances to the actual long jaw housing, in the source camera.

The source-human work ROI alone does not cover a Panda gripper's housing.
These are soft search residuals; the frozen all-frame raster gates decide.
"""

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from .view_base import MorphologyView as Parent


class ViewConstraints(Parent):
    def tool_vertices(self, m):
        if hasattr(self, "_tool_cache") and self._tool_cache[0] is m:
            return self._tool_cache[1]
        tools = self.backend.tool_body_names(m)
        rows = []
        for g in range(m.ngeom):
            bid = int(m.geom_bodyid[g])
            name = m.body(bid).name or ""
            if name not in tools or m.geom_group[g] == 3 or m.geom_rgba[g, 3] <= 0:
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = int(m.geom_dataid[g])
                a = int(m.mesh_vertadr[mesh])
                n = int(m.mesh_vertnum[mesh])
                v = m.mesh_vert[a : a + n]
                vertices = v[ConvexHull(v).vertices]
            else:
                import itertools

                radius = float(m.geom_rbound[g])
                vertices = np.array(list(itertools.product([-radius, radius], repeat=3)))
            rows.append((g, bid, name.split("_")[0], vertices.copy()))
        self._tool_cache = m, rows
        return rows

    def terms(self, m, d, t, va, jacobians=True):
        projected = tuple(self._projected_meshes(m, d, t))
        rows = self._base_terms(m, d, t, va, jacobians, projected)
        R, cam = self.R[t], self.head[t, :3]
        L, Right, U, Down = self._bounds
        samples = []
        for g, bid, side, vertices in self.tool_vertices(m):
            world = vertices @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            pc = (world - cam) @ R
            valid = pc[:, 2] > 0.03
            if not valid.any():
                continue
            world, pc = world[valid], pc[valid]
            xy = pc[:, :2] / pc[:, 2:]
            visible = (
                (xy[:, 0] >= L - 0.1) & (xy[:, 0] <= Right + 0.1) & (xy[:, 1] >= U - 0.1) & (xy[:, 1] <= Down + 0.1)
            )
            world, pc, xy = world[visible], pc[visible], xy[visible]
            if not len(xy):
                continue
            ids = set(int(i) for dim in range(2) for i in [np.argmin(xy[:, dim]), np.argmax(xy[:, dim])])
            for i in sorted(ids):
                samples.append((world[i], pc[i], xy[i], bid, side))
        if not samples:
            return rows
        coords = np.asarray([x[2] for x in samples])
        low = np.min(coords, axis=0) - 0.012
        high = np.max(coords, axis=0) + 0.012
        # Four separating half-planes provide an escape above/left/right/below
        # the real tool region. Differentiate the selected tool extremum too.
        axes = [
            np.array([1.0, 0.0, -low[0]]),
            np.array([-1.0, 0.0, high[0]]),
            np.array([0.0, 1.0, -low[1]]),
            np.array([0.0, -1.0, high[1]]),
        ]
        extreme = [
            int(np.argmin(coords[:, 0])),
            int(np.argmax(coords[:, 0])),
            int(np.argmin(coords[:, 1])),
            int(np.argmax(coords[:, 1])),
        ]
        for _, bid, k, world, pc in projected:
            if np.max(pc[:, 2]) <= 0.01:
                continue
            if any(np.max(pc @ axis) < 0 for axis in self._frustum):
                continue
            scores = np.asarray([np.max(pc @ axis) for axis in axes])
            which = int(np.argmin(scores))
            value = float(scores[which] + 0.001)
            if value <= 0:
                continue
            if not jacobians:
                rows.append((value, None, k, "view"))
                continue
            vertex = int(np.argmax(pc @ axes[which]))
            jp = np.zeros((3, m.nv))
            jt = np.zeros_like(jp)
            mujoco.mj_jac(m, d, jp, None, world[vertex], bid)
            tool_world, tool_camera, _, tool_bid, _ = samples[extreme[which]]
            mujoco.mj_jac(m, d, jt, None, tool_world, tool_bid)
            axis = axes[which]
            J = axis @ R.T @ jp[:, va]
            dim = 0 if which < 2 else 1
            denom = tool_camera[2]
            grad = np.zeros(3)
            grad[dim] = 1.0 / denom
            grad[2] = -tool_camera[dim] / denom**2
            sign = -1.0 if which in [0, 2] else 1.0
            J += pc[vertex, 2] * sign * grad @ R.T @ jt[:, va]
            rows.append((value, J, k, "view"))
        return rows
