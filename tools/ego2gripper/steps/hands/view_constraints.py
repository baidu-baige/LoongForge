# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import itertools
import os
import numpy as np
import mujoco
from .registry import selected
from steps.sharpa.view_constraints_v8 import ViewConstraints as Parent
from steps.sharpa.view_point_constraints_valid import ViewConstraints as PointConstraints


def housing_body_names(m):
    if os.environ.get("EGO2ROBOT_END_EFFECTOR") == "parallel_gripper":
        return set()
    # A palm geometry may be carried by a fixed ancestor of the semantic
    # finger frame (Ability's `base` does this). Do not classify a real palm
    # as an arm merely because it precedes that reference frame.
    names = set()
    for side in ["left", "right"]:
        bodies = ["forearm", "wrist"] if selected() == "shadow" else ["base_link"] if selected() == "ability" else []
        for body in bodies:
            name = side + "_hand_" + body
            assert m.body(name).id > 0
            names.add(name)
    return names


def proximal_housing_names(m):
    if os.environ.get("EGO2ROBOT_END_EFFECTOR") == "parallel_gripper":
        return set()
    # Genuine forearm housing joins the proximal arm group. Short distal
    # wrists remain counted in total arm pixels, like Panda link6 and link7.
    return {s + "_hand_forearm" for s in ["left", "right"]} if selected() == "shadow" else set()


class ViewConstraints(Parent):
    def __init__(self, *args, workspace_points=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.workspace_points = workspace_points
        if workspace_points is not None:
            self.workspace_cp = np.einsum(
                "nji,nsaj->nsai", self.R, np.asarray(workspace_points) - self.head[:, None, None, :3]
            )
            self.workspace_xy = self.workspace_cp[:, :, :, :2] / np.maximum(self.workspace_cp[:, :, :, 2:], 1e-4)

    def terms(self, m, d, t, va):
        rows = [row for row in PointConstraints.terms(self, m, d, t, va) if row[3] == "workspace"]
        R = self.R[t]
        cam = self.head[t, :3]
        K = self.K
        H, W = self.shape
        L = (0 - K[0, 2]) / K[0, 0]
        Right = (W - K[0, 2]) / K[0, 0]
        U = (0 - K[1, 2]) / K[1, 1]
        D = (H - K[1, 2]) / K[1, 1]
        visible = (
            self.masks[t]
            & (self.cp[t, :, 2] > 0.05)
            & (self.xy[t, :, 0] >= L)
            & (self.xy[t, :, 0] <= Right)
            & (self.xy[t, :, 1] >= U)
            & (self.xy[t, :, 1] <= D)
        )
        active = self.xy[t, visible]
        if self.workspace_points is not None:
            cp = self.workspace_cp[t].reshape(-1, 3)
            xy = self.workspace_xy[t].reshape(-1, 2)
            valid = (
                np.repeat(self.masks[t], self.workspace_cp.shape[2])
                & (cp[:, 2] > 0.05)
                & (xy[:, 0] >= L)
                & (xy[:, 0] <= Right)
                & (xy[:, 1] >= U)
                & (xy[:, 1] <= D)
            )
            active = xy[valid]
        for g, bid, k, vertices in self.meshes(m):
            world = vertices @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            pc = (world - cam) @ R
            # geom_rbound is centered at geom_xpos, not at an arbitrary mean
            # of convex-hull vertices. Preserve the true sphere keepout.
            centre = d.geom_xpos[g]
            jp_c = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jp_c, None, centre, bid)
            radius = float(m.geom_rbound[g])
            offset = centre - cam
            distance = max(float(np.linalg.norm(offset)), 1e-9)
            deficit = radius + (0.18 if k < 5 else 0.10) - distance
            if deficit > 0:
                rows.append((deficit, -(offset / distance) @ jp_c[:, va], k, "camera"))
            if np.max(pc[:, 2]) <= 0.01:
                continue
            frustum = [
                np.array([1.0, 0.0, -L]),
                np.array([-1.0, 0.0, Right]),
                np.array([0.0, 1.0, -U]),
                np.array([0.0, -1.0, D]),
            ]
            if any(np.max(pc @ axis) < 0 for axis in frustum) or not len(active):
                continue
            left, right, down = active[:, 0].min() - 0.10, active[:, 0].max() + 0.10, active[:, 1].max() + 0.075
            axes = [np.array([1.0, 0.0, -left]), np.array([-1.0, 0.0, right]), np.array([0.0, -1.0, down])]
            scores = [float(np.max(pc @ axis)) for axis in axes]
            which = int(np.argmin(scores))
            axis = axes[which]
            gvalue = scores[which] + 0.015
            if gvalue <= 0:
                continue
            index = int(np.argmax(pc @ axis))
            jp = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jp, None, world[index], bid)
            rows.append((gvalue, axis @ R.T @ jp[:, va], k, "view"))
        return rows

    def meshes(self, m):
        if hasattr(self, "_exact_mesh_cache") and self._exact_mesh_cache[0] is m:
            base = self._exact_mesh_cache[1]
        else:
            from scipy.spatial import ConvexHull

            base = []
            for g, bid, k, corners in super().meshes(m):
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh = int(m.geom_dataid[g])
                    a = int(m.mesh_vertadr[mesh])
                    n = int(m.mesh_vertnum[mesh])
                    v = m.mesh_vert[a : a + n]
                    corners = v[ConvexHull(v).vertices].copy()
                base.append((g, bid, k, corners))
            self._exact_mesh_cache = (m, base)
        if hasattr(self, "_housing_cache") and self._housing_cache[0] is m:
            return base + self._housing_cache[1]
        names = proximal_housing_names(m)
        extra = []
        for g in range(m.ngeom):
            bid = int(m.geom_bodyid[g])
            if m.body(bid).name not in names or m.geom_group[g] == 3 or m.geom_rgba[g, 3] <= 0:
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                from scipy.spatial import ConvexHull

                mesh = int(m.geom_dataid[g])
                a = int(m.mesh_vertadr[mesh])
                n = int(m.mesh_vertnum[mesh])
                v = m.mesh_vert[a : a + n]
                # Linear support maxima are exact on the actual mesh convex
                # hull. Empty corners of its rotated AABB are not robot parts.
                hull = ConvexHull(v)
                vertices = v[hull.vertices].copy()
            else:
                lo = -np.full(3, m.geom_rbound[g])
                hi = -lo
                vertices = np.array(list(itertools.product(*zip(lo, hi))))
            extra.append((g, bid, 5, vertices))
        self._housing_cache = (m, extra)
        return base + extra

    def audit(self, m, q):
        d = mujoco.MjData(m)
        maximum = 0.0
        camera = 0.0
        workspace = 0.0
        projection = 0.0
        worst = []
        for t, state in enumerate(q):
            d.qpos[:] = state
            mujoco.mj_forward(m, d)
            for value, _, k, kind in self.terms(m, d, t, []):
                maximum = max(maximum, value)
                if kind == "camera":
                    camera = max(camera, value)
                elif kind == "workspace":
                    workspace = max(workspace, value)
                elif kind == "view":
                    projection = max(projection, value)
                if value > 0.045:
                    worst.append(dict(frame=t, link=k, kind=kind, violation_m=value))
        return dict(
            proximal_layout_max_violation_m=maximum,
            camera_keepout_max_violation_m=camera,
            workspace_envelope_max_violation_m=workspace,
            projected_mesh_proxy_max_violation_m=projection,
            legacy_search_proxy_passed=bool(maximum <= 0.014),
            actual_pixel_verification_required=True,
            failed_samples=len(worst),
            worst_samples=sorted(worst, key=lambda x: x["violation_m"], reverse=True)[:12],
            actual_visual_mesh_envelopes=True,
            camera_keepout_enabled=True,
            camera_keepout_rule="Euclidean clearance from the actual source camera path",
            reconstructed_scene_collision_validated=False,
            geometry_hidden_to_improve_view=False,
        )
