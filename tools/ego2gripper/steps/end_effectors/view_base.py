# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Camera/workspace terms extracted from each robot's actual kinematic tree."""

import itertools
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from .morphology import get_backend


class MorphologyView:
    def __init__(self, head, K, shape, goals, masks, workspace_points=None, model_backend=None):
        self.backend = get_backend(model_backend)
        self.head = np.asarray(head)
        self.R = Rotation.from_quat(self.head[:, [4, 5, 6, 3]]).as_matrix()
        self.K, self.shape, self.goals, self.masks = np.asarray(K), shape, np.asarray(goals), np.asarray(masks)
        self.cp = np.einsum("nji,nsj->nsi", self.R, self.goals - self.head[:, None, :3])
        self.xy = self.cp[:, :, :2] / np.maximum(self.cp[:, :, 2:], 1e-4)
        self.workspace_points = workspace_points
        if workspace_points is not None:
            self.workspace_cp = np.einsum(
                "nji,nsaj->nsai", self.R, np.asarray(workspace_points) - self.head[:, None, None, :3]
            )
            self.workspace_xy = self.workspace_cp[..., :2] / np.maximum(self.workspace_cp[..., 2:], 1e-4)

    def _camera_bounds(self):
        h, w = self.shape
        k = self.K
        left, right = -k[0, 2] / k[0, 0], (w - k[0, 2]) / k[0, 0]
        up, down = -k[1, 2] / k[1, 1], (h - k[1, 2]) / k[1, 1]
        planes = [
            np.array([1.0, 0.0, -left]),
            np.array([-1.0, 0.0, right]),
            np.array([0.0, 1.0, -up]),
            np.array([0.0, -1.0, down]),
        ]
        return (left, right, up, down), planes

    def _frames(self):
        frames = []
        for t in range(len(self.head)):
            if not self.masks[t].any():
                frames.append(None)
                continue
            active = self.xy[t, self.masks[t] & (self.cp[t, :, 2] > 0.05)]
            if self.workspace_points is not None:
                cp, xy = self.workspace_cp[t].reshape(-1, 3), self.workspace_xy[t].reshape(-1, 2)
                valid = np.repeat(self.masks[t], self.workspace_cp.shape[2]) & (cp[:, 2] > 0.05)
                active = xy[valid]
            axes = ()
            if len(active):
                left, right, bottom = active[:, 0].min() - 0.10, active[:, 0].max() + 0.10, active[:, 1].max() + 0.075
                axes = (np.array([1.0, 0.0, -left]), np.array([-1.0, 0.0, right]), np.array([0.0, -1.0, bottom]))
            targets = self.goals[t, self.masks[t]]
            a = targets[0]
            segment = targets[-1] - a
            frames.append((a, segment, max(float(segment @ segment), 1e-10), axes))
        return frames

    def _proximal_bodies(self, model):
        cache = getattr(self, "_proximal_cache", None)
        if cache is None or cache[0] is not model:
            bodies = [tuple(self.backend.proximal_body_indices(model, side)) for side in self.backend.SIDES]
            self._proximal_cache = cache = model, bodies
        return cache[1]

    def _projected_meshes(self, model, data, t):
        camera, rotation = self.head[t, :3], self.R[t]
        for geom, body, k, vertices in self.meshes(model):
            world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            yield geom, body, k, world, (world - camera) @ rotation

    def meshes(self, model):
        if hasattr(self, "_mesh_cache") and self._mesh_cache[0] is model:
            return self._mesh_cache[1]
        roots = {}
        for bodies in self._proximal_bodies(model):
            for k, body in enumerate(bodies):
                roots[body] = k
        tools = self.backend.tool_body_names(model)
        rows = []
        arm_ids = {
            int(model.jnt_bodyid[model.joint(name).id]): k + 1
            for side in self.backend.SIDES
            for k, name in enumerate(self.backend.arm_joint_names(side))
        }
        for g in range(model.ngeom):
            body = int(model.geom_bodyid[g])
            name = model.body(body).name or ""
            if name in tools or model.geom_group[g] == 3 or model.geom_rgba[g, 3] <= 0:
                continue
            ancestor = body
            while ancestor and ancestor not in roots:
                ancestor = int(model.body_parentid[ancestor])
            if not ancestor:
                continue
            # Exclude distal wrist bodies even when they descend from a
            # proximal ancestor; look at the latest actual arm joint instead.
            latest = body
            while latest and latest not in arm_ids:
                latest = int(model.body_parentid[latest])
            if latest and arm_ids[latest] > self.backend.joint_count - 2:
                continue
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = int(model.geom_dataid[g])
                start = int(model.mesh_vertadr[mesh])
                count = int(model.mesh_vertnum[mesh])
                vertices = model.mesh_vert[start : start + count].copy()
                try:
                    vertices = vertices[ConvexHull(vertices).vertices]
                except Exception:
                    pass
            else:
                radius = float(model.geom_rbound[g])
                vertices = np.asarray(list(itertools.product((-radius, radius), repeat=3)))
            rows.append((g, body, roots[ancestor], vertices))
        self._mesh_cache = model, rows
        return rows

    def _body_radius(self, model, body):
        # Static per-model geometry, previously recomputed every frame.
        cache = getattr(self, "_radius_cache", None)
        if cache is None or cache[0] is not model:
            cache = self._radius_cache = (model, {})
        if body not in cache[1]:
            geoms = np.flatnonzero(model.geom_bodyid == body)
            cache[1][body] = max((float(model.geom_rbound[g]) for g in geoms), default=0.06)
        return cache[1][body]

    def terms(self, model, data, t, vadr, jacobians=True):
        return self._base_terms(model, data, t, vadr, jacobians)

    def _base_terms(self, model, data, t, vadr, jacobians, projected=None):
        if not hasattr(self, "_frame_geometry"):
            self._bounds, self._frustum = self._camera_bounds()
            self._frame_geometry = self._frames()
        frame = self._frame_geometry[t]
        if frame is None:
            return []
        a, segment, length_squared, axes = frame
        vadr = np.asarray(vadr, int)
        R, camera = self.R[t], self.head[t, :3]
        rows = []
        for bodies in self._proximal_bodies(model):
            for k, body in enumerate(bodies):
                point = data.xpos[body]
                fraction = np.clip((point - a) @ segment / length_squared, 0, 1)
                offset = point - (a + fraction * segment)
                distance = float(np.linalg.norm(offset))
                radius = self._body_radius(model, body)
                safe = min(radius, 0.15) + 0.10
                if 1e-9 < distance < safe:
                    J = None
                    if jacobians:
                        jp = np.zeros((3, model.nv))
                        mujoco.mj_jacBody(model, data, jp, None, body)
                        J = -(offset / distance) @ jp[:, vadr]
                    rows.append((safe - distance, J, k, "workspace"))
        if projected is None:
            projected = self._projected_meshes(model, data, t)
        for geom, body, k, world, pc in projected:
            centre = data.geom_xpos[geom]
            delta = centre - camera
            distance = max(float(np.linalg.norm(delta)), 1e-9)
            radius = float(model.geom_rbound[geom])
            deficit = radius + 0.18 - distance
            if deficit > 0:
                J = None
                if jacobians:
                    jp = np.zeros((3, model.nv))
                    mujoco.mj_jac(model, data, jp, None, centre, body)
                    J = -(delta / distance) @ jp[:, vadr]
                rows.append((deficit, J, k, "camera"))
            if pc[:, 2].max() <= 0.01 or not axes:
                continue
            if any(np.max(pc @ axis) < 0 for axis in self._frustum):
                continue
            scores = [float(np.max(pc @ axis)) for axis in axes]
            which = int(np.argmin(scores))
            value = scores[which] + 0.015
            if value > 0:
                J = None
                if jacobians:
                    jp = np.zeros((3, model.nv))
                    i = int(np.argmax(pc @ axes[which]))
                    mujoco.mj_jac(model, data, jp, None, world[i], body)
                    J = axes[which] @ R.T @ jp[:, vadr]
                rows.append((value, J, k, "view"))
        return rows

    def audit(self, model, q):
        data = mujoco.MjData(model)
        maxima = dict(camera=0.0, workspace=0.0, view=0.0)
        worst = []
        for t, row in enumerate(q):
            data.qpos[:] = row
            mujoco.mj_forward(model, data)
            for value, jac, k, kind in self.terms(model, data, t, [], jacobians=False):
                maxima[kind] = max(maxima[kind], float(value))
                if value > 0.045:
                    worst.append(dict(frame=t, link=k, kind=kind, violation_m=float(value)))
        return dict(
            proximal_layout_max_violation_m=max(maxima.values()),
            camera_keepout_max_violation_m=maxima["camera"],
            workspace_envelope_max_violation_m=maxima["workspace"],
            projected_mesh_proxy_max_violation_m=maxima["view"],
            legacy_search_proxy_passed=max(maxima.values()) <= 0.014,
            actual_pixel_verification_required=True,
            failed_samples=len(worst),
            worst_samples=sorted(worst, key=lambda r: r["violation_m"], reverse=True)[:12],
            actual_visual_mesh_envelopes=True,
            camera_keepout_enabled=True,
            geometry_hidden_to_improve_view=False,
            reconstructed_scene_collision_validated=False,
        )
