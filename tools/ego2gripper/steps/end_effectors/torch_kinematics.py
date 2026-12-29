# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Batched differentiable FK extracted from each registered native robot model.

Used only for numerical search. MuJoCo remains the independent physical and
pixel validator; no model geometry, camera, timing or acceptance is changed.
"""

import numpy as np
import torch
from .morphology import SIDES, get_backend
import mujoco


def matrix_from_six(value):
    a = value[..., :3]
    b = value[..., 3:]
    a = a / torch.linalg.vector_norm(a, dim=-1, keepdim=True).clamp_min(1e-15)
    b = b - a * (a * b).sum(-1, keepdim=True)
    b = b / torch.linalg.vector_norm(b, dim=-1, keepdim=True).clamp_min(1e-15)
    return torch.stack([a, b, torch.linalg.cross(a, b, dim=-1)], dim=-1)


class NativeKinematics:
    """Batched FK/Jacobians extracted from any registered native arm model."""

    def __init__(self, model, device="cuda", dtype=torch.float64, model_backend=None):
        self.backend = get_backend(model_backend)
        self.model = model
        self.device = device
        self.dtype = dtype
        self.joint_count = self.backend.joint_count
        self.tensor = lambda value: torch.as_tensor(np.asarray(value).copy(), device=device, dtype=dtype)
        self.orientation_axes = self.tensor(self.backend.orientation_axes.astype(float))
        self.arm_indices = np.asarray([self.backend.arm_indices(model, s) for s in SIDES])
        self.body_indices = np.asarray(
            [
                [model.body(self.backend.base_body_name(s)).id]
                + [int(model.jnt_bodyid[model.joint(n).id]) for n in self.backend.arm_joint_names(s)]
                for s in SIDES
            ]
        )
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        positions = []
        rotations = []
        axes = []
        pivots = []
        ranges = []
        references = []
        for si, side in enumerate(SIDES):
            bp = []
            br = []
            aa = []
            pv = []
            rr = []
            ref = []
            for j, name in enumerate(self.backend.arm_joint_names(side)):
                parent, body = self.body_indices[si, j : j + 2]
                parentR = data.xmat[parent].reshape(3, 3)
                bodyR = data.xmat[body].reshape(3, 3)
                joint = model.joint(name)
                bp.append(parentR.T @ (data.xpos[body] - data.xpos[parent]))
                br.append(parentR.T @ bodyR)
                aa.append(model.jnt_axis[joint.id])
                pv.append(model.jnt_pos[joint.id])
                rr.append(self.backend.joint_bounds(model)[int(joint.qposadr[0])])
                ref.append(model.qpos0[int(joint.qposadr[0])])
            positions.append(bp)
            rotations.append(br)
            axes.append(aa)
            pivots.append(pv)
            ranges.append(rr)
            references.append(ref)
        self.local_positions = self.tensor(positions)
        self.local_rotations = self.tensor(rotations)
        self.axes = self.tensor(axes)
        self.pivots = self.tensor(pivots)
        self.ranges = self.tensor(np.clip(ranges, -2 * np.pi, 2 * np.pi))
        self.references = self.tensor(references)
        self.base_positions = self.tensor(data.xpos[self.body_indices[:, 0]])
        self.base_rotations = self.tensor(data.xmat[self.body_indices[:, 0]].reshape(2, 3, 3))
        self.eye = torch.eye(3, device=device, dtype=dtype)
        a = self.axes
        zero = torch.zeros_like(a[..., 0])
        self.skew = torch.stack(
            [zero, -a[..., 2], a[..., 1], a[..., 2], zero, -a[..., 0], -a[..., 1], a[..., 0], zero], dim=-1
        ).reshape(2, self.joint_count, 3, 3)
        self.outer = a[..., None] * a[..., None, :]
        self.set_gripper_reference(np.asarray(model.qpos0)[None])

    def set_gripper_reference(self, full_qpos):
        # Exact native jaw-dependent TCP calibration; arm FK remains batched.
        model = self.model
        data = mujoco.MjData(model)
        positions = []
        rotations = []
        for row in full_qpos:
            data.qpos[:] = row
            data.qpos[self.arm_indices.ravel()] = model.qpos0[self.arm_indices.ravel()]
            mujoco.mj_forward(model, data)
            ps = []
            rs = []
            for si, side in enumerate(SIDES):
                point, rotation, *_ = self.backend.pose_and_jac(model, data, side, [])
                body = self.body_indices[si, -1]
                R = data.xmat[body].reshape(3, 3)
                ps.append(R.T @ (point - data.xpos[body]))
                rs.append(R.T @ rotation)
            positions.append(ps)
            rotations.append(rs)
        self.tool_positions = self.tensor(positions)
        self.tool_rotations = self.tensor(rotations)

    def forward(self, q, base_position=None, base_rotation=None, return_rotations=False, return_jacobians=False):
        n = len(q)
        P = self.base_positions if base_position is None else base_position
        R = self.base_rotations if base_rotation is None else base_rotation
        P = P.unsqueeze(0).expand(n, -1, -1) if P.ndim == 2 else P
        R = R.unsqueeze(0).expand(n, -1, -1, -1) if R.ndim == 3 else R
        if q.shape != (n, 2, self.joint_count):
            raise ValueError(("invalid arm coordinates", q.shape, self.joint_count))
        bodies = [P]
        body_rotations = [R]
        world_axes = []
        world_points = []
        for j in range(self.joint_count):
            before = R @ self.local_rotations[:, j]
            angle = q[:, :, j] - self.references[:, j]
            sine = torch.sin(angle)[..., None, None]
            cosine = torch.cos(angle)[..., None, None]
            turn = cosine * self.eye + (1 - cosine) * self.outer[:, j] + sine * self.skew[:, j]
            pivot = self.pivots[:, j]
            origin = P + (R @ self.local_positions[:, j, :, None]).squeeze(-1)
            if return_jacobians:
                world_axes.append((before @ self.axes[:, j, :, None]).squeeze(-1))
                world_points.append(origin + (before @ pivot[..., None]).squeeze(-1))
            P = origin + (before @ (pivot - (turn @ pivot[..., None]).squeeze(-1))[..., None]).squeeze(-1)
            R = before @ turn
            bodies.append(P)
            body_rotations.append(R)
        count = self.tool_positions.shape[0]
        if n % count:
            raise ValueError(("jaw reference/frame batch mismatch", n, count))
        tp = self.tool_positions.repeat(n // count, 1, 1)
        tr = self.tool_rotations.repeat(n // count, 1, 1, 1)
        tcpP = P + (R @ tp[..., None]).squeeze(-1)
        tcpR = R @ tr
        result = (tcpP, tcpR, torch.stack(bodies, dim=2))
        if return_rotations:
            result = (*result, torch.stack(body_rotations, dim=2))
        if return_jacobians:
            aa = torch.stack(world_axes, dim=2)
            pp = torch.stack(world_points, dim=2)
            result = (
                *result,
                torch.linalg.cross(aa, tcpP[:, :, None, :] - pp, dim=-1).transpose(-1, -2),
                aa.transpose(-1, -2),
            )
        return result
