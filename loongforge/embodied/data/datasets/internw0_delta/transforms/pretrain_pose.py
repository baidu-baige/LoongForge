# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Coordinate and rotation conversions for the canonical pretraining action space."""

import torch
import torch.nn.functional as F


def quat_to_rotvec(quaternion, xyzw=False):
    q = quaternion.float()
    if xyzw:
        q = torch.cat((q[..., 3:4], q[..., :3]), dim=-1)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    q = q * torch.where(q[..., :1] < 0, -1.0, 1.0)
    xyz = q[..., 1:]
    norm = xyz.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(norm, q[..., :1].clamp(-1.0, 1.0))
    return xyz * torch.where(norm > 1e-8, angle / norm, 2.0 * torch.ones_like(norm))


def rpy_to_rotvec(rpy):
    half = rpy.float() * 0.5
    cr, cp, cy = (torch.cos(v) for v in half.split(1, dim=-1))
    sr, sp, sy = (torch.sin(v) for v in half.split(1, dim=-1))
    return quat_to_rotvec(
        torch.cat(
            (
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ),
            dim=-1,
        )
    )


def rotvec_to_matrix(rotvec):
    rv = rotvec.float()
    theta = rv.norm(dim=-1, keepdim=True)
    x, y, z = (rv / theta.clamp_min(1e-8)).unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*rv.shape[:-1], 3, 3)
    eye = torch.eye(3, dtype=rv.dtype, device=rv.device).expand(*rv.shape[:-1], 3, 3)
    theta = theta.unsqueeze(-1)
    return eye + torch.sin(theta) * skew + (1.0 - torch.cos(theta)) * (skew @ skew)


def matrix_to_rotvec(matrix):
    """Pick the best-conditioned quaternion component, including near-pi turns."""
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = matrix.float().reshape(*matrix.shape[:-2], 9).unbind(-1)
    magnitudes = (
        torch.stack(
            (1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22, 1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22), dim=-1
        )
        .clamp_min(0)
        .sqrt()
    )
    candidates = torch.stack(
        (
            torch.stack((magnitudes[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01), dim=-1),
            torch.stack((m21 - m12, magnitudes[..., 1] ** 2, m10 + m01, m02 + m20), dim=-1),
            torch.stack((m02 - m20, m10 + m01, magnitudes[..., 2] ** 2, m12 + m21), dim=-1),
            torch.stack((m10 - m01, m20 + m02, m21 + m12, magnitudes[..., 3] ** 2), dim=-1),
        ),
        dim=-2,
    ) / (2.0 * magnitudes[..., None].clamp_min(0.1))
    index = magnitudes.argmax(dim=-1, keepdim=True).unsqueeze(-1).expand(*magnitudes.shape[:-1], 1, 4)
    q = candidates.gather(-2, index).squeeze(-2)
    q = torch.where(q[..., :1] < 0, -q, q)
    half = torch.atan2(torch.norm(q[..., 1:], p=2, dim=-1, keepdim=True), q[..., :1])
    angle = 2 * half
    small = angle.abs() < 1e-6
    ratio = torch.empty_like(angle)
    ratio[~small] = torch.sin(half[~small]) / angle[~small]
    ratio[small] = 0.5 - (angle[small] * angle[small]) / 48
    return q[..., 1:] / ratio


_ROBOT_TO_OPENCV = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
_OPENCV_TO_ROBOT = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
_IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
_FRAME_PRESETS = {
    "identity": _IDENTITY,
    "opencv": _IDENTITY,
    "ee_source_z_to_canonical_z": _IDENTITY,
    "robot_to_opencv": _ROBOT_TO_OPENCV,
    "ros_to_opencv": _ROBOT_TO_OPENCV,
    "opencv_to_robot": _OPENCV_TO_ROBOT,
    "opencv_to_ros": _OPENCV_TO_ROBOT,
}


def _frame_matrix(value, reference):
    if value is None:
        value = _IDENTITY
    if isinstance(value, dict):
        value = value.get("matrix", value.get("rotation", value.get("name", value.get("preset"))))
    if isinstance(value, str):
        if value.lower() not in _FRAME_PRESETS:
            raise ValueError(f"Unsupported InternW0 frame conversion: {value}")
        value = _FRAME_PRESETS[value.lower()]
    matrix = torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
    if matrix.shape != (3, 3):
        raise ValueError("InternW0 frame conversion requires a 3x3 rotation")
    return matrix


def transform_pose(pose, config, is_delta):
    """Convert world and end-effector coordinates while retaining delta semantics."""
    if not config:
        return pose
    world = _frame_matrix(config.get("world_from_source", config.get("canonical_world_from_source_world")), pose)
    canonical_ee = config.get("canonical_ee_from_source_ee", config.get("canonical_local_from_source_local"))
    if canonical_ee is not None:
        ee = _frame_matrix(canonical_ee, pose).transpose(-1, -2)
    else:
        ee = _frame_matrix(
            config.get("source_ee_from_canonical_ee", config.get("source_local_from_canonical_local")), pose
        )
    xyz, rotation = pose[..., :3], rotvec_to_matrix(pose[..., 3:6])
    if is_delta:
        delta_frame = config.get(
            "delta_frame", config.get("action_delta_frame", config.get("delta_pose_frame", "world"))
        )
        basis = (
            ee.transpose(-1, -2)
            if delta_frame in {"eef_local", "ee_local", "local", "source_ee", "source_local"}
            else world
        )
        rotation = basis @ rotation @ basis.transpose(-1, -2)
    else:
        basis = world
        rotation = world @ rotation @ ee
    return torch.cat((torch.einsum("ij,...j->...i", basis, xyz), matrix_to_rotvec(rotation)), dim=-1)


def pose_delta(current, target):
    rotation = rotvec_to_matrix(current[..., 3:6]).transpose(-1, -2) @ rotvec_to_matrix(target[..., 3:6])
    return torch.cat((target[..., :3] - current[..., :3], matrix_to_rotvec(rotation)), dim=-1)


def rotvec_pose(value, pose_input):
    expected = 7 if pose_input in {"xyz_quat_wxyz", "xyz_quat_xyzw"} else 6
    if value.shape[-1] != expected:
        raise ValueError(f"InternW0 {pose_input} pose requires {expected} fields")
    if pose_input == "xyz_rotvec":
        return value
    if pose_input in {"xyz_quat_wxyz", "xyz_quat_xyzw"}:
        rotation = quat_to_rotvec(value[..., 3:7], xyzw=pose_input.endswith("xyzw"))
    elif pose_input in {"xyz_rpy", "delta_xyz_rpy"}:
        rotation = rpy_to_rotvec(value[..., 3:6])
    else:
        raise ValueError(f"Unsupported InternW0 pose representation: {pose_input}")
    return torch.cat((value[..., :3], rotation), dim=-1)


def format_pose(pose, representation):
    if representation == "xyz_rotvec":
        return pose
    if representation != "xyz_rot6d":
        raise ValueError(f"Unsupported InternW0 output pose: {representation}")
    rotation = rotvec_to_matrix(pose[..., 3:6])
    return torch.cat((pose[..., :3], rotation[..., :, :2].transpose(-1, -2).reshape(*pose.shape[:-1], 6)), dim=-1)


def rot6d_to_matrix(rotation):
    first = F.normalize(rotation[..., :3], dim=-1)
    second = rotation[..., 3:6]
    second = F.normalize(second - (first * second).sum(dim=-1, keepdim=True) * first, dim=-1)
    return torch.stack((first, second, torch.cross(first, second, dim=-1)), dim=-1)


def rot6d_to_pose(pose):
    return torch.cat((pose[..., :3], matrix_to_rotvec(rot6d_to_matrix(pose[..., 3:9]))), dim=-1)


def interpolate_pose(current, future, alpha):
    xyz = torch.lerp(current[..., :3], future[..., :3], alpha)
    start = rot6d_to_matrix(current[..., 3:9])
    end = rot6d_to_matrix(future[..., 3:9])
    relative = matrix_to_rotvec(start.transpose(-1, -2) @ end)
    rotation = start @ rotvec_to_matrix(alpha * relative)
    return torch.cat((xyz, rotation[..., :, :2].transpose(-1, -2).reshape(*xyz.shape[:-1], 6)), dim=-1)
