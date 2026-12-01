# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""World-frame grasp-point pose math and bounds for RoboDojo's dual ARX X5 rig.

Conventions match RoboDojo's ``dual_x5.yml`` and the official RGB-only direct-EEF
baseline (``GPT_6_Astra_Direct_EEF``):

- Positions are reported and commanded at the **grasp point** (centre of the
  gripping face, ``GRASP_POINT_OFFSET_M`` ahead of ``link6`` along flange +x),
  never the flange itself.
- Orientation is three angles in degrees ``(pitch_deg, roll_deg, yaw_deg)``
  measured as extrinsic world-axis rotations ``Rz(yaw) @ Ry(roll) @ Rx(pitch)``
  from ``TOP_DOWN_QUAT`` (straight-down grasp, where flange +x points along
  world -z). This avoids the extrinsic-XYZ gimbal lock at straight-down grasps.
- Internal LoongForge geometry uses ``(x, y, z, w)`` quaternions, while Isaac
  Sim / RoboDojo uses ``(w, x, y, z)``; explicit converters bridge the two.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import numpy as np

from loongforge.embodied.agent.core.geometry import matrix_to_quat, matrix_to_rpy, quat_to_matrix, rpy_to_matrix

ARMS: Tuple[str, ...] = ("left", "right")
POSITION_AXES: Tuple[str, ...] = ("x", "y", "z")
ANGLE_AXES: Tuple[str, ...] = ("pitch_deg", "roll_deg", "yaw_deg")

# Flange orientation of a straight-down grasp (flange body +x points along world -z).
TOP_DOWN_QUAT_WXYZ: Tuple[float, float, float, float] = (0.5, -0.5, 0.5, 0.5)
TOP_DOWN_QUAT_XYZW: Tuple[float, float, float, float] = (-0.5, 0.5, 0.5, 0.5)

# Fixed world-frame base origins from RoboDojo's env_cfg/robot/dual_x5.yml.
ARM_BASE_ORIGIN: Dict[str, Tuple[float, float, float]] = {
    "left": (-0.300, -0.450, 0.765),
    "right": (0.300, -0.450, 0.765),
}

# ARX X5 URDF geometry (Assets/Robots/x5/X5A.urdf):
# link6 flange -> centre of link7 gripping face along flange +x.
GRASP_POINT_OFFSET_M = 0.1501
JAW_DEPTH_M = 0.015
GRASP_REACH_M = 0.80
TABLE_SURFACE_Z = 0.765
MIN_GRASP_Z = 0.70

ANGLE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "pitch_deg": (-180.0, 180.0),
    "roll_deg": (-90.0, 90.0),
    "yaw_deg": (-180.0, 180.0),
}
GRIPPER_BOUNDS: Tuple[float, float] = (0.0, 1.0)

_TOP_DOWN_ROT = quat_to_matrix(TOP_DOWN_QUAT_XYZW)


def wxyz_to_xyzw(quat_wxyz: Sequence[float]) -> np.ndarray:
    """Convert Isaac Sim ``(w, x, y, z)`` quaternion to LoongForge ``(x, y, z, w)``."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    q = np.array([x, y, z, w], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-8 or not np.isfinite(norm):
        raise ValueError("quaternion must be finite with non-zero norm")
    return q / norm


def xyzw_to_wxyz(quat_xyzw: Sequence[float]) -> np.ndarray:
    """Convert LoongForge ``(x, y, z, w)`` quaternion to Isaac Sim ``(w, x, y, z)``."""
    x, y, z, w = (float(v) for v in quat_xyzw)
    q = np.array([w, x, y, z], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-8 or not np.isfinite(norm):
        raise ValueError("quaternion must be finite with non-zero norm")
    return q / norm


def tool_axis_from_xyzw(quat_xyzw: Sequence[float]) -> np.ndarray:
    """World unit vector along the gripper's outward axis (flange body +x)."""
    return quat_to_matrix(quat_xyzw)[:, 0]


def flange_to_grasp_xyzw(flange_pos: Sequence[float], flange_quat_xyzw: Sequence[float]) -> np.ndarray:
    """Shift a flange position forward by ``GRASP_POINT_OFFSET_M`` along its tool axis."""
    return np.asarray(flange_pos, dtype=np.float64) + GRASP_POINT_OFFSET_M * tool_axis_from_xyzw(flange_quat_xyzw)


def grasp_to_flange_xyzw(grasp_pos: Sequence[float], target_quat_xyzw: Sequence[float]) -> np.ndarray:
    """Recover the flange position that places the grasp point at ``grasp_pos``."""
    return np.asarray(grasp_pos, dtype=np.float64) - GRASP_POINT_OFFSET_M * tool_axis_from_xyzw(target_quat_xyzw)


def angles_to_quat_xyzw(pitch_deg: float, roll_deg: float, yaw_deg: float) -> np.ndarray:
    """Build world ``(x, y, z, w)`` flange quaternion from top-down-relative angles in degrees.

    Rotates ``TOP_DOWN_QUAT`` extrinsically by ``pitch_deg`` about world +x,
    then ``roll_deg`` about world +y, then ``yaw_deg`` about world +z.
    """
    delta_rot = rpy_to_matrix([math.radians(pitch_deg), math.radians(roll_deg), math.radians(yaw_deg)])
    return matrix_to_quat(delta_rot @ _TOP_DOWN_ROT)


def quat_xyzw_to_angles(quat_xyzw: Sequence[float]) -> Tuple[float, float, float]:
    """Recover ``(pitch_deg, roll_deg, yaw_deg)`` relative to ``TOP_DOWN_QUAT``."""
    relative_rot = quat_to_matrix(quat_xyzw) @ _TOP_DOWN_ROT.T
    pitch, roll, yaw = matrix_to_rpy(relative_rot)
    return (math.degrees(pitch) + 0.0, math.degrees(roll) + 0.0, math.degrees(yaw) + 0.0)


def orientation_error_deg(quat_a_xyzw: Sequence[float], quat_b_xyzw: Sequence[float]) -> float:
    """Geodesic angle in degrees between two ``(x, y, z, w)`` quaternions."""
    qa = np.asarray(quat_a_xyzw, dtype=np.float64)
    qb = np.asarray(quat_b_xyzw, dtype=np.float64)
    qa = qa / np.linalg.norm(qa)
    qb = qb / np.linalg.norm(qb)
    return math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(qa, qb))))))


def dimension_labels(arms: Sequence[str] = ARMS) -> Tuple[str, ...]:
    """All 14 named Cartesian + gripper dimensions, left arm first."""
    return tuple(
        label
        for arm in arms
        for label in (
            *(f"{arm}_{axis}" for axis in POSITION_AXES),
            *(f"{arm}_{axis}" for axis in ANGLE_AXES),
            f"{arm}_gripper",
        )
    )


def dimension_bounds(label: str) -> Tuple[float, float]:
    """Safe workspace ``(low, high)`` bounds for one named dimension."""
    arm, _, axis = label.partition("_")
    if axis == "gripper":
        return GRIPPER_BOUNDS
    if axis in ANGLE_BOUNDS:
        return ANGLE_BOUNDS[axis]
    origin = ARM_BASE_ORIGIN[arm]
    idx = POSITION_AXES.index(axis)
    low = MIN_GRASP_Z if axis == "z" else origin[idx] - GRASP_REACH_M
    high = origin[idx] + GRASP_REACH_M
    return (round(low, 3), round(high, 3))


def bounds_summary(arms: Sequence[str] = ARMS) -> str:
    """Compact human-readable bounds list for the tool description."""
    return ", ".join(
        f"{label}: [{lo:.4g}, {hi:.4g}]"
        for label in dimension_labels(arms)
        for lo, hi in (dimension_bounds(label),)
    )
