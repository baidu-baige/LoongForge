# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VPP2 LIBERO canonical payload: state encoding, camera order and official prompt."""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

from loongforge.evaluation.embodied.payload_builders.base import PayloadBuilder
from loongforge.evaluation.embodied.payload_builders.registry import register_payload_builder


VPP2_PROMPT_TEMPLATE = (
    "A video recorded from a robot's point of view executing the following instruction: {task}"
)


def _quat_to_axisangle(quat_xyzw: np.ndarray) -> np.ndarray:
    """Mirror the official quat2axisangle op-by-op; no normalize/hemisphere/mutation.

    Computes per-op on the observation's native precision (float32 stays float32);
    only the final axis-angle output is cast to canonical float32.
    """
    quat = np.asarray(quat_xyzw).copy()
    if quat.dtype not in (np.float32, np.float64):
        quat = quat.astype(np.float64)
    if quat.shape != (4,) or not np.isfinite(quat).all():
        raise ValueError("VPP2 requires finite xyzw quaternion[4]")
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return (quat[:3] * 2.0 * math.acos(quat[3]) / den).astype(np.float32)


def encode_libero_state_ee8(state_raw: Dict[str, Any]) -> np.ndarray:
    """pos3 + official xyzw axisangle3 + raw gripper_qpos2 as finite float32."""
    fields = []
    for name, size in (("eef_pos", 3), ("eef_quat", 4), ("gripper_qpos", 2)):
        # The generic canonical quat is float32; the native field keeps the
        # simulator precision (official casts the whole state after axis-angle).
        value = state_raw.get("eef_quat_native") if name == "eef_quat" else None
        if value is None:
            value = state_raw.get(name)
        if value is None:
            raise ValueError(f"VPP2 LIBERO requires {name}[{size}]")
        array = np.asarray(value) if name == "eef_quat" else np.asarray(value, dtype=np.float32)
        if array.shape != (size,) or not np.isfinite(array).all():
            raise ValueError(f"VPP2 LIBERO requires finite {name}[{size}]")
        fields.append(array)
    return np.concatenate([fields[0], _quat_to_axisangle(fields[1]), fields[2]]).astype(np.float32)


@register_payload_builder("vpp2")
class VPP2PayloadBuilder(PayloadBuilder):
    """The adapter already rotated cameras 180; gripper is converted once in the wrapper."""

    state_encoding: str = "libero_ee8"
    action_encoding: str = "axis_angle"
    action_dim: int = 7
    action_horizon: int = 32
    disable_action_cache: bool = False
    supports_batching = False

    def build(self, canonical: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        """Return predict_action kwargs; no requantize/resize/double prompt wrapping.

        Args:
            canonical: canonical obs from the LIBERO adapter (images/instruction/state_raw).
            ctx: run context; not read by this implementation.

        Returns:
            A dict with images, instructions and state for predict_action.

        Raises:
            ValueError: protocol drift, missing cameras or incomplete state.
        """
        if (self.state_encoding, self.action_encoding, self.action_dim, self.action_horizon) != (
            "libero_ee8", "axis_angle", 7, 32
        ):
            raise ValueError("VPP2 payload supports only released LIBERO state8/action7/horizon32")
        if self.disable_action_cache:
            raise ValueError(
                "VPP2 original2000 requires client-owned chunk execution; "
                "disable_action_cache must be false"
            )
        cameras = canonical["images"]
        primary, wrist = cameras.get("primary"), cameras.get("wrist")
        if primary is None or wrist is None:
            raise ValueError("VPP2 LIBERO requires primary and wrist camera views")
        task = canonical["instruction"]
        if not isinstance(task, str):
            raise ValueError("VPP2 instruction must be the raw LIBERO task string")
        return {
            "images": [np.asarray(primary), np.asarray(wrist)],
            "instructions": [VPP2_PROMPT_TEMPLATE.format(task=task)],
            "state": encode_libero_state_ee8(canonical.get("state_raw") or {}),
        }
