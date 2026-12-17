# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
"""Regression for native-precision pose propagation; no simulator or model loads."""
import math
import numpy as np
from loongforge.evaluation.embodied.adapters.libero import LiberoAdapter


def test_adapter_preserves_native_quaternion_without_changing_existing_contract():
    quat = np.array([1e-4, 0.0, 0.0, math.sqrt(1 - 1e-8)], dtype=np.float64)
    obs = {
        "agentview_image": np.zeros((2, 2, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": np.zeros((2, 2, 3), dtype=np.uint8),
        "robot0_eef_pos": np.array([0.1, 0.2, 0.3]),
        "robot0_eef_quat": quat,
        "robot0_gripper_qpos": np.array([0.01, -0.01]),
    }
    raw = LiberoAdapter("libero_spatial", prefer_controller_ee=False).obs_to_canonical(
        obs, {"instruction": "test"}
    )["state_raw"]
    assert raw["eef_quat"].dtype == np.float32
    np.testing.assert_array_equal(raw["eef_quat"], quat.astype(np.float32))
    assert raw["eef_quat_native"].dtype == np.float64
    np.testing.assert_array_equal(raw["eef_quat_native"], quat)
    raw["eef_quat_native"][3] = -1
    assert obs["robot0_eef_quat"][3] > 0


def test_payload_axisangle_uses_native_quaternion_before_float32_cast():
    from loongforge.evaluation.embodied.payload_builders.vpp2 import encode_libero_state_ee8
    quat = np.array([1e-4, 0.0, 0.0, math.sqrt(1 - 1e-8)], dtype=np.float64)
    raw = {
        "eef_pos": np.zeros(3, dtype=np.float32),
        "eef_quat": quat.astype(np.float32),
        "eef_quat_native": quat,
        "gripper_qpos": np.zeros(2, dtype=np.float32),
    }
    expected = quat[:3] * 2 * math.acos(quat[3]) / np.sqrt(1 - quat[3] * quat[3])
    state = encode_libero_state_ee8(raw)
    assert state.dtype == np.float32 and state.shape == (8,)
    np.testing.assert_array_equal(state[3:6], expected.astype(np.float32))
    assert state[3] > 0
