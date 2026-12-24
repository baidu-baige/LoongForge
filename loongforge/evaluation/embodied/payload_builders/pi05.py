# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Pi0.5 PayloadBuilder.

Pi0.5 uses an ee-space canonical action (pos + axis_angle + gripper) and does
not consume a proprio state on eval — the training-side collator stubs it out.
This PayloadBuilder therefore keeps ``state`` optional and mostly emits image
and instruction fields, plus the ``unnorm_key`` dataset statistics selector.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from loongforge.evaluation.embodied.adapters.robotwin import ROBOTWIN_ACTION_DIM
from loongforge.evaluation.embodied.payload_builders.base import PayloadBuilder, resize_with_pad
from loongforge.evaluation.embodied.payload_builders.registry import register_payload_builder

# openpi pi05 image resolution.
_DROID_IMAGE_SIZE = 224

# openpi Aloha/RoboTwin proprio helpers (adapt_to_pi input side). These used to
# live in ``adapters/robotwin.py``; they now live next to their only consumer
# (this PayloadBuilder) so the proprio conversion no longer imports behavior
# from the adapter. The tiny ``_normalize_range`` / ``_unnormalize_range`` and
# ``_PI05_JOINT_FLIP_MASK`` duplicated in ``action_decoders/joint.py`` (action
# side) are intentionally copied rather than shared, to avoid a shared module.
_PI05_JOINT_FLIP_MASK = np.asarray([1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1, 1, 1], dtype=np.float32)


def _normalize_range(x: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """Linear normalize ``x`` from [min_val, max_val] into [0, 1]."""
    return (x - min_val) / (max_val - min_val)


def _unnormalize_range(x: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """Inverse of :func:`_normalize_range`."""
    return x * (max_val - min_val) + min_val


def gripper_to_angular(value: np.ndarray) -> np.ndarray:
    """Aloha linear gripper -> pi angular space (openpi aloha_policy)."""
    value = _unnormalize_range(value, min_val=0.01844, max_val=0.05800)

    def linear_to_radian(linear_position: np.ndarray, arm_length: float, horn_radius: float) -> np.ndarray:
        ratio = (horn_radius**2 + linear_position**2 - arm_length**2) / (2 * horn_radius * linear_position)
        return np.arcsin(np.clip(ratio, -1.0, 1.0))

    value = linear_to_radian(value, arm_length=0.036, horn_radius=0.022)
    return _normalize_range(value, min_val=0.5476, max_val=1.6296)


def adapt_to_pi_decode_state(state: np.ndarray) -> np.ndarray:
    """Env joint state -> pi internal space (input side of adapt_to_pi)."""
    out = np.asarray(state, dtype=np.float32).reshape(-1).copy()
    if out.size < ROBOTWIN_ACTION_DIM:
        raise ValueError(f"pi05_aloha_14d state must be {ROBOTWIN_ACTION_DIM}D, got {out.size}D")
    out = out[:ROBOTWIN_ACTION_DIM]
    out = _PI05_JOINT_FLIP_MASK * out
    out[[6, 13]] = gripper_to_angular(out[[6, 13]])
    return out.astype(np.float32)


def _quat_to_axisangle_f32(quat_xyzw: np.ndarray) -> np.ndarray:
    """robosuite ``(x, y, z, w)`` quaternion -> axis-angle, computed in float32.

    Same formula as robosuite ``quat2axisangle`` (no hemisphere canonicalization).
    Kept in float32 to match the LIBERO pi0.5 eval stack the checkpoints were
    validated on; the fastwam builder's float64 variant differs at ~1e-7.
    """
    quat = np.asarray(quat_xyzw, dtype=np.float32).reshape(-1)[:4].copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(float(den), 0.0):
        return np.zeros(3, dtype=np.float32)
    return (quat[:3] * 2.0 * math.acos(float(quat[3])) / den).astype(np.float32)


def encode_libero_state_ee8(state_raw: Dict[str, Any]) -> np.ndarray:
    """LIBERO proprio -> 8D ``observation.state`` (eef pos3 + axis-angle3 + gripper qpos2).

    Pair with ``benchmark.prefer_controller_ee: false`` so ``eef_pos`` is
    ``robot0_eef_pos`` (the source the LIBERO datasets were recorded from).
    """
    eef_pos = np.asarray(state_raw.get("eef_pos"), dtype=np.float32).reshape(-1)
    eef_quat = np.asarray(state_raw.get("eef_quat"), dtype=np.float32).reshape(-1)
    gripper_qpos = np.asarray(state_raw.get("gripper_qpos"), dtype=np.float32).reshape(-1)
    if eef_pos.size != 3 or eef_quat.size != 4 or gripper_qpos.size != 2:
        raise ValueError(
            "pi05 libero_ee8 state requires eef_pos[3], eef_quat[4] and gripper_qpos[2]; "
            f"got sizes {eef_pos.size}/{eef_quat.size}/{gripper_qpos.size}"
        )
    return np.concatenate([eef_pos, _quat_to_axisangle_f32(eef_quat), gripper_qpos]).astype(np.float32)


def _pack_images(images_by_cam: Dict[str, Optional[np.ndarray]]) -> List[np.ndarray]:
    """Convert per-camera dict to the ``[primary(+wrist|left|right)]`` list Pi05 expects.

    Bimanual benchmarks (RoboTwin) send ``head + left + right``. Single-arm
    benchmarks send ``primary + wrist``. LIBERO uses ``primary + wrist``.
    """
    primary = images_by_cam.get("primary")
    if primary is None:
        primary = images_by_cam.get("head")
    if primary is None:
        raise ValueError("images_by_cam must contain 'primary' or 'head'")
    packed: List[np.ndarray] = [np.asarray(primary)]

    left = images_by_cam.get("left")
    right = images_by_cam.get("right")
    if left is not None and right is not None:
        packed.append(np.asarray(left))
        packed.append(np.asarray(right))
        return packed

    wrist = images_by_cam.get("wrist")
    if wrist is None:
        wrist = right if right is not None else left
    if wrist is not None:
        packed.append(np.asarray(wrist))
    return packed


def _pack_ordered_views(
    images_by_cam: Dict[str, Optional[np.ndarray]],
    order: Sequence[str],
    *,
    layout_name: str,
) -> List[np.ndarray]:
    """Pack canonical camera views in ``order``, raising on any missing view."""
    missing = [name for name in order if images_by_cam.get(name) is None]
    if missing:
        raise ValueError(
            f"view_layout {layout_name!r} requires {list(order)!r} views; missing {missing!r}"
        )
    return [np.asarray(images_by_cam[name]) for name in order]


def _pack_images_vlabench(images_by_cam: Dict[str, Optional[np.ndarray]]) -> List[np.ndarray]:
    """Official openpi VLABench camera order: ``[front, right, wrist]`` (base, left_wrist, right_wrist)."""
    return _pack_ordered_views(images_by_cam, ("primary", "right", "wrist"), layout_name="vlabench")


def _pack_images_droid(images_by_cam: Dict[str, Optional[np.ndarray]], size: int) -> List[np.ndarray]:
    """openpi DROID layout ``[exterior, wrist]``, each resize-with-padded to ``size``.

    Matches the official RoboLab pi0-family client: the exterior view is
    ``over_shoulder_left_camera`` (canonical ``left``) and frames are resized
    client-side with PIL before inference. Pair with ``empty_cameras: 1`` for the
    masked third slot openpi feeds the model.
    """
    exterior = images_by_cam.get("left")
    wrist = images_by_cam.get("wrist")
    if exterior is None or wrist is None:
        raise ValueError("view_layout 'droid' needs the 'left' (exterior) and 'wrist' views")
    return [resize_with_pad(np.asarray(exterior), size, size), resize_with_pad(np.asarray(wrist), size, size)]


def _pack_images_robocasa365(images_by_cam: Dict[str, Optional[np.ndarray]]) -> List[np.ndarray]:
    """openpi RoboCasa365 layout ``[left, wrist, right]`` (no 180-deg rotation)."""
    left = images_by_cam.get("left")
    wrist = images_by_cam.get("wrist")
    right = images_by_cam.get("right")
    if left is None or wrist is None or right is None:
        raise ValueError("view_layout 'robocasa365' needs 'left', 'wrist', and 'right' views")
    return [np.asarray(left), np.asarray(wrist), np.asarray(right)]


def encode_robocasa365_state_16d(state_raw: Dict[str, Any]) -> np.ndarray:
    """openpi RoboCasa365 16D state: [eef_pos(3), eef_rot(4), base_pos(3), base_rot(4), gripper_qpos(2)]."""
    required = (
        ("end_effector_position_relative", 3),
        ("end_effector_rotation_relative", 4),
        ("base_position", 3),
        ("base_rotation", 4),
        ("gripper_qpos", 2),
    )
    parts = []
    for key, dim in required:
        val = state_raw.get(key)
        if val is None:
            raise ValueError(f"pi05 robocasa365_16d state requires state_raw[{key!r}]")
        arr = np.asarray(val, dtype=np.float32).reshape(-1)
        if arr.size != dim:
            raise ValueError(f"pi05 robocasa365_16d expects {key!r} of dim {dim}, got {arr.size}")
        parts.append(arr)
    return np.concatenate(parts, axis=0).astype(np.float32)


def openpi_resize_with_pad(image: np.ndarray, size: int) -> np.ndarray:
    """openpi ``image_tools.resize_with_pad`` for HWC uint8 images (antialiased bilinear, rounded).

    openpi resizes with ``jax.image.resize(method="linear")``, which antialiases when downscaling,
    rounds back to uint8 and pads with black (extra row/column at the bottom/right). torch's
    antialiased bilinear reproduces it to within 1 LSB; the default non-antialiased resize does not
    (up to 80 LSB on 640x480 -> 224).
    """
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return resize_with_pad(np.asarray(image), size, size)

    img = np.asarray(image)
    h, w = img.shape[:2]
    ratio = max(w / size, h / size)
    rh, rw = int(h / ratio), int(w / ratio)
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float()
    x = F.interpolate(x, size=(rh, rw), mode="bilinear", align_corners=False, antialias=True)
    x = x.round().clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).numpy()
    out = np.zeros((size, size, img.shape[2]), dtype=np.uint8)
    top, left = (size - rh) // 2, (size - rw) // 2
    out[top:top + rh, left:left + rw] = x
    return out


@register_payload_builder("pi05")
class Pi05PayloadBuilder(PayloadBuilder):
    """Pi0.5 client-side payload assembly."""

    # Capability declarations (YAML-overridable via type annotations).
    #
    # Supported ``state_encoding`` values:
    #   ``""``            — no state kwarg (LIBERO / CALVIN / SimplerEnv default)
    #   ``passthrough``   — send ``canonical["state_raw"]["joint"]`` as-is; used
    #                       for ManiSkill where the adapter emits 8D Panda qpos
    #   ``aloha_pi``      — RoboTwin: env joint -> pi space
    #   ``libero_ee8``    — LIBERO 8D state: eef pos + axis-angle +
    #                       gripper qpos (use with prefer_controller_ee: false)
    state_encoding: str = ""
    action_encoding: str = "axis_angle"  # pos(3)+axis_angle(3)+grip(1)
    action_dim: int = 7
    action_horizon: int = 50
    # Blank camera slots appended after the real views. The official
    # ``lerobot/pi05_libero`` checkpoint expects 3 slots (base + wrist + 1 pad);
    # openpi masks the pad (image_mask=False), so we pass the mask rather than a
    # real third view: predict_action fills the slot with zeros. 0 = no padding.
    empty_cameras: int = 0
    # Camera packing: ``""`` = :func:`_pack_images`; ``droid`` = openpi DROID
    # ``[exterior, wrist]`` at 224x224 (RoboLab ``pi05_droid_jointpos``).
    view_layout: str = ""
    # >0: resize every view to this square size the openpi way before sending (RoboDojo Pi_05);
    # the model-side resize is then a no-op. 0 keeps the model-side (non-antialiased) resize.
    openpi_image_size: int = 0

    # Non-annotated attributes are internal (not YAML-overridable).
    unnorm_key = ""

    def __init__(
        self,
        yaml_model=None,
        yaml_server=None,
        yaml_benchmark=None,
    ) -> None:
        """Read pi05-specific instance fields on top of annotated defaults."""
        super().__init__(yaml_model=yaml_model, yaml_server=yaml_server, yaml_benchmark=yaml_benchmark)
        self.unnorm_key = str(self._yaml_model.get("unnorm_key", "") or "")

    def _encode_state(self, canonical: Dict[str, Any]) -> Optional[np.ndarray]:
        """Encode ``canonical.state_raw`` per ``self.state_encoding``."""
        if not self.state_encoding:
            return None
        state_raw = canonical.get("state_raw") or {}
        if self.state_encoding == "passthrough":
            joint = state_raw.get("joint")
            return np.asarray(joint, dtype=np.float32) if joint is not None else None
        if self.state_encoding == "aloha_pi":
            # RoboTwin openpi adapt_to_pi: env joint -> pi internal space.
            joint = state_raw.get("joint")
            return adapt_to_pi_decode_state(np.asarray(joint, dtype=np.float32)) if joint is not None else None
        if self.state_encoding == "libero_ee8":
            return encode_libero_state_ee8(state_raw)
        if self.state_encoding == "robocasa365_16d":
            return encode_robocasa365_state_16d(state_raw)
        raise ValueError(f"Unsupported pi05 state_encoding: {self.state_encoding!r}")

    def build(self, canonical: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        """Return the kwargs consumed by ``Pi05.predict_action``."""
        if self.view_layout == "droid":
            images = _pack_images_droid(canonical["images"], _DROID_IMAGE_SIZE)
        elif self.view_layout == "robocasa365":
            images = _pack_images_robocasa365(canonical["images"])
        elif self.view_layout == "vlabench":
            images = _pack_images_vlabench(canonical["images"])
        elif not self.view_layout:
            images = _pack_images(canonical["images"])
        else:
            raise ValueError(f"Unsupported pi05 view_layout: {self.view_layout!r}")
        image_size = int(self.openpi_image_size)
        if image_size > 0:
            images = [openpi_resize_with_pad(img, image_size) for img in images]
        kwargs: Dict[str, Any] = {
            "images": images,
            "instructions": [str(canonical["instruction"])],
            "state": self._encode_state(canonical),
        }
        # Ask the model to reserve extra image slots. The official
        # lerobot/pi05_libero checkpoint expects 3 slots (base + wrist + 1 pad)
        # and openpi masks the pad (image_mask=False), so we pass the mask rather
        # than a real third view; predict_action fills the slot with zeros.
        empty_cameras = max(0, int(self.empty_cameras))
        if empty_cameras:
            kwargs["image_mask"] = [True] * len(images) + [False] * empty_cameras
        if self.unnorm_key:
            kwargs["unnorm_key"] = self.unnorm_key
        return kwargs
