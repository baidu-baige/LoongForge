# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VPP2 canonical payload: LIBERO EE8 and RoboDojo EE16 (25-Hz T-shape history)."""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from loongforge.evaluation.embodied.payload_builders.base import PayloadBuilder
from loongforge.evaluation.embodied.payload_builders.registry import register_payload_builder


VPP2_PROMPT_TEMPLATE = (
    "A video recorded from a robot's point of view executing the following instruction: {task}"
)
ROBODOJO_TSHAPE_VIDEO_SIZE = (240, 416)
ROBODOJO_HISTORY_FRAMES = 8
ROBODOJO_HISTORY_STRIDE = 25
ROBODOJO_HISTORY_BUFFER_SIZE = 177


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


def encode_robodojo_state_ee16(state_raw: Dict[str, Any]) -> np.ndarray:
    """Pack left/right ee_pose(7: xyz+qwxyz) + gripper(1) into finite float32[16]."""
    parts = []
    for side in ("left", "right"):
        pose_val = state_raw.get(f"{side}_ee_pose")
        grip_val = state_raw.get(f"{side}_gripper")
        if grip_val is None:
            grip_val = state_raw.get(f"{side}_ee_joint_state")
        if pose_val is None or grip_val is None:
            raise ValueError(f"VPP2 RoboDojo requires state_raw {side}_ee_pose[7] and {side}_gripper[1]")
        pose = np.asarray(pose_val, dtype=np.float32).reshape(-1)
        grip = np.asarray(grip_val, dtype=np.float32).reshape(-1)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError(f"VPP2 RoboDojo requires finite {side}_ee_pose[7], got {pose.shape}")
        if grip.shape != (1,) or not np.isfinite(grip).all():
            raise ValueError(f"VPP2 RoboDojo requires finite {side}_gripper[1], got {grip.shape}")
        parts.extend((pose, grip))
    return np.concatenate(parts, axis=0).astype(np.float32)


def _as_uint8_hwc(image: Any) -> np.ndarray:
    """Normalize an input camera frame to contiguous HWC uint8 RGB."""
    array = np.asarray(image)
    if array.ndim != 3:
        raise ValueError(f"VPP2 RoboDojo RGB view must be HWC, got {array.shape}")
    if array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3, 4):
        array = np.transpose(array, (1, 2, 0))
    if array.shape[-1] < 3 or min(array.shape[:2]) < 1:
        raise ValueError(f"VPP2 RoboDojo RGB view needs 3 channels, got {array.shape}")
    array = array[..., :3]
    if np.issubdtype(array.dtype, np.floating):
        scale = 255.0 if float(np.nanmax(array)) <= 1.5 else 1.0
        array = np.clip(array * scale, 0, 255).astype(np.uint8)
    else:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def compose_robodojo_tshape_uint8(head: Any, left_wrist: Any, right_wrist: Any) -> np.ndarray:
    """Mirror official RoboDojo T-shape composition + bf16 + compact uint8 quantization.

    Resizes [head, left, right] to ([480,640], [240,240], [240,240]) with bilinear
    antialiasing, tiles [head | stack(left, right)] to [480,880], resizes to [240,416],
    maps to [-1, 1] in bfloat16, and quantizes to HWC uint8 exactly like official
    ``compose_training_condition`` followed by ``_normalized_to_uint8``.
    """
    import torch
    import torch.nn.functional as F

    try:
        import torchvision.transforms.functional as tv_f

        def _resize(tensor: torch.Tensor, size: List[int]) -> torch.Tensor:
            return tv_f.resize(
                tensor,
                size=size,
                interpolation=tv_f.InterpolationMode.BILINEAR,
                antialias=True,
            )
    except ImportError:
        def _resize(tensor: torch.Tensor, size: List[int]) -> torch.Tensor:
            return F.interpolate(
                tensor.unsqueeze(0),
                size=tuple(size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )[0]

    views = []
    for image in (head, left_wrist, right_wrist):
        tensor = torch.from_numpy(np.array(_as_uint8_hwc(image), copy=True))
        views.append(tensor.permute(2, 0, 1).to(torch.float32).div_(255.0))
    head_t = _resize(views[0], [480, 640])
    left_t = _resize(views[1], [240, 240])
    right_t = _resize(views[2], [240, 240])
    raw_layout = torch.cat([head_t, torch.cat([left_t, right_t], dim=1)], dim=2)
    cond = _resize(raw_layout, list(ROBODOJO_TSHAPE_VIDEO_SIZE)).mul(2.0).sub(1.0)
    cond_bf16 = cond.to(torch.bfloat16)
    quant = cond_bf16.float().clamp(-1.0, 1.0).add(1.0).mul(127.5).round().to(torch.uint8)
    return np.ascontiguousarray(quant.permute(1, 2, 0).cpu().numpy())


@register_payload_builder("vpp2")
class VPP2PayloadBuilder(PayloadBuilder):
    """Canonical payload builder for VPP2 LIBERO (EE8) and RoboDojo (EE16 + 25-Hz history)."""

    state_encoding: str = "libero_ee8"
    action_encoding: str = "axis_angle"
    action_dim: int = 7
    action_horizon: int = 32
    disable_action_cache: bool = False
    supports_batching = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._anchor_frame: Optional[np.ndarray] = None
        self._history: Deque[Tuple[int, np.ndarray]] = deque(maxlen=ROBODOJO_HISTORY_BUFFER_SIZE)
        self._last_observed_step: int = -1

    @property
    def tracks_step_history(self) -> bool:
        """Whether this builder requires per-step observations for temporal history."""
        return self.state_encoding == "robodojo_ee16"

    def reset(self, episode_id: Optional[str] = None) -> None:
        """Clear per-episode history buffer (RoboDojo 25-Hz stride-25 history)."""
        super().reset(episode_id)
        self._anchor_frame = None
        self._history = deque(maxlen=ROBODOJO_HISTORY_BUFFER_SIZE)
        self._last_observed_step = -1

    def observe(self, canonical: Dict[str, Any], episode_step: int) -> None:
        """Record one 25-Hz RoboDojo observation into the per-episode history deque."""
        step = int(episode_step)
        if step == self._last_observed_step:
            return
        if step == 0 and self._last_observed_step >= 0:
            self.reset()
        if step != self._last_observed_step + 1:
            raise RuntimeError(
                "VPP2 RoboDojo requires consecutive per-step observations for 25-Hz history: "
                f"expected step {self._last_observed_step + 1}, got {step}; "
                "set benchmark.chunk_start_obs_only: false"
            )
        cameras = canonical.get("images") or {}
        head = cameras.get("head")
        if head is None:
            head = cameras.get("primary")
        left, right = cameras.get("left"), cameras.get("right")
        if head is None or left is None or right is None:
            raise ValueError("VPP2 RoboDojo requires head, left and right camera views")
        frame = compose_robodojo_tshape_uint8(head, left, right)
        if step == 0 or self._anchor_frame is None:
            self._anchor_frame = frame
        self._history.append((step, frame))
        self._last_observed_step = step

    def select_history_frames(self) -> List[np.ndarray]:
        """Select [anchor, *8 strided history frames] matching official _build_history_condition."""
        if not self._history or self._anchor_frame is None:
            raise RuntimeError("VPP2 RoboDojo history buffer is empty; call observe() first")
        current_step = self._last_observed_step
        anchor = self._anchor_frame
        offsets = [-(ROBODOJO_HISTORY_FRAMES - 1 - idx) * ROBODOJO_HISTORY_STRIDE for idx in range(ROBODOJO_HISTORY_FRAMES)]
        step_to_frame = {int(s): f for s, f in self._history}
        selected: List[np.ndarray] = []
        for offset in offsets:
            req = current_step + int(offset)
            if req <= 0:
                frame = anchor
            elif req in step_to_frame:
                frame = step_to_frame[req]
            else:
                prior = [f for s, f in self._history if int(s) <= req]
                frame = prior[-1] if prior else anchor
            selected.append(frame)
        return [anchor, *selected]

    def build(self, canonical: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        """Return predict_action kwargs for released LIBERO or RoboDojo protocols."""
        if self.state_encoding == "robodojo_ee16":
            if (self.action_encoding, self.action_dim, self.action_horizon) != ("ee16", 16, 32):
                raise ValueError("VPP2 RoboDojo payload supports only ee16/action16/horizon32")
            if self.disable_action_cache:
                raise ValueError(
                    "VPP2 robodojo_ee16 requires chunked execution; disable_action_cache must be false"
                )
            task = canonical["instruction"]
            if not isinstance(task, str):
                raise ValueError("VPP2 instruction must be a task string")
            step = int((ctx or {}).get("episode_step", (canonical.get("meta") or {}).get("episode_step", 0)))
            self.observe(canonical, episode_step=step)
            return {
                "images": self.select_history_frames(),
                "instructions": [VPP2_PROMPT_TEMPLATE.format(task=task)],
                "state": encode_robodojo_state_ee16(canonical.get("state_raw") or {}),
            }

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
