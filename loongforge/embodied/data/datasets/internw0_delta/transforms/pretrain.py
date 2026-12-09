# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Pretraining pose conversions, canonical 80D projection, fields and transform."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .internw0_delta_transform import InternW0KeyMappingTransform

__all__ = [
    "CanonicalPretrainFields",
    "InternW0PretrainTransform",
    "PretrainProjection",
    "ProjectedPretrainFields",
    "RetimedPretrainFields",
    "format_pose",
    "interpolate_pose",
    "matrix_to_rotvec",
    "pose_delta",
    "quat_to_rotvec",
    "rot6d_to_matrix",
    "rot6d_to_pose",
    "rotvec_pose",
    "rotvec_to_matrix",
    "rpy_to_rotvec",
    "transform_pose",
]

_STATE = "derived.state80"
_ACTION = "derived.action80"
_STATE_MASK = "derived.state_mask80"
_ACTION_MASK = "derived.action_mask80"
_CONTRACT = "derived.contract"
_CONTRACT_VERSION = "internw0.pose80.v1"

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


class PretrainProjection:
    """Resolve slot assignments once, then project each source window into 80D."""

    def __init__(self, config: dict, *, retimed: bool = False):
        self.config = config
        self.components = []
        self.columns = set()
        for slot in config["slots"].values():
            if not isinstance(slot, dict) or slot.get("pad"):
                continue
            for name, component in slot.items():
                if not isinstance(component, dict) or component.get("pad"):
                    continue
                if component.get("fk") or component.get("state_delta_key") or component.get("state_future_key"):
                    raise ValueError(f"Unsupported InternW0 source projection: {component}")
                self.components.append((name, component))
                self.columns.update(
                    value for key, value in component.items() if key.endswith("_key") and isinstance(value, str)
                )
                if isinstance(component.get("key"), str):
                    self.columns.add(component["key"])
        self.columns = tuple(sorted(self.columns))
        if not self.columns:
            raise ValueError("InternW0 pretrain projection has no source fields")
        self.required_semantics = config.get("required_semantics")
        if not retimed and (
            config.get("action_pose_semantics") == "state_delta_common"
            or config.get("action_translation_frame") == "start_observation_common"
        ):
            raise ValueError("InternW0 retimed wrist projection requires its dedicated source adapter")

    def query_v2(self, table, step, horizon):
        rows = np.arange(step, step + horizon + 1)
        indices = np.minimum(rows, len(table) - 1)
        pad = torch.from_numpy(rows >= len(table))
        result = {}
        for key in self.columns:
            result[key] = torch.from_numpy(np.stack(table[key].iloc[indices].to_numpy()))
            result[f"{key}_is_pad"] = pad
        if self.required_semantics:
            key = self.required_semantics["key"]
            result[key] = table[key].iloc[step]
        return result

    def delta_timestamps(self, dataset, info, fps, horizon=None):
        horizon = dataset._action_horizon if horizon is None else horizon
        offsets = [i / fps for i in range(horizon + 1)]
        values = {key: offsets for key in self.columns}
        for key, feature in info["features"].items():
            if feature.get("dtype") in {"video", "image"}:
                values[key] = [offset / fps for offset in dataset._strategy_kwargs["observation_frame_offsets"]]
        return values

    def _setting(self, component, kind, name, default=None):
        return (
            component.get(f"{kind}_{name}")
            or component.get(name)
            or self.config.get(f"{kind}_{name}")
            or self.config.get(name)
            or default
        )

    @staticmethod
    def _feature(sample, key, rows, raw_slice):
        value = torch.as_tensor(sample[key])[rows].float()
        if value.ndim == 1:
            value = value.unsqueeze(-1)
        if raw_slice is not None:
            value = value[..., slice(*raw_slice)]
        return value

    def _component(self, sample, component, rows, kind):
        key = component.get(f"{kind}_key") or component.get("key")
        if key is None:
            return None
        raw_slice = component.get(f"{kind}_raw_slice") or component.get("raw_slice")
        value = self._feature(sample, key, rows, raw_slice)
        if component.get(f"{kind}_scale") is not None:
            value = value * torch.as_tensor(component[f"{kind}_scale"], dtype=value.dtype)
        if component.get(f"{kind}_offset") is not None:
            value = value + torch.as_tensor(component[f"{kind}_offset"], dtype=value.dtype)
        return value

    def _pose(self, sample, component, rows, kind, *, absolute=False):
        pose_input = self._setting(component, kind, "pose_input", "xyz_rotvec")
        direct = self._component(sample, component, rows, kind)
        if direct is not None:
            pose = rotvec_pose(direct, pose_input)
        else:
            pos_key = component.get(f"{kind}_position_key") or component.get("position_key")
            rot_key = (
                component.get(f"{kind}_rotation_key")
                or component.get(f"{kind}_orientation_key")
                or component.get("rotation_key")
                or component.get("orientation_key")
            )
            if not pos_key or not rot_key:
                return None
            pos = self._feature(
                sample, pos_key, rows, component.get(f"{kind}_position_slice") or component.get("position_slice")
            )
            rot = self._feature(
                sample,
                rot_key,
                rows,
                component.get(f"{kind}_rotation_slice")
                or component.get(f"{kind}_orientation_slice")
                or component.get("rotation_slice")
                or component.get("orientation_slice"),
            )
            rotvec = quat_to_rotvec(rot, xyzw="xyzw" in pose_input) if rot.shape[-1] == 4 else rpy_to_rotvec(rot)
            pose = torch.cat((pos, rotvec), dim=-1)
        frames = {}
        for config in (self.config, component):
            for key in ("frame_transform", f"{kind}_frame_transform"):
                frames.update(config.get(key, {}))
        semantic = self._setting(component, kind, "pose_semantics")
        is_delta = not absolute and (
            semantic in {"delta", "relative", "velocity"}
            if semantic is not None
            else kind == "action" and pose_input.startswith("delta_")
        )
        return transform_pose(pose, frames, is_delta)

    def _eef(self, sample, component, rows, kind, next_rows):
        if kind == "action":
            selected = next_rows if component.get("action_from_next_action") else rows
            semantic = self._setting(component, kind, "pose_semantics")
            if component.get("action_from_state_delta"):
                current = self._pose(sample, component, rows, "state", absolute=True)
                target = self._pose(sample, component, next_rows, "state", absolute=True)
                pose = pose_delta(current, target)
            elif semantic in {"absolute", "absolute_target", "target", "target_pose"}:
                current = self._pose(sample, component, rows, "state", absolute=True)
                target = self._pose(sample, component, selected, "action", absolute=True)
                pose = pose_delta(current, target)
            else:
                pose = self._pose(sample, component, selected, kind)
        else:
            pose = self._pose(sample, component, rows, kind)
        if pose is None:
            return None
        return format_pose(pose, self._setting(component, kind, "pose_output", "xyz_rotvec"))

    def project(self, sample, kind, horizon):
        if self.required_semantics and sample.get(self.required_semantics["key"]) != self.required_semantics["value"]:
            raise ValueError("InternW0 source does not match its canonical coordinate contract")
        length = horizon + 1 if kind == "state" else horizon
        rows = slice(0, length)
        next_rows = slice(1, horizon + 1)
        output = torch.zeros(length, 80)
        dim_pad = torch.ones(80, dtype=torch.bool)
        has_validity = any(
            component.get(f"{kind}_validity_key") or component.get("validity_key") for _, component in self.components
        )
        validity = torch.zeros_like(output, dtype=torch.bool) if has_validity else None
        for name, component in self.components:
            target = component.get(f"{kind}_target_slice") or component.get("target_slice")
            if target is None or not component.get(f"{kind}_enabled", True):
                continue
            if name == "ee":
                value = self._eef(sample, component, rows, kind, next_rows)
            elif kind == "action" and component.get("action_from_next_state"):
                value = self._component(sample, component, next_rows, "state")
            elif kind == "action" and component.get("action_from_next_action"):
                value = self._component(sample, component, next_rows, "action")
            else:
                value = self._component(sample, component, rows, kind)
            if value is None:
                continue
            start, end = target
            if value.shape != (length, end - start):
                raise ValueError(
                    f"InternW0 {kind} slot {name} expects {(length, end - start)}, got {tuple(value.shape)}"
                )
            output[:, start:end] = value
            dim_pad[start:end] = False
            if validity is not None:
                key = component.get(f"{kind}_validity_key") or component.get("validity_key")
                if key:
                    raw_slice = (
                        component.get(f"{kind}_validity_raw_slice")
                        or component.get("validity_raw_slice")
                        or component.get(f"{kind}_raw_slice")
                        or component.get("raw_slice")
                    )
                    use_next_row = kind == "action" and (
                        component.get("action_from_next_state") or component.get("action_from_next_action")
                    )
                    validity_rows = next_rows if use_next_row else rows
                    valid = self._feature(sample, key, validity_rows, raw_slice).bool()
                    validity[:, start:end] = valid
                else:
                    validity[:, start:end] = True
        return output, dim_pad, validity


class CanonicalPretrainFields:
    """Query and normalize canonical 80D features, preserving per-cell validity."""

    def __init__(self, stats_path: str, group: str, stats_config: dict, post_normalize: dict):
        payload = json.loads(Path(stats_path).expanduser().read_text())
        stats = payload["groups"][group]
        mode = payload.get("norm_mode", stats_config.get("norm_mode", "q01/q99"))
        self.parameters = {}
        self.post_normalize = {}
        for kind in ("action", "state"):
            feature = stats[kind]["default"]
            if mode == "z-score":
                mean = torch.as_tensor(feature["global_mean"], dtype=torch.float32)
                std = torch.as_tensor(feature["global_std"], dtype=torch.float32).clamp_min(1e-8)
                scale, offset = 1.0 / std, -mean / std
            else:
                if mode not in {"min/max", "q01/q99"}:
                    raise ValueError(f"Unsupported InternW0 pretrain normalization mode: {mode}")
                low, high = ("min", "max") if mode == "min/max" else ("q01", "q99")
                minimum = torch.as_tensor(feature[f"global_{low}"], dtype=torch.float32)
                maximum = torch.as_tensor(feature[f"global_{high}"], dtype=torch.float32)
                width = maximum - minimum
                ignore = width.abs() < 1e-4
                rules = stats_config.get("minimum_widths", {}).get(kind, {}).get(group, [])
                if isinstance(rules, dict):
                    rules = [rules]
                for rule in rules:
                    requested = torch.zeros_like(width)
                    requested[rule["dims"]] = float(rule["width"])
                    expanded = torch.maximum(width, requested)
                    center = (minimum + maximum) * 0.5
                    minimum = torch.where((expanded > width) & ~ignore, center - expanded * 0.5, minimum)
                    width = expanded
                width = torch.where(ignore, torch.full_like(width, 2.0), width)
                scale = 2.0 / width
                offset = torch.where(ignore, -minimum, -1.0 - scale * minimum)
            if scale.shape != (80,) or offset.shape != (80,):
                raise ValueError(f"InternW0 pretrain requires 80D {kind} statistics for {group}")
            passthrough = stats_config.get("passthrough_dims", {}).get(kind, [])
            if isinstance(passthrough, int):
                passthrough = [passthrough]
            scale[passthrough] = 1.0
            offset[passthrough] = 0.0
            self.parameters[kind] = (scale, offset)
            self.post_normalize[kind] = post_normalize.get(kind, {}).get("by_stats_group", {}).get(group, [])

    @staticmethod
    def query_v2(table, step: int, horizon: int) -> dict:
        """LeRobot v2 field-query hook; the image reader owns video decoding."""
        state_rows = np.arange(step, step + horizon + 1)
        action_rows = state_rows[:-1]
        result = {_CONTRACT: table[_CONTRACT].iloc[step]}
        for rows, keys in ((state_rows, (_STATE, _STATE_MASK)), (action_rows, (_ACTION, _ACTION_MASK))):
            pad = torch.from_numpy(rows >= len(table))
            indices = np.minimum(rows, len(table) - 1)
            for key in keys:
                result[key] = torch.from_numpy(np.stack(table[key].iloc[indices].to_numpy()))
                result[f"{key}_is_pad"] = pad
        return result

    @staticmethod
    def delta_timestamps(dataset, info, fps: int) -> dict:
        """LeRobot v3 field-query hook with the extra next-state padding frame."""
        horizon = dataset._action_horizon
        values = {
            key: [i / fps for i in range(length)]
            for keys, length in (((_STATE, _STATE_MASK), horizon + 1), ((_ACTION, _ACTION_MASK), horizon))
            for key in keys
        }
        for key, feature in info["features"].items():
            if feature.get("dtype") in {"video", "image"}:
                values[key] = [offset / fps for offset in dataset._strategy_kwargs["observation_frame_offsets"]]
        return values

    def _normalize(self, value: torch.Tensor, kind: str) -> torch.Tensor:
        scale, offset = self.parameters[kind]
        value = (value * scale + offset).clamp(-5.0, 5.0)
        for rule in self.post_normalize[kind]:
            dims = rule["dims"]
            value[:, dims] = value[:, dims] * float(rule.get("scale", 1.0)) + float(rule.get("offset", 0.0))
        return value

    def __call__(self, sample: dict, horizon: int) -> dict:
        if sample[_CONTRACT] != _CONTRACT_VERSION:
            raise ValueError(f"Unsupported InternW0 canonical contract: {sample[_CONTRACT]!r}")
        state_time_pad = torch.as_tensor(sample[f"{_STATE}_is_pad"], dtype=torch.bool)
        action_time_pad = torch.as_tensor(sample[f"{_ACTION}_is_pad"], dtype=torch.bool) | state_time_pad[1:]
        windows = {}
        for kind, key, mask_key, time_pad in (
            ("action", _ACTION, _ACTION_MASK, action_time_pad),
            ("state", _STATE, _STATE_MASK, state_time_pad),
        ):
            value = torch.as_tensor(sample[key], dtype=torch.float32).clone()
            mask = torch.as_tensor(sample[mask_key], dtype=torch.bool).clone()
            if value.shape != mask.shape or value.shape != (len(time_pad), 80):
                raise ValueError(f"InternW0 {kind} values and masks must have shape [T,80]")
            dim_pad = torch.zeros(80, dtype=torch.bool)
            if kind == "action":
                # EEF action contains XYZ + rotvec; state uses XYZ + rot6d.
                dim_pad[13:16] = True
                dim_pad[53:56] = True
                value[:, dim_pad] = 0.0
            windows[kind] = (value, dim_pad, mask, time_pad)
        return self._normalize_windows(windows, horizon)

    def _normalize_windows(self, windows, horizon):
        result = {}
        for kind, (value, dim_pad, validity, time_pad) in windows.items():
            time_pad = time_pad | ~torch.isfinite(value).all(dim=-1)
            mask = (~time_pad[:, None]) & (~dim_pad[None, :])
            if validity is not None:
                mask &= validity
            value = torch.nan_to_num(value).masked_fill(~mask, 0.0)
            value = self._normalize(value, kind).masked_fill(~mask, 0.0)
            if kind == "action":
                action_mask = mask if validity is not None else torch.ones_like(mask)
                result.update(action=value, action_is_pad=time_pad, action_dim_is_pad=dim_pad, action_mask=action_mask)
            else:
                result.update(
                    proprio=value[:horizon],
                    proprio_dim_is_pad=dim_pad,
                    proprio_is_pad=time_pad[:horizon],
                    state_is_pad=time_pad,
                )
        return result


class ProjectedPretrainFields(CanonicalPretrainFields):
    """Apply a source's slot projection before the shared canonical normalization."""

    def __init__(self, stats_path, group, stats_config, post_normalize, projection, *, retimed=False):
        super().__init__(stats_path, group, stats_config, post_normalize)
        self.projection = PretrainProjection(projection, retimed=retimed)

    def query_v2(self, table, step, horizon):
        return self.projection.query_v2(table, step, horizon)

    def delta_timestamps(self, dataset, info, fps):
        return self.projection.delta_timestamps(dataset, info, fps)

    def __call__(self, sample, horizon):
        state_pad = torch.as_tensor(sample[f"{self.projection.columns[0]}_is_pad"], dtype=torch.bool)
        action_pad = state_pad[:-1] | state_pad[1:]
        windows = {
            kind: (*self.projection.project(sample, kind, horizon), pad)
            for kind, pad in (("action", action_pad), ("state", state_pad))
        }
        return self._normalize_windows(windows, horizon)


class RetimedPretrainFields(ProjectedPretrainFields):
    """Interpolate canonical states and regenerate adjacent EEF control deltas."""

    def __init__(self, *args, factor):
        super().__init__(*args, retimed=True)
        self.factor = factor
        if self.projection.config.get("action_pose_semantics") != "state_delta_common":
            raise ValueError("InternW0 retimed pretrain requires state-derived EEF deltas")

    def _raw_horizon(self, horizon):
        return horizon // self.factor + 1

    def query_v2(self, table, step, horizon):
        return self.projection.query_v2(table, step, self._raw_horizon(horizon))

    def delta_timestamps(self, dataset, info, fps):
        return self.projection.delta_timestamps(dataset, info, fps, horizon=self._raw_horizon(dataset._action_horizon))

    def __call__(self, sample, horizon):
        raw_horizon = self._raw_horizon(horizon)
        raw_pad = torch.as_tensor(sample[f"{self.projection.columns[0]}_is_pad"], dtype=torch.bool)
        source_time = torch.arange(horizon + 1, dtype=torch.float64) / self.factor
        last = int((~raw_pad).sum()) - 1
        state_pad = source_time > last
        time = source_time.clamp(max=last)
        lower = time.floor().long()
        upper = time.ceil().long()
        alpha = (time - lower).float().unsqueeze(-1)
        raw_state, state_dim_pad, state_valid = self.projection.project(sample, "state", raw_horizon)
        if state_valid is None:
            state_valid = (~state_dim_pad).expand_as(raw_state)
        current, future = raw_state[lower], raw_state[upper]
        state = torch.lerp(current, future, alpha)
        state_mask = state_valid[lower] & state_valid[upper]
        for name, component in self.projection.components:
            if name in {"ee", "pose"}:
                start, end = component.get("state_target_slice") or component["target_slice"]
                state[:, start:end] = interpolate_pose(current[:, start:end], future[:, start:end], alpha)

        raw_action, action_dim_pad, action_valid = self.projection.project(sample, "action", raw_horizon)
        if action_valid is None:
            action_valid = (~action_dim_pad).expand_as(raw_action)
        first, second = lower[:-1], lower[1:]
        needs_second = (second != first) & (alpha[1:, 0] > 0)
        action = raw_action[first].clone()
        action_mask = action_valid[first] & torch.where(
            needs_second[:, None], action_valid[second], torch.ones_like(action_valid[second])
        )
        for name, component in self.projection.components:
            if name not in {"ee", "pose", "joint", "gripper"}:
                continue
            state_start, state_end = component.get("state_target_slice") or component["target_slice"]
            action_start, action_end = component.get("action_target_slice") or component["target_slice"]
            current = state[:-1, state_start:state_end]
            future = state[1:, state_start:state_end]
            action[:, action_start:action_end] = (
                pose_delta(rot6d_to_pose(current), rot6d_to_pose(future)) if name in {"ee", "pose"} else future
            )
            both_valid = state_mask[:-1, state_start:state_end].all(dim=-1) & state_mask[1:, state_start:state_end].all(
                dim=-1
            )
            action_mask[:, action_start:action_end] &= both_valid[:, None]
        windows = {
            "action": (action, action_dim_pad, action_mask, state_pad[:-1] | state_pad[1:]),
            "state": (state, state_dim_pad, state_mask, state_pad),
        }
        return self._normalize_windows(windows, horizon)


class InternW0PretrainTransform(InternW0KeyMappingTransform):
    """Reuse the native video, text and VLM transform with canonical windows."""

    def __init__(self, model_cfg, data_cfg, fields, source):
        super().__init__(model_cfg, data_cfg, defer_vlm_online_encoding=True)
        self.fields = fields
        self.source = source
        encoder = model_cfg.action_vlm_encoder
        self.vlm_canvas = math.isqrt(encoder.max_pixels if encoder is not None else 65536)

    def _action(self, data):
        return {key: data[key] for key in ("action", "action_is_pad", "action_dim_is_pad", "action_mask")}

    def _proprio(self, data):
        return {key: data[key] for key in ("proprio", "proprio_dim_is_pad")}

    def _prompt(self, data):
        return self.source.prompt_template.format(task=data["task"])

    def _current_views(self, data):
        views = []
        for key in self.data_cfg.camera_keys:
            frame = data[key][2].clamp(0.0, 1.0)
            height, width = frame.shape[-2:]
            scale = min(self.vlm_canvas / height, self.vlm_canvas / width)
            size = (max(1, round(height * scale)), max(1, round(width * scale)))
            if size != (height, width):
                frame = F.interpolate(frame.unsqueeze(0), size=size, mode="bilinear", align_corners=False).squeeze(0)
            pad_h, pad_w = self.vlm_canvas - size[0], self.vlm_canvas - size[1]
            views.append(F.pad(frame, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)))
        return torch.stack(views).mul(255.0).round().to(torch.uint8)

    def apply(self, data):
        data = dict(data)
        data.update(self.fields(data, self.action_horizon))
        image_pad = data.get("image_is_pad")
        if image_pad is None:
            image_pad = data[f"{self.data_cfg.camera_keys[0]}_is_pad"]
        data["image_is_pad"] = torch.cat(
            (
                torch.as_tensor(image_pad[:2], dtype=torch.bool),
                data["state_is_pad"][:: self.geometry.action_video_freq_ratio],
            )
        )
        if self.vlm_width is not None:
            data["vlm_current_images"] = self._current_views(data)
            data["vlm_current_view_names"] = "|".join(self.source.camera_keys)
            data["vlm_current_view_is_pad"] = torch.zeros(len(self.source.camera_keys), dtype=torch.bool)
        output = super().apply(data)
        output["proprio_is_pad"] = data["proprio_is_pad"]
        output["dataset_name"] = self.source.name
        output["stats_group"] = self.source.stats_group
        return output
