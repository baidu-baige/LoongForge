# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Data-driven projection from source fields into canonical 80D windows."""

from __future__ import annotations

import numpy as np
import torch

from .pretrain_pose import format_pose, pose_delta, quat_to_rotvec, rotvec_pose, rpy_to_rotvec, transform_pose


class PretrainProjection:
    """Resolve slot assignments once, then project each source window."""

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
