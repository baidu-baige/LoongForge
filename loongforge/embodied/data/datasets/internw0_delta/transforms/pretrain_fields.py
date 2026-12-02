# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Canonical state/action windows for processed InternW0 pretraining sources."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .pretrain_projection import PretrainProjection
from .pretrain_pose import interpolate_pose, pose_delta, rot6d_to_pose


_STATE = "derived.state80"
_ACTION = "derived.action80"
_STATE_MASK = "derived.state_mask80"
_ACTION_MASK = "derived.action_mask80"
_CONTRACT = "derived.contract"
_CONTRACT_VERSION = "internw0.pose80.v1"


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
