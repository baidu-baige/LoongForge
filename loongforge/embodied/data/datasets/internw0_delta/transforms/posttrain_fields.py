# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Native canonical state/action fields for the bimanual posttraining datasets."""

import json
from pathlib import Path

import numpy as np
import torch

from .normalization import InternW0FieldNormalizer


BIMANUAL_JOINT_SLICES = ((0, 6, 0, 6), (6, 7, 16, 17), (7, 13, 40, 46), (13, 14, 56, 57))
_EBENCH_JOINT_SLICES = ((0, 6, 0, 6), (6, 12, 40, 46))
_GRIPPER_SLICES = ((0, 1, 16, 17), (1, 2, 56, 57))
_BASE_SLICES = ((0, 3, 77, 80),)


class LiberoStateActionQuery:
    """Query the complete raw LIBERO state window for native normalization."""

    def __call__(self, table, step, horizon):
        raw_rows = np.arange(step, step + horizon)
        rows = np.minimum(raw_rows, len(table) - 1)
        padding = torch.from_numpy(raw_rows >= len(table))
        keys = (
            "action",
            "observation.state",
            "observation.states.joint_state",
            "observation.states.ee_state",
            "observation.states.gripper_state",
        )
        sample = {
            key: torch.from_numpy(np.stack(table[key].iloc[rows].to_numpy()).astype(np.float32))
            for key in keys
            if key in table.columns
        }
        sample.update(action_is_pad=padding, proprio_is_pad=padding)
        return sample


def _pose_from_wxyz(poses, *, state):
    """Convert dual-arm native WXYZ poses without changing their reference frame."""
    poses = poses.reshape(*poses.shape[:-1], 2, 7)
    quat = poses[..., 3:]
    quat = torch.where(quat[..., :1] < 0, -quat, quat)
    if state:
        r, i, j, k = torch.unbind(quat, -1)
        two_s = 2.0 / (quat * quat).sum(-1)
        rotation = torch.stack(
            (
                1 - two_s * (j * j + k * k),
                two_s * (i * j + k * r),
                two_s * (i * k - j * r),
                two_s * (i * j - k * r),
                1 - two_s * (i * i + k * k),
                two_s * (j * k + i * r),
            ),
            dim=-1,
        )
    else:
        half = torch.atan2(torch.norm(quat[..., 1:], p=2, dim=-1, keepdim=True), quat[..., :1])
        angle = 2 * half
        small = angle.abs() < 1e-6
        scale = torch.empty_like(angle)
        scale[~small] = torch.sin(half[~small]) / angle[~small]
        scale[small] = 0.5 - angle[small].square() / 48
        rotation = quat[..., 1:] / scale
    return torch.cat((poses[..., :3], rotation), dim=-1).flatten(-2)


class InternW0PosttrainFields:
    """Query and normalize fields once, before native video/text processing."""

    def __init__(self, recipe, stats_path):
        self.recipe = recipe
        self.uses_ee = recipe == "ebench_joint_ee"
        self.is_ebench = recipe.startswith("ebench")
        stats = json.loads(Path(stats_path).expanduser().read_text())
        names = (
            ("joints", "gripper", "base", "ee")
            if self.uses_ee
            else (("joints", "gripper", "base") if self.is_ebench else ("default",))
        )
        self.normalizers = {}
        for kind in ("action", "state"):
            for name in names:
                passthrough = (3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17) if name == "ee" and kind == "state" else ()
                self.normalizers[kind, name] = InternW0FieldNormalizer(
                    stats[kind][name],
                    "min/max" if name == "ee" else "z-score",
                    passthrough=passthrough,
                )

    def _fields(self, table, kind, rows, time_pad):
        def values(key):
            return torch.from_numpy(np.stack(table[key].iloc[rows].to_numpy()).astype(np.float32))

        if not self.is_ebench:
            key = "action" if kind == "action" else "observation.state"
            return (("default", values(key), BIMANUAL_JOINT_SLICES),)

        prefix = "action" if kind == "action" else "state"
        fields = [("joints", values(f"{prefix}.joints"), _EBENCH_JOINT_SLICES)]
        gripper = values(f"{prefix}.gripper").reshape(-1, 2, 2).sum(-1)
        fields.append(("gripper", gripper, _GRIPPER_SLICES))
        base = values("action.base_delta" if kind == "action" else "state.base")
        if kind == "action":
            base[time_pad] = 0
        fields.append(("base", base, _BASE_SLICES))
        if self.uses_ee:
            ee = _pose_from_wxyz(
                values("action.ee_pose_delta" if kind == "action" else "state.ee_pose"), state=kind == "state"
            )
            if kind == "action":
                ee[time_pad] = 0
            width = 6 if kind == "action" else 9
            fields.append(("ee", ee, ((0, width, 7, 7 + width), (width, 2 * width, 47, 47 + width))))
        return fields

    def __call__(self, table, step, horizon):
        raw_rows = np.arange(step, step + horizon)
        rows = np.minimum(raw_rows, len(table) - 1)
        time_pad = torch.from_numpy(raw_rows >= len(table))
        result = {"action_is_pad": time_pad}
        for kind, output in (("action", "action"), ("state", "proprio")):
            values = torch.zeros(horizon, 80)
            dim_pad = torch.ones(80, dtype=torch.bool)
            for name, field, slices in self._fields(table, kind, rows, time_pad):
                normalized = self.normalizers[kind, name].forward(field)
                for start, end, target_start, target_end in slices:
                    values[:, target_start:target_end] = normalized[:, start:end]
                    dim_pad[target_start:target_end] = False
            result[output] = values
            result[f"{output}_dim_is_pad"] = dim_pad
        return result
