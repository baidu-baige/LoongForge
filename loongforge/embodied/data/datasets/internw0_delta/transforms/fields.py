# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Field normalization, posttraining queries and canonical 80D state/action mapping."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from loongforge.embodied.data.datasets.transforms.utils.normalizer import Normalizer

__all__ = [
    "BIMANUAL_JOINT_SLICES",
    "InternW0FieldNormalizer",
    "InternW0PosttrainFields",
    "LiberoStateActionQuery",
    "as_tensor",
    "build_field_normalizers",
    "build_normalizer",
    "encode_action_fields",
    "encode_proprio_fields",
]

BIMANUAL_JOINT_SLICES = ((0, 6, 0, 6), (6, 7, 16, 17), (7, 13, 40, 46), (13, 14, 56, 57))
_EBENCH_JOINT_SLICES = ((0, 6, 0, 6), (6, 12, 40, 46))
_GRIPPER_SLICES = ((0, 1, 16, 17), (1, 2, 56, 57))
_BASE_SLICES = ((0, 3, 77, 80),)

_ACTION_EE_START = 47
_ACTION_EE_END = 53
_GRIPPER_START = 56
_GRIPPER_END = 57
_STATE_JOINT_START = 40
_STATE_JOINT_END = 47
_STATE_EE_START = 47
_STATE_EE_POSITION_END = 50
_STATE_EE_ROTATION_END = 56


class InternW0FieldNormalizer:
    """Normalize semantic fields before scattering, matching SingleFieldLinearNormalizer."""

    def __init__(self, stats: Mapping, mode: str, *, passthrough: tuple[int, ...] = ()):
        aliases = {"min_max": "min/max", "q99": "q01/q99", "mean_std": "z-score"}
        mode = aliases.get(mode, mode)
        values = {}
        for key in ("min", "max", "q01", "q99", "mean", "std"):
            value = stats.get(key, stats.get(f"global_{key}"))
            if value is not None:
                values[key] = torch.as_tensor(value, dtype=torch.float32).clone()
        if mode == "z-score":
            scale = 1.0 / (values["std"] + 1e-8)
            offset = -values["mean"] / (values["std"] + 1e-8)
        else:
            if mode not in {"min/max", "q01/q99"}:
                raise ValueError(f"Unsupported InternW0 field normalization mode: {mode}")
            low, high = ("min", "max") if mode == "min/max" else ("q01", "q99")
            minimum, maximum = values[low], values[high]
            span = maximum - minimum
            ignore = span < 1e-4
            span = span.clone()
            span[ignore] = 2.0
            scale = 2.0 / span
            offset = -1.0 - scale * minimum
            offset[ignore] = -minimum[ignore]
        if scale.ndim != 1 or offset.shape != scale.shape:
            raise ValueError("InternW0 field stats must be 1D global statistics")
        if passthrough:
            if min(passthrough) < 0 or max(passthrough) >= scale.numel():
                raise ValueError("InternW0 field passthrough dimensions exceed stats width")
            scale[list(passthrough)] = 1.0
            offset[list(passthrough)] = 0.0
        self.scale, self.offset = scale, offset

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != self.scale.numel():
            raise ValueError(
                f"InternW0 semantic field width {value.shape[-1]} does not match stats width {self.scale.numel()}"
            )
        return (value * self.scale.to(value) + self.offset.to(value)).clamp(-5.0, 5.0)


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
    """Query and normalize bimanual posttraining fields before video/text processing."""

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


def as_tensor(value: Any, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(dtype=dtype)
    return torch.as_tensor(value, dtype=dtype)


def _cache_stats_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return value


def _normalizer_from_stats(
    raw_stats: dict[str, Any] | None,
    mode: str,
) -> Normalizer | None:
    if not raw_stats or mode == "identity":
        return None
    stats = {key: _cache_stats_value(value) for key, value in raw_stats.items()}
    for key in ("q01", "q99", "min", "max", "mean", "std"):
        stats.setdefault(key, stats.get(f"global_{key}"))
    stats = {key: value for key, value in stats.items() if value is not None}
    mode = {"min/max": "min_max", "q01/q99": "q99", "z-score": "mean_std"}.get(mode, mode)
    return Normalizer(mode=mode, statistics=stats)


def _normalizer_width(normalizer: Normalizer | None) -> int | None:
    if normalizer is None:
        return None
    for key in ("q01", "q99", "min", "max", "mean", "std"):
        value = normalizer.statistics.get(key)
        if isinstance(value, torch.Tensor):
            return int(value.numel())
    return None


def _axis_angle_to_rotation_6d(axis_angle: torch.Tensor) -> torch.Tensor:
    """Use the community quaternion operation order, then take two columns."""
    if axis_angle.shape[-1] != 3:
        raise ValueError("InternW0 axis-angle values must have width 3")
    angles = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
    half = angles * 0.5
    small = angles.abs() < 1e-6
    ratio = torch.empty_like(angles)
    ratio[~small] = torch.sin(half[~small]) / angles[~small]
    ratio[small] = 0.5 - (angles[small] * angles[small]) / 48
    quaternion = torch.cat((torch.cos(half), axis_angle * ratio), dim=-1)
    r, i, j, k = quaternion.unbind(-1)
    scale = 2.0 / (quaternion * quaternion).sum(-1)
    # Column-first [R00,R10,R20,R01,R11,R21], with the source's arithmetic.
    return torch.stack(
        (
            1 - scale * (j * j + k * k),
            scale * (i * j + k * r),
            scale * (i * k - j * r),
            scale * (i * j - k * r),
            1 - scale * (i * i + k * k),
            scale * (j * k + i * r),
        ),
        dim=-1,
    )


def _scatter_canonical(
    value: torch.Tensor,
    width: int,
    assignments: tuple[tuple[int, int, int, int], ...],
    *,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter semantic source slices into the canonical robot canvas."""
    if width < 0:
        raise ValueError(f"{name} canonical width must be non-negative")
    output = value.new_zeros((*value.shape[:-1], width))
    dim_is_pad = torch.ones(width, dtype=torch.bool, device=value.device)
    used = torch.zeros(width, dtype=torch.bool, device=value.device)
    for source_start, source_end, target_start, target_end in assignments:
        if source_start < 0 or source_end <= source_start:
            raise ValueError(f"{name} has an invalid source slice")
        if target_start < 0 or target_end <= target_start:
            raise ValueError(f"{name} has an invalid target slice")
        if source_end > value.shape[-1]:
            raise ValueError(
                f"{name} source slice [{source_start}, {source_end}) exceeds input width {value.shape[-1]}"
            )
        if target_end > width:
            raise ValueError(f"{name} target slice [{target_start}, {target_end}) exceeds canonical width {width}")
        if source_end - source_start != target_end - target_start:
            raise ValueError(f"{name} source and target slices have different widths")
        if bool(used[target_start:target_end].any().item()):
            raise ValueError(f"{name} target slices overlap")
        output[..., target_start:target_end] = value[..., source_start:source_end]
        dim_is_pad[target_start:target_end] = False
        used[target_start:target_end] = True
    return output, dim_is_pad


def _canonical_action(
    value: torch.Tensor,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if value.shape[-1] == width:
        return value.clone(), torch.zeros(
            width,
            dtype=torch.bool,
            device=value.device,
        )
    if value.shape[-1] == 14:
        return _scatter_canonical(value, width, BIMANUAL_JOINT_SLICES, name="InternW0 bimanual action")
    if value.shape[-1] != 7:
        raise ValueError(
            "InternW0 action must be canonical 80D, bimanual 14D or LIBERO 7D "
            f"(position[3] + axis_angle[3] + gripper[1]), got width {value.shape[-1]}"
        )
    return _scatter_canonical(
        value,
        width,
        (
            (0, 6, _ACTION_EE_START, _ACTION_EE_END),
            (6, 7, _GRIPPER_START, _GRIPPER_END),
        ),
        name="InternW0 action",
    )


def _canonical_proprio(
    value: torch.Tensor,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if value.shape[-1] == width:
        return value.clone(), torch.zeros(
            width,
            dtype=torch.bool,
            device=value.device,
        )
    if value.shape[-1] == 14:
        return _scatter_canonical(value, width, BIMANUAL_JOINT_SLICES, name="InternW0 bimanual proprio")
    if value.shape[-1] == 7:
        return _scatter_canonical(
            value,
            width,
            ((0, 7, _STATE_JOINT_START, _STATE_JOINT_END),),
            name="InternW0 joint proprio",
        )
    if value.shape[-1] != 8:
        raise ValueError(
            "InternW0 proprio must be canonical 80D, LIBERO joint 7D, or "
            f"LIBERO EE/gripper 8D, got width {value.shape[-1]}"
        )
    converted = torch.cat(
        (
            value[..., :3],
            _axis_angle_to_rotation_6d(value[..., 3:6]),
            0.5 * (value[..., 6:7] - value[..., 7:8]),
        ),
        dim=-1,
    )
    return _scatter_canonical(
        converted,
        width,
        (
            (0, 3, _STATE_EE_START, _STATE_EE_POSITION_END),
            (3, 9, _STATE_EE_POSITION_END, _STATE_EE_ROTATION_END),
            (9, 10, _GRIPPER_START, _GRIPPER_END),
        ),
        name="InternW0 LIBERO proprio",
    )


def _map_and_normalise(
    value: torch.Tensor,
    normalizer: Normalizer | None,
    width: int,
    mapper,
    *,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply legacy raw stats or the community canonical stats contract."""
    raw_width = int(value.shape[-1])
    stats_width = _normalizer_width(normalizer)
    if stats_width is not None and stats_width not in {raw_width, width}:
        raise ValueError(
            f"{name} normalization statistics width {stats_width} does not match "
            f"raw width {raw_width} or canonical width {width}"
        )
    if normalizer is not None and stats_width == raw_width and raw_width != width:
        # Older local stats were computed before semantic scattering existed.
        value = normalizer.forward(value)
    value, dim_is_pad = mapper(value, width)
    if normalizer is not None and stats_width == width:
        value = normalizer.forward(value)
    value.masked_fill_(dim_is_pad, 0.0)
    return value, dim_is_pad


def build_field_normalizers(
    norm_stats: Mapping[str, Any],
    *,
    normalization_mode: str,
    action_dim: int,
) -> dict[str, InternW0FieldNormalizer]:
    """Build per-field normalizers for semantic action/state components."""
    if normalization_mode == "identity":
        return {}
    result = {}
    for kind, names in (("action", ("default",)), ("state", ("default", "joint", "ee", "gripper"))):
        section = norm_stats.get(kind, {})
        if not isinstance(section, Mapping):
            continue
        for name in names:
            stats = section.get(name)
            if isinstance(stats, Mapping):
                normalizer = InternW0FieldNormalizer(
                    stats,
                    normalization_mode,
                    passthrough=tuple(range(3, 9)) if name == "ee" else (),
                )
                if name == "default" and normalizer.scale.numel() == action_dim:
                    continue  # Full canonical stats retain the existing path.
                result[f"{kind}.{name}"] = normalizer
    return result


def build_normalizer(
    norm_stats: Mapping[str, Any],
    *,
    key: str,
    normalization_mode: str,
) -> Normalizer | None:
    """Build a flat Normalizer when stats are not nested by semantic field."""
    section = norm_stats.get(key, norm_stats.get("state" if key == "observation.state" else key))
    if isinstance(section, Mapping):
        section = section.get("default", section)
        # Nested semantic stats are owned by the field normalizers.
        if any(isinstance(value, Mapping) for value in section.values()):
            return None
    return _normalizer_from_stats(section, normalization_mode)


def encode_action_fields(
    data: Mapping[str, Any],
    *,
    data_cfg: Any,
    action_horizon: int,
    action_dim: int,
    field_normalizers: Mapping[str, InternW0FieldNormalizer],
    action_normalizer: Normalizer | None,
) -> dict[str, torch.Tensor]:
    """Normalize, scatter and pad one sample's action sequence and masks."""
    if data.get("action") is None:
        raise ValueError("InternW0 sample is missing action")
    action = as_tensor(data["action"])
    if action.ndim == 1:
        action = action.unsqueeze(0)
    if action.ndim != 2:
        raise ValueError(f"InternW0 action must have shape [T,D], got {tuple(action.shape)}")
    source_pad = data.get("action_is_pad")
    if source_pad is None:
        source_pad = torch.zeros(action.shape[0], dtype=torch.bool)
    else:
        source_pad = as_tensor(source_pad, dtype=torch.bool).reshape(-1)
        if source_pad.numel() != action.shape[0]:
            raise ValueError(
                "InternW0 action_is_pad must have one value per action row, "
                f"got {source_pad.numel()} for {action.shape[0]} rows"
            )
    libero = data_cfg.native_posttrain_recipe == "libero"
    if libero and source_pad.any():
        action = action.clone()
        if action.shape[-1] == 7:
            action[source_pad, :6] = 0.0
        elif action.shape[-1] == action_dim:
            action[source_pad, 47:53] = 0.0
    field_norm = field_normalizers.get("action.default")
    if field_norm is not None:
        if action.shape[-1] == action_dim:
            if field_norm.scale.numel() == 14:
                action = torch.cat(
                    (action[..., :6], action[..., 16:17], action[..., 40:46], action[..., 56:57]),
                    dim=-1,
                )
            else:
                action = torch.cat((action[..., 47:53], action[..., 56:57]), dim=-1)
        action, dim_pad = _canonical_action(field_norm.forward(action), action_dim)
    else:
        action, dim_pad = _map_and_normalise(
            action,
            action_normalizer,
            action_dim,
            _canonical_action,
            name="InternW0 action",
        )
    explicit_dim_pad = data.get("action_dim_is_pad")
    if explicit_dim_pad is not None:
        explicit_dim_pad = as_tensor(explicit_dim_pad, dtype=torch.bool)
        if explicit_dim_pad.shape != dim_pad.shape:
            raise ValueError("InternW0 action_dim_is_pad must match canonical action width")
        dim_pad = dim_pad | explicit_dim_pad
    source_cell_mask = data.get("action_mask")
    if source_cell_mask is not None:
        source_cell_mask = as_tensor(source_cell_mask, dtype=torch.bool)
        if source_cell_mask.shape != action.shape:
            raise ValueError("InternW0 action_mask must match canonical action shape")
    if source_pad.numel() > action_horizon:
        action = action[:action_horizon]
        source_pad = source_pad[:action_horizon]
    elif source_pad.numel() < action_horizon:
        missing = action_horizon - source_pad.numel()
        if data_cfg.action_padding_strategy == "repeat_last" and action.shape[0] > 0:
            fill = action[-1:].expand(missing, -1)
        else:
            fill = action.new_zeros((missing, action.shape[1]))
        action = torch.cat((action, fill), dim=0)
        source_pad = torch.cat(
            (source_pad, torch.ones(missing, dtype=torch.bool)),
            dim=0,
        )
    action_mask = (~source_pad[:, None]) & (~dim_pad[None, :])
    if source_cell_mask is not None:
        source_cell_mask = source_cell_mask[:action_horizon]
        if source_cell_mask.shape[0] < action_horizon:
            source_cell_mask = F.pad(source_cell_mask, (0, 0, 0, action_horizon - source_cell_mask.shape[0]))
        action_mask &= source_cell_mask
    if libero:
        # Delta components are padded before normalization; absolute
        # gripper targets retain their last value. The loss uses time_pad.
        action = action.masked_fill(dim_pad, 0.0)
        if source_cell_mask is not None:
            action = action.masked_fill(~source_cell_mask, 0.0)
    else:
        action = action.masked_fill(~action_mask, 0.0)
    return {
        "action": action,
        "action_is_pad": source_pad,
        "action_dim_is_pad": dim_pad,
        "action_mask": action_mask,
    }


def encode_proprio_fields(
    data: Mapping[str, Any],
    *,
    data_cfg: Any,
    proprio_dim: int,
    field_normalizers: Mapping[str, InternW0FieldNormalizer],
    proprio_normalizer: Normalizer | None,
) -> dict[str, torch.Tensor]:
    """Normalize and scatter one sample's proprioception fields into canonical width."""
    preserve_window = data_cfg.native_posttrain_recipe == "libero"

    def current(value, name):
        value = as_tensor(value)
        if value.ndim == 2 and not preserve_window:
            value = value[0]
        if value.ndim not in ((1, 2) if preserve_window else (1,)):
            raise ValueError(f"InternW0 {name} must have shape [D] or [T,D] for LIBERO")
        return value

    raw = data.get("observation.state", data.get("proprio"))
    raw = current(raw, "proprio") if raw is not None else None
    parts = {}
    nested = data.get("state", {})
    for name, key in (("joint", "joint_state"), ("ee", "ee_state"), ("gripper", "gripper_state")):
        value = data.get(f"observation.states.{key}", data.get(f"state.{name}"))
        if value is None and isinstance(nested, Mapping):
            value = nested.get(name)
        if value is not None:
            parts[name] = current(value, name)
    if raw is not None and raw.shape[-1] == 14:
        if data_cfg.require_libero_state_fields:
            raise ValueError("InternW0 LIBERO requires its raw joint/EE/gripper fields")
        normalizer = field_normalizers.get("state.default")
        if normalizer is not None:
            value, pad = _canonical_proprio(normalizer.forward(raw), proprio_dim)
        else:
            value, pad = _map_and_normalise(
                raw, proprio_normalizer, proprio_dim, _canonical_proprio, name="InternW0 bimanual proprio"
            )
        return {"proprio": value, "proprio_dim_is_pad": pad}
    state_field_stats = any(key.startswith("state.") and key != "state.default" for key in field_normalizers)
    if raw is not None:
        if raw.shape[-1] == proprio_dim:
            if not parts and not state_field_stats:
                value, pad = _map_and_normalise(
                    raw,
                    proprio_normalizer,
                    proprio_dim,
                    _canonical_proprio,
                    name="InternW0 proprio",
                )
                return {"proprio": value, "proprio_dim_is_pad": pad}
            parts.setdefault("joint", raw[..., 40:47])
            parts.setdefault("ee", raw[..., 47:56])
            parts.setdefault("gripper", raw[..., 56:57])
        elif raw.shape[-1] == 7:
            parts.setdefault("joint", raw)
        elif raw.shape[-1] == 8:
            parts.setdefault("ee", raw[..., :6])
            parts.setdefault("gripper", raw[..., 6:8])
        else:
            raise ValueError("InternW0 proprio must be canonical 80D, joint 7D or EE/gripper 8D")
    if not parts:
        raise ValueError("InternW0 sample is missing observation.state/proprio or LIBERO state fields")
    if data_cfg.require_libero_state_fields:
        missing = sorted({"joint", "ee", "gripper"} - parts.keys())
        if missing:
            raise ValueError(f"InternW0 LIBERO requires joint/EE/gripper state fields; missing {missing}")
    first = next(iter(parts.values()))
    output = first.new_zeros((*first.shape[:-1], proprio_dim))
    pad = torch.ones(proprio_dim, dtype=torch.bool, device=output.device)
    for name, start, end in (("joint", 40, 47), ("ee", 47, 56), ("gripper", 56, 57)):
        value = parts.get(name)
        if value is None:
            continue
        if name == "ee" and value.shape[-1] == 6:
            value = torch.cat((value[..., :3], _axis_angle_to_rotation_6d(value[..., 3:6])), dim=-1)
        elif name == "gripper" and value.shape[-1] == 2:
            value = 0.5 * (value[..., :1] - value[..., 1:2])
        if value.shape[-1] != end - start or end > proprio_dim:
            raise ValueError(f"InternW0 {name} state has incompatible semantic/canonical width")
        norm = field_normalizers.get(f"state.{name}")
        if norm is not None:
            value = norm.forward(value)
        elif state_field_stats and data_cfg.normalization_mode != "identity":
            raise ValueError(f"InternW0 field stats are missing state.{name}")
        output[..., start:end] = value
        pad[start:end] = False
    if not state_field_stats and proprio_normalizer is not None:
        stats_width = _normalizer_width(proprio_normalizer)
        if stats_width == proprio_dim:
            rotation = output[..., 50:56].clone()
            output = proprio_normalizer.forward(output)
            if "ee" in parts:
                output[..., 50:56] = rotation
        elif stats_width == 7 and set(parts) == {"joint"}:
            output[..., 40:47] = proprio_normalizer.forward(output[..., 40:47])
        else:
            raise ValueError(
                "InternW0 transformed EE/gripper normalization requires semantic field stats, not raw 8D stats"
            )
    output.masked_fill_(pad, 0.0)
    return {"proprio": output, "proprio_dim_is_pad": pad}
