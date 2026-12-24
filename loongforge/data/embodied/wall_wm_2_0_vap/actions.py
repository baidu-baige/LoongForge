# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Physical two-arm targets, chunk coordinates and published q001 statistics."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor

from ..transforms.utils.action_transform import rotation_6d_to_matrix

__all__ = ["load_action_stats", "prepare_actions", "validate_action_keys"]

_EE20_KEY_DIMS = (3, 6, 1) * 2


def _keys(source: str, *, relative: bool = True) -> tuple[str, ...]:
    suffix = "_relative" if relative else ""
    return tuple(f"{source}_{side}_{field}" for side in ("left", "right")
                 for field in ("ee_cartesian_pos" + suffix, "ee_rotation_6D" + suffix, "gripper"))


def validate_action_keys(params: dict) -> None:
    """Pair each EE20 target with the state of the same side and physical type."""
    if tuple(params["predict_action_keys"]) not in (_keys("master"), _keys("follow")):
        raise ValueError("Expected the VAP EE20 prediction key order")
    if tuple(params["obs_action_keys"]) not in (_keys("state", relative=False), _keys("follow", relative=False)):
        raise ValueError("Expected the VAP EE20 observation key order")
    for name in ("predict_action_keys", "obs_action_keys"):
        keys = params[name]
        if isinstance(keys, dict) and tuple(keys.values()) != _EE20_KEY_DIMS:
            raise ValueError("Expected EE20 key dimensions (3, 6, 1) per arm")


def _stat_vector(row, field):
    keys = _keys("master") if _keys("master")[0] in row else _keys("follow")
    values = [torch.tensor(row[key][field], dtype=torch.float32).flatten() for key in keys]
    if tuple(len(v) for v in values) != _EE20_KEY_DIMS:
        raise ValueError("Expected EE20 statistics for two arms")
    return torch.cat(values)


def load_action_stats(path: Path) -> dict[str, tuple[Tensor, Tensor]]:
    """Read the public action stats or the equivalent model-side normalizer."""
    if path.suffix == ".json":
        stats = json.loads(path.read_text())
        vectors = {name: (_stat_vector(row, "q001"), _stat_vector(row, "delta_001"))
                   for name, row in stats.items()}
    else:
        state = torch.load(path, weights_only=True, map_location="cpu")
        if not isinstance(state, dict) or not all(isinstance(key, str) for key in state):
            raise ValueError(f"Expected a dictionary of action statistics with string keys in {path}")
        vectors = {}
        for key, low in state.items():
            if not key.startswith("min."):
                continue
            name = key[4:]
            delta = state.get(f"delta.{name}")
            if not name or not isinstance(low, Tensor) or not isinstance(delta, Tensor):
                raise ValueError(f"Expected min.{name} and delta.{name} tensors in {path}")
            vectors[name] = (low.float(), delta.float())
    if not vectors:
        raise ValueError(f"No action statistics in {path}")
    for name, (low, delta) in vectors.items():
        if any(v.shape != (20,) or not v.isfinite().all() for v in (low, delta)) or (delta <= 0).any():
            raise ValueError(f"Invalid EE20 normalization vectors for {name!r}")
    return vectors


def _rebase_ee20_actions(target: Tensor, anchor: Tensor) -> Tensor:
    """Compose row-major rotations against the anchor and preserve absolute grippers."""
    pose = target.unflatten(-1, (2, 10))
    base = anchor.unflatten(-1, (2, 10))
    target_rotation = rotation_6d_to_matrix(pose[..., 3:9], vectors="rows")
    anchor_rotation = rotation_6d_to_matrix(base[..., 3:9], vectors="rows")
    rotation = target_rotation @ anchor_rotation.transpose(-1, -2)
    return torch.cat((pose[..., :3] - base[..., :3], rotation[..., :2, :].flatten(-2), pose[..., 9:]), -1).flatten(-2)


def prepare_actions(action: Tensor, dof: Tensor, stats: dict, name: str) -> Tensor:
    """Rebase in physical space exactly once, before clipping can discard boundary information."""
    if action.ndim != 2 or action.shape[1] != 20 or action.shape != dof.shape or action.shape[0] % 2:
        raise ValueError("Expected paired action and DOF arrays [2 * chunk, 20]")
    action = action.float()
    steps = len(action) // 2
    action = torch.cat((action[:steps], _rebase_ee20_actions(action[steps:], action[steps - 1])))
    if not torch.isfinite(action[dof]).all():
        raise ValueError("Nonfinite action in an active dimension")
    if name not in stats:
        raise ValueError(f"No action statistics for {name!r}")
    low, delta = stats[name]
    action = ((action - low) / delta * 2 - 1).clamp(-1, 1)
    return action.masked_fill(~dof, 0)
