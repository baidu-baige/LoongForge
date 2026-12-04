# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Batch mask helpers for the InternW0-Delta training inputs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor


def read_batch_mask(batch: Mapping[str, Any], key: str, shape: tuple[int, ...],
                    like: Tensor) -> Tensor | None:
    """Read an optional mask and validate its shape before device transfer."""
    value = batch.get(key)
    if value is None:
        return None
    if not isinstance(value, Tensor) or tuple(value.shape) != shape:
        raise ValueError(f"{key} must have shape {shape}, got {getattr(value, 'shape', None)}")
    return value.to(device=like.device, dtype=torch.bool)


def action_valid_mask(batch: Mapping[str, Any], action: Tensor) -> Tensor:
    """Combine time padding, dimension padding and explicitly valid action cells."""
    if action.ndim != 3:
        raise ValueError("action must have shape [B,T,D]")
    valid = torch.ones_like(action, dtype=torch.bool)
    cell = read_batch_mask(batch, "action_mask", tuple(action.shape), action)
    time_pad = read_batch_mask(batch, "action_is_pad", tuple(action.shape[:2]), action)
    dim_pad = read_batch_mask(batch, "action_dim_is_pad", (action.shape[0], action.shape[2]), action)
    if cell is not None:
        valid &= cell
    if time_pad is not None:
        valid &= ~time_pad.unsqueeze(-1)
    if dim_pad is not None:
        valid &= ~dim_pad.unsqueeze(1)
    return valid
