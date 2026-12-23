# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LingBot-VA's batch sources and action mask.

LingBot-VA trains on pre-encoded latents: the video stream reads ``latents``
instead of VAE-encoding pixels, and the action stream reads the dataset's
``actions``. Both keep the dataset dtype, so noising runs in the data's
precision as upstream does. ``actions_mask`` zeroes padded action values
before noising and excludes them from the action loss.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from ...spec.batch_inputs import BatchInputs, DeclaresBatchInputs
from ...streams.sources import SampleTensor

__all__ = ["ACTION_LOSS_MASK", "ACTION_MASK_KEY", "ACTION_SOURCE", "ACTION_VALUE_MASK", "VIDEO_SOURCE"]

ACTION_MASK_KEY = "actions_mask"
"""Batch key of the bool action mask, shaped like the action tensor (True counts)."""


def _action_valid(batch: Mapping[str, Any], raw: Tensor) -> Tensor | None:
    mask = batch.get(ACTION_MASK_KEY)
    if mask is None:
        return None
    if tuple(mask.shape) != tuple(raw.shape):
        raise ValueError(f"{ACTION_MASK_KEY} must match the action tensor {tuple(raw.shape)}, got {tuple(mask.shape)}")
    return mask.to(device=raw.device, dtype=torch.bool)


@dataclass(frozen=True)
class _ActionLossMask:
    """Element loss mask of the action stream, read from ``ACTION_MASK_KEY``."""

    @property
    def batch_keys(self) -> tuple[str, ...]:
        return (ACTION_MASK_KEY,)

    def valid(self, batch: Mapping[str, Any], raw: Tensor, *, stream: str,
              temporal_stride: int = 1) -> Tensor | None:
        return _action_valid(batch, raw)


@dataclass(frozen=True)
class _ActionValueMask(DeclaresBatchInputs):
    """Action value mask applied before noising, read from ``ACTION_MASK_KEY``."""

    @property
    def batch_inputs(self) -> BatchInputs:
        return ((ACTION_MASK_KEY, torch.bool),)

    def __call__(self, batch: Mapping[str, Any], raw: Tensor) -> Tensor | None:
        return _action_valid(batch, raw)


ACTION_VALUE_MASK = _ActionValueMask()
ACTION_LOSS_MASK = _ActionLossMask()
VIDEO_SOURCE = SampleTensor("latents", cast=False)
ACTION_SOURCE = SampleTensor("actions", cast=False)
