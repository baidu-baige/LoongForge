# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LingBot-VA's batch preparation and action mask.

LingBot-VA trains on pre-encoded latents: the shell reads ``latents`` instead
of VAE-encoding pixels and renames the dataset's ``actions`` onto the action
stream. ``actions_mask`` zeroes padded action values before noising and
excludes them from the action loss.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from ...batch_inputs import BatchInputs, DeclaresBatchInputs

if TYPE_CHECKING:
    from .modeling import LingBotVAArchModel

__all__ = ["ACTION_LOSS_MASK", "ACTION_MASK_KEY", "ACTION_VALUE_MASK", "lingbot_target_latents",
           "prepare_lingbot_sample"]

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


def lingbot_target_latents(model: LingBotVAArchModel, sample: Mapping[str, Any], video: Tensor | None) -> Tensor:
    """The video stream's latents: the batch's pre-encoded ``latents``."""
    return model._require(sample, "latents")


def prepare_lingbot_sample(model: LingBotVAArchModel, sample: Mapping[str, Any], device: Any) -> dict[str, Any]:
    """Move ``latents`` to the model device and expose ``actions`` as the action stream input."""
    return {**sample, "latents": model._require(sample, "latents").to(device),
            "action": model._require(sample, "actions")}
