# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Independent Wan action loss oracle for runtime parity tests."""

import torch


class WanActionScheduler:
    """Reference timestep weights on Wan's shifted 1000-step training grid."""

    def __init__(self, shift):
        if shift <= 0:
            raise ValueError("Wan action shift must be positive")
        shift = float(shift)
        grid = torch.linspace(
            1.0, 0.0, 1001, dtype=torch.float64, device="cpu"
        )[:-1]
        t = (shift * grid / (1.0 + (shift - 1.0) * grid)) * 1000.0
        y = torch.exp(-2.0 * ((t - 500.0) / 1000.0) ** 2)
        self.y_min = float(y.min())
        self.normalizer = float((y - self.y_min).mean())

    def training_weight(self, timestep):
        t = timestep.float()
        y = torch.exp(-2.0 * ((t - 500.0) / 1000.0) ** 2)
        weight = (y - self.y_min) / (self.normalizer + 1e-10)
        return weight.reshape(()) if weight.numel() == 1 else weight


def weighted_action_loss(prediction, target, timestep, scheduler, is_pad=None):
    """FP32 channel MSE, valid-token mean, timestep weight, then batch mean."""
    token_loss = (prediction.float() - target.float()).square().mean(dim=2)
    if is_pad is None:
        per_sample = token_loss.mean(dim=1)
    else:
        if is_pad.dtype != torch.bool or is_pad.shape != token_loss.shape:
            raise ValueError("action_is_pad must be bool [B, action_horizon]")
        valid = (~is_pad).to(token_loss.device, dtype=token_loss.dtype)
        per_sample = (token_loss * valid).sum(1) / valid.sum(1).clamp(min=1)
    return (per_sample * scheduler.training_weight(timestep).to(
        per_sample.device, dtype=per_sample.dtype)).mean()
