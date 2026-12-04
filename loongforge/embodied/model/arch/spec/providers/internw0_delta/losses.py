# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""InternW0-Delta's action loss and semantic supervision gate."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor

from ....layout import TokenLayout
from ....losses import sum_detached_loss_statistics
from .masks import action_valid_mask


@dataclass(frozen=True)
class SemanticFutureGate:
    """Select samples whose quantized video timestep permits semantic supervision."""

    max_timestep: float
    batch_keys = ()

    def __call__(self, batch: Mapping[str, Any], *, timesteps: Mapping[str, Tensor]) -> Tensor:
        del batch
        return timesteps["video"].float() <= self.max_timestep


@dataclass(frozen=True)
class InternW0ActionLossReducer:
    """Mix legacy sample means with source-weighted family cell means across ranks."""

    def __call__(
        self, raw: Tensor, *, weight: Tensor | None = None, valid: Tensor | None = None,
        active: Tensor | None = None, layout: TokenLayout | None = None,
        batch: Mapping[str, Any] | None = None, group: dist.ProcessGroup | None = None,
        expected_pool_count: int | None = None,
    ) -> Tensor:
        del layout
        if raw.ndim != 3:
            raise ValueError("action error must have shape [B,T,D]")
        if active is not None:
            raise ValueError("InternW0 action loss expects pool membership to describe every sample")
        batch = {} if batch is None else batch
        valid = action_valid_mask(batch, raw) if valid is None else valid
        if valid.shape != raw.shape:
            raise ValueError(f"action mask shape {valid.shape} does not match {raw.shape}")
        valid = valid.to(device=raw.device, dtype=raw.dtype)
        if weight is None:
            weight = raw.new_ones(raw.shape[0])
        dimension_weight = batch.get("action_dim_loss_weight")
        if dimension_weight is not None:
            if tuple(dimension_weight.shape) != (raw.shape[0], raw.shape[2]):
                raise ValueError("action_dim_loss_weight must have shape [B,D]")
            dimension_weight = dimension_weight.to(device=raw.device, dtype=raw.dtype)
        element = raw if dimension_weight is None else raw * dimension_weight.unsqueeze(1)
        per_sample = (element * valid).sum(dim=(1, 2)) / valid.sum(dim=(1, 2)).clamp(min=1.0)
        weight = weight.to(device=raw.device, dtype=raw.dtype).reshape(-1)
        if weight.numel() != raw.shape[0]:
            raise ValueError("action timestep weight must have shape [B]")
        policy = batch.get("action_loss_weighted_valid_cells")
        supplied_policy = policy is not None
        policy = (torch.zeros_like(per_sample, dtype=torch.bool) if policy is None
                  else policy.to(device=raw.device, dtype=torch.bool).reshape(-1))
        if policy.numel() != raw.shape[0]:
            raise ValueError("action_loss_weighted_valid_cells batch mismatch")
        pools = batch.get("action_loss_weighted_valid_cells_pool")
        if pools is None:
            if expected_pool_count is not None and expected_pool_count > 1:
                if bool(policy.any()):
                    raise ValueError(
                        "InternW0 weighted samples require explicit membership when multiple pools are configured"
                    )
                pools = policy.new_zeros((raw.shape[0], expected_pool_count))
            else:
                pools = policy[:, None]
        else:
            pools = pools.to(device=raw.device, dtype=torch.bool)
            if pools.ndim == 1:
                pools = pools.unsqueeze(-1)
            if pools.ndim != 2 or pools.shape[0] != raw.shape[0] or pools.shape[1] <= 0:
                raise ValueError("action_loss_weighted_valid_cells_pool must have shape [B,K], K>0")
            if expected_pool_count is not None and pools.shape[1] != expected_pool_count:
                raise ValueError(
                    f"InternW0 action-loss pool membership requires {expected_pool_count} configured columns"
                )
            memberships = pools.sum(dim=1)
            if bool((memberships > 1).any()):
                raise ValueError("each action sample may belong to at most one family pool")
            pool_policy = memberships == 1
            if supplied_policy and not torch.equal(pool_policy, policy):
                raise ValueError("action weighted-cell policy disagrees with family pool membership")
            policy = pool_policy
        legacy = ~policy
        cell_weight = valid if dimension_weight is None else valid * dimension_weight.unsqueeze(1)
        sample_weight = batch.get("action_loss_weight")
        sample_weight = (torch.ones_like(per_sample) if sample_weight is None
                         else sample_weight.to(device=raw.device, dtype=raw.dtype).reshape(-1))
        if sample_weight.numel() != raw.shape[0]:
            raise ValueError("action_loss_weight batch mismatch")
        if not bool(torch.isfinite(sample_weight).all()) or bool((sample_weight <= 0).any()):
            raise ValueError("action_loss_weight must be finite and positive")
        # Non-unit legacy source weights replace canonical dimension weights.
        nonunit_legacy = legacy & ((sample_weight - 1.0).abs() > 1e-7)
        uniform = (raw * valid).sum(dim=(1, 2)) / valid.sum(dim=(1, 2)).clamp(min=1.0)
        per_sample = torch.where(nonunit_legacy, uniform * sample_weight, per_sample)
        legacy_sum = (per_sample[legacy] * weight[legacy]).sum()
        legacy_count = legacy.sum().to(per_sample.dtype)
        numerators, denominators, counts = [], [], []
        for index in range(pools.shape[1]):
            members = pools[:, index]
            absolute = cell_weight[members]
            relative = absolute / sample_weight[members, None, None]
            denominators.append(relative.sum())
            counts.append((relative.sum(dim=(1, 2)) > 0).sum().to(per_sample.dtype))
            numerators.append((raw[members] * absolute * weight[members, None, None]).sum())
        statistics, size = sum_detached_loss_statistics(torch.stack((
            legacy_sum, legacy_count, *numerators, *denominators, *counts)), group)
        pool_count = pools.shape[1]
        global_numerator = statistics[2:2 + pool_count]
        global_denominator = statistics[2 + pool_count:2 + 2 * pool_count].clamp(min=1e-12)
        global_count = statistics[2 + 2 * pool_count:2 + 3 * pool_count]
        total_count = (statistics[1] + global_count.sum()).clamp(min=1.0)
        local_pools = legacy_sum.new_zeros(())
        global_pools = statistics[0].new_zeros(())
        for index in range(pool_count):
            scale = global_count[index] / global_denominator[index]
            local_pools = local_pools + numerators[index] * scale
            global_pools = global_pools + global_numerator[index] * scale
        backward = size * (legacy_sum + local_pools) / total_count
        global_loss = (statistics[0] + global_pools) / total_count
        return backward + (global_loss - backward.detach())
