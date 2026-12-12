# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""InternW0-Delta-specific action-loss pooling reducer and DP pool validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch import Tensor

from ...batch_inputs import BatchInputs, DeclaresBatchInputs
from ...diffusion.loss import (
    distributed_straight_through,
    sum_detached_loss_statistics,
)
from ...loss_proto import ReducerContext

if TYPE_CHECKING:
    from ...layout import TokenLayout

__all__ = ["PooledMaskedMean", "validate_pool_order"]


def validate_pool_order(
    pool_order: tuple[str, ...], group: dist.ProcessGroup | None = None,
) -> int:
    """Verify loss pool column order agrees across DP ranks and return its count."""
    if dist.is_available() and dist.is_initialized():
        size = dist.get_world_size(group)
        if size > 1:
            rank_orders: list[Any] = [None] * size
            dist.all_gather_object(rank_orders, pool_order, group=group)
            if any(order != pool_order for order in rank_orders):
                raise ValueError(
                    f"Loss pool order differs across data-parallel ranks: {rank_orders}"
                )
    return len(pool_order)


@dataclass(frozen=True)
class PooledMaskedMean(DeclaresBatchInputs):
    """Mix per-sample means with source-weighted family cell means across DP ranks.

    Packs ``2 + 3 * K`` statistics into one DP ``all_reduce`` collective so
    multi-source family pools share exact global denominators with local
    straight-through gradients.

    Attributes:
        dim_weight_key: Batch key for optional per-dimension weights ``[B, D]``.
        sample_weight_key: Batch key for optional per-sample weights ``[B]``.
        weighted_cells_key: Batch key for bool ``[B]`` pooled-policy flags.
        pool_key: Batch key for bool ``[B, K]`` family pool membership.
        pool_count_key: Batch metadata key for expected pool count ``K``.
        distributed: When True, all-reduce detached statistics across the DP
            process group while preserving exact local straight-through grads.
    """

    dim_weight_key: str = "action_dim_loss_weight"
    sample_weight_key: str = "action_loss_weight"
    weighted_cells_key: str = "action_loss_weighted_valid_cells"
    pool_key: str = "action_loss_weighted_valid_cells_pool"
    pool_count_key: str = "action_loss_pool_count"
    distributed: bool = True

    def __post_init__(self) -> None:
        for field_name in (
            "dim_weight_key", "sample_weight_key", "weighted_cells_key",
            "pool_key", "pool_count_key",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise ValueError(
                    f"PooledMaskedMean.{field_name} must be a non-empty string, got {value!r}"
                )

    @property
    def batch_inputs(self) -> BatchInputs:
        return (
            (self.dim_weight_key, torch.float32),
            (self.sample_weight_key, torch.float32),
            (self.weighted_cells_key, torch.bool),
            (self.pool_key, torch.bool),
            (self.pool_count_key, None),
        )

    def __call__(
        self, raw: Tensor, *, weight: Tensor | None = None, valid: Tensor | None = None,
        active: Tensor | None = None, layout: TokenLayout | None = None,
        context: ReducerContext | None = None,
    ) -> Tensor:
        del layout
        if raw.ndim != 3:
            raise ValueError("PooledMaskedMean error must have shape [B,T,D]")
        if active is not None:
            raise ValueError("PooledMaskedMean expects pool membership to describe every sample")
        batch = {} if context is None or context.batch is None else context.batch
        group = None if context is None else context.group
        expected_pool_count: int | None = None
        raw_pool_count = batch.get(self.pool_count_key)
        if raw_pool_count is not None:
            if isinstance(raw_pool_count, bool) or not isinstance(raw_pool_count, int) or raw_pool_count < 0:
                raise ValueError(
                    f"{self.pool_count_key} must be a non-negative integer, got {raw_pool_count!r}"
                )
            expected_pool_count = raw_pool_count
        if valid is None:
            valid = torch.ones_like(raw, dtype=torch.bool)
        if valid.shape != raw.shape:
            raise ValueError(f"mask shape {valid.shape} does not match {raw.shape}")
        valid = valid.to(device=raw.device, dtype=torch.bool).to(dtype=raw.dtype)
        if weight is None:
            weight = raw.new_ones(raw.shape[0])
        dimension_weight = batch.get(self.dim_weight_key)
        if dimension_weight is not None:
            if tuple(dimension_weight.shape) != (raw.shape[0], raw.shape[2]):
                raise ValueError(f"{self.dim_weight_key} must have shape [B,D]")
            dimension_weight = dimension_weight.to(device=raw.device, dtype=raw.dtype)
        element = raw if dimension_weight is None else raw * dimension_weight.unsqueeze(1)
        per_sample = (element * valid).sum(dim=(1, 2)) / valid.sum(dim=(1, 2)).clamp(min=1.0)
        weight = weight.to(device=raw.device, dtype=raw.dtype).reshape(-1)
        if weight.numel() != raw.shape[0]:
            raise ValueError("timestep weight must have shape [B]")
        policy = batch.get(self.weighted_cells_key)
        supplied_policy = policy is not None
        policy = (torch.zeros_like(per_sample, dtype=torch.bool) if policy is None
                  else policy.to(device=raw.device, dtype=torch.bool).reshape(-1))
        if policy.numel() != raw.shape[0]:
            raise ValueError(f"{self.weighted_cells_key} batch mismatch")
        pools = batch.get(self.pool_key)
        if pools is None:
            if expected_pool_count is not None and expected_pool_count == 0:
                if bool(policy.any()):
                    raise ValueError(
                        "Weighted samples cannot be pooled when action_loss_pool_count is 0"
                    )
                pools = policy.new_zeros((raw.shape[0], 0))
            elif expected_pool_count is not None and expected_pool_count > 1:
                if bool(policy.any()):
                    raise ValueError(
                        "Weighted samples require explicit membership when multiple pools are configured"
                    )
                pools = policy.new_zeros((raw.shape[0], expected_pool_count))
            else:
                pools = policy[:, None]
        else:
            pools = pools.to(device=raw.device, dtype=torch.bool)
            if pools.ndim == 1:
                pools = pools.unsqueeze(-1)
            if pools.ndim != 2 or pools.shape[0] != raw.shape[0] or pools.shape[1] <= 0:
                raise ValueError(f"{self.pool_key} must have shape [B,K], K>0")
            if expected_pool_count is not None and pools.shape[1] != expected_pool_count:
                raise ValueError(
                    f"Pool membership requires {expected_pool_count} configured columns"
                )
            memberships = pools.sum(dim=1)
            if bool((memberships > 1).any()):
                raise ValueError("each sample may belong to at most one family pool")
            pool_policy = memberships == 1
            if supplied_policy and not torch.equal(pool_policy, policy):
                raise ValueError("weighted-cell policy disagrees with family pool membership")
            policy = pool_policy
        legacy = ~policy
        cell_weight = valid if dimension_weight is None else valid * dimension_weight.unsqueeze(1)
        sample_weight = batch.get(self.sample_weight_key)
        sample_weight = (torch.ones_like(per_sample) if sample_weight is None
                         else sample_weight.to(device=raw.device, dtype=raw.dtype).reshape(-1))
        if sample_weight.numel() != raw.shape[0]:
            raise ValueError(f"{self.sample_weight_key} batch mismatch")
        if not bool(torch.isfinite(sample_weight).all()) or bool((sample_weight <= 0).any()):
            raise ValueError(f"{self.sample_weight_key} must be finite and positive")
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
        packed = torch.stack((legacy_sum, legacy_count, *numerators, *denominators, *counts))
        if self.distributed:
            statistics, size = sum_detached_loss_statistics(packed, group)
        else:
            statistics, size = packed.detach(), 1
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
        return distributed_straight_through(
            legacy_sum + local_pools,
            statistics[0] + global_pools,
            total_count,
            size,
        )
