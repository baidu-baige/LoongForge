# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic task sharding for annotation and Rewarder runs."""

from __future__ import annotations

import heapq
import math
from typing import Callable, Sequence, TypeVar

from contracts.jobs import finite_nonnegative

T = TypeVar("T")

STRATEGIES = ("lpt", "roundrobin", "contiguous")


def estimate_dense_windows(duration_s: float | None, fps: float | None) -> float:
    """Estimate upstream Dense windows for planning; never used for scoring."""
    if not duration_s or duration_s <= 0 or not fps or fps <= 0:
        return 1.0
    # Mirrors the default upstream window sampling: 16 s clips, 10 s stride,
    # last 4 s discarded on non-final clips (40 groups of 0.5 s; 4 FPS).
    frames = max(1, int(round(duration_s * fps)))
    last_scored = round((40 - 1) * fps / 4.0)
    stride = round(10.0 * fps)
    if stride <= 0:
        # fps below 0.05 is not a real video rate; treat it like an unknown fps.
        return 1.0
    return float(1 + math.ceil(max(0, frames - 1 - last_scored) / stride))


def shard_indices(
    costs: Sequence[float],
    shard_count: int,
    *,
    strategy: str = "lpt",
) -> list[list[int]]:
    """Return original indices grouped into shards.

    lpt sorts by descending estimated cost and repeatedly assigns the next item
    to the currently lightest shard.  Ties are deterministic by original index.

    Args:
        costs: Finite nonnegative cost per item.
        shard_count: Number of shards; between 1 and ``len(costs)``.
        strategy: One of ``STRATEGIES``: ``lpt`` balances cost, ``roundrobin``
            interleaves items, ``contiguous`` keeps input order in blocks.

    Raises:
        ValueError: ``shard_count``, a cost, or ``strategy`` is invalid.
    """
    if shard_count <= 0:
        raise ValueError("shard_count must be positive")
    if not costs:
        raise ValueError("costs must not be empty")
    if shard_count > len(costs):
        # An empty shard would produce an empty upstream job file.
        raise ValueError(f"--shards {shard_count} exceeds the {len(costs)} jobs in the manifest")
    clean_costs = [finite_nonnegative(value, "cost") for value in costs]
    buckets: list[list[int]] = [[] for _ in range(shard_count)]
    if strategy == "roundrobin":
        for index in range(len(clean_costs)):
            buckets[index % shard_count].append(index)
    elif strategy == "contiguous":
        base, extra = divmod(len(clean_costs), shard_count)
        start = 0
        for shard in range(shard_count):
            size = base + (1 if shard < extra else 0)
            buckets[shard] = list(range(start, start + size))
            start += size
    elif strategy == "lpt":
        heap = [(0.0, 0, shard) for shard in range(shard_count)]
        heapq.heapify(heap)
        for index in sorted(range(len(clean_costs)), key=lambda i: (-clean_costs[i], i)):
            load, count, shard = heapq.heappop(heap)
            buckets[shard].append(index)
            heapq.heappush(heap, (load + clean_costs[index], count + 1, shard))
        for bucket in buckets:
            bucket.sort()
    else:
        raise ValueError(f"strategy must be one of {', '.join(STRATEGIES)}")
    return buckets


def allocate(
    items: Sequence[T],
    shard_count: int,
    cost_fn: Callable[[T], float],
    *,
    strategy: str = "lpt",
) -> list[list[T]]:
    """Group ``items`` into shards by ``cost_fn``; see ``shard_indices``."""
    buckets = shard_indices([cost_fn(item) for item in items], shard_count, strategy=strategy)
    return [[items[index] for index in bucket] for bucket in buckets]
