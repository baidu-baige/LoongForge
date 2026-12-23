# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VPP2 sampler compatibility helpers.

The canonical sampler is selected by the framework.  This module intentionally
keeps the strategy-specific geometry separate so the sampler can be extended
without changing the dataset output contract.
"""

from __future__ import annotations

from typing import Iterable

import torch

from loongforge.data.embodied.sampler_builder import (
    SamplerBuilderContext,
    _BlockShardSampler,
    even_rank_batch_len,
    rank_batch_positions,
    register_sampler_builder,
    validate_resume_cursor,
)


def sequential_indices(length: int) -> Iterable[int]:
    """Yield the deterministic single-process order used by parity probes."""
    return range(int(length))


class VPP2BlockShardSampler(_BlockShardSampler):
    """Match Accelerate's whole-batch sharding with ``even_batches=True``.

    Pad the final global batch from the beginning of the epoch so every rank
    executes the same number of full batches (and DeepSpeed collectives).
    With ``drop_last``, discard the incomplete global batch instead.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._yielded = 0
        self._resume_offset = 0

    def __len__(self) -> int:
        # Accelerate skips BatchSamplerShard for a single process, keeping
        # the plain DataLoader's partial final batch instead of padding it.
        return even_rank_batch_len(
            len(self.dataset),
            batch_size=self.batch_size,
            num_replicas=self.num_replicas,
            drop_last=self.drop_last,
            pad_single_rank=False,
        )

    def __iter__(self):
        length = len(self.dataset)
        if not length:
            return
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            indices = torch.randperm(length, generator=generator).tolist()
        else:
            indices = list(range(length))
        offset = self._resume_offset
        self._resume_offset = 0
        self._yielded = offset
        for position in rank_batch_positions(
            dataset_len=length,
            local_len=len(self),
            batch_size=self.batch_size,
            num_replicas=self.num_replicas,
            rank=self.rank,
            start_offset=offset,
        ):
            self._yielded += 1
            yield indices[position]

    def set_epoch(self, epoch: int) -> None:
        super().set_epoch(epoch)
        self._yielded = 0
        self._resume_offset = 0

    def state_dict(self) -> dict:
        # StatefulDataLoader trusts a stateful sampler to restore its cursor;
        # saving only the epoch would silently replay the consumed batches.
        return {"epoch": self.epoch, "yielded": self._yielded}

    def load_state_dict(self, state_dict: dict) -> None:
        yielded = validate_resume_cursor(
            state_dict,
            max_len=len(self),
            require_yielded=True,
            missing_message=(
                "VPP2 sampler checkpoint has no sample cursor; epoch-only state "
                "cannot resume the consumed batches exactly. Start a fresh run."
            ),
            bounds_message="VPP2 sampler resume cursor exceeds the local epoch length",
        )
        super().load_state_dict(state_dict)
        self._yielded = yielded
        self._resume_offset = self._yielded


@register_sampler_builder("vpp2")
@register_sampler_builder("vpp2_composable")
def build_vpp2_sampler(context: SamplerBuilderContext):
    """Match BASE's global randperm followed by contiguous batch assignment.

    BASE constructs one full permutation and accelerate assigns complete batches
    round-robin to ranks.  StatefulDistributedSampler would instead shard
    individual samples before DataLoader batching, so VPP2 uses the framework's
    block sampler with the same global tail padding explicitly.
    """
    # A single rank also needs a dedicated generator. Returning None lets
    # RandomSampler consume global RNG and ignores an explicit shuffle=False.
    return VPP2BlockShardSampler(
        context.dataset,
        batch_size=context.batch_size,
        num_replicas=context.ctx.world_size,
        rank=context.ctx.rank,
        shuffle=context.shuffle,
        seed=context.seed,
        drop_last=context.training_args.batch_drop_last,
    )
