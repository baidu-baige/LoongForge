# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic epoch plans and resumable rank-local positions for VAP."""

from itertools import islice

import torch
from torch.utils.data import Sampler

from ..sampler_builder import (
    SamplerBuilderContext,
    even_rank_batch_len,
    rank_batch_positions,
    register_sampler_builder,
    validate_resume_cursor,
)


@register_sampler_builder("wall_wm_2_0_vap")
class VapSampler(Sampler):
    """Carry the epoch in every worker request so prefetched samples replay exactly."""

    def __init__(self, context: SamplerBuilderContext):
        dataset = context.dataset
        self.batch = context.batch_size
        self.rank, self.world = context.ctx.rank, context.ctx.world_size
        self.shuffle, self.seed = context.shuffle, context.seed
        self.epoch = self.yielded = 0
        self.resume = None
        self.source = dataset.sampler
        self.drop_last = context.training_args.batch_drop_last
        if self.source is None:
            self.total = len(dataset)
            self.length = even_rank_batch_len(self.total, batch_size=self.batch, num_replicas=self.world,
                                              drop_last=self.drop_last)
        self._check_batch(self.epoch)

    def _check_batch(self, epoch):
        count = len(self)
        if count == 0 or (self.drop_last and count < self.batch):
            raise ValueError(f"VAP epoch {epoch}, rank {self.rank}: {count} samples cannot fill a batch "
                             f"of {self.batch}. Check the dataset, reduce the batch size or use --no-batch-drop-last.")

    def __len__(self):
        return len(self.source) if self.source is not None else self.length

    def _start_epoch(self, epoch, state=None):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Expected a nonnegative sampler epoch")
        changed = epoch != self.epoch
        # The source owns the epoch-dependent shard. Only this wrapper advances its cursor.
        try:
            if self.source is not None:
                self.source.set_epoch(epoch)
                self._check_batch(epoch)
            if state is not None:
                cursor = validate_resume_cursor(state, max_len=len(self))
        except Exception:
            if changed and self.source is not None:
                self.source.set_epoch(self.epoch)
            raise
        if state is not None:
            self.epoch, self.yielded, self.resume = epoch, cursor, cursor
        elif changed:
            self.epoch, self.yielded, self.resume = epoch, 0, None

    def set_epoch(self, epoch):
        self._start_epoch(epoch)

    def _indices(self, start):
        if self.source is not None:
            # The community sampler already partitions tagged source IDs by rank.
            return islice(self.source, start, None)
        gen = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.total, generator=gen) if self.shuffle else range(self.total)
        positions = rank_batch_positions(dataset_len=self.total, local_len=len(self), batch_size=self.batch,
                                         num_replicas=self.world, rank=self.rank, start_offset=start)
        return (int(order[pos]) for pos in positions)

    def __iter__(self):
        self.yielded, self.resume = self.resume or 0, None
        for index in self._indices(self.yielded):
            self.yielded += 1
            yield self.epoch, index

    def state_dict(self):
        return {"epoch": self.epoch, "yielded": self.yielded}

    def load_state_dict(self, state_dict):
        self._start_epoch(state_dict.get("epoch"), state_dict)
