# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shard complete InternW0 rank batches in the official sample order."""

import torch
from torch.utils.data import Sampler

from loongforge.embodied.data.datasets.sampler_builder import (
    default_sampler_builder,
    even_rank_batch_len,
    rank_batch_positions,
    register_sampler_builder,
    validate_resume_cursor,
)

from .capabilities import EpochAwareDataset, get_internw0_capabilities


class InternW0RankBatchSampler(Sampler[int | tuple[int, int]]):
    """Partition consecutive rank batches and checkpoint the in-epoch cursor."""

    def __init__(self, dataset, *, batch_size, num_replicas, rank, shuffle, seed, drop_last, schedule=None):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0
        self.yielded = 0
        self.next_yielded = None
        self.schedule = schedule
        global_batch = batch_size * num_replicas
        if get_internw0_capabilities(dataset).prefer_sequential_indices and len(dataset) % global_batch:
            raise ValueError("InternW0 optimizer-stratified dataset must contain complete global batches")

    def __len__(self):
        length = len(self.schedule) if self.schedule is not None else len(self.dataset)
        return even_rank_batch_len(
            length,
            batch_size=self.batch_size,
            num_replicas=self.num_replicas,
            drop_last=self.drop_last,
            pad_single_rank=True,
        )

    def __iter__(self):
        length = len(self.schedule) if self.schedule is not None else len(self.dataset)
        indices = (
            torch.randperm(length, generator=torch.Generator().manual_seed(self.seed + self.epoch))
            if self.shuffle and self.schedule is None
            else None
        )
        start_offset = self.next_yielded or 0
        self.yielded = start_offset
        self.next_yielded = None
        for position in rank_batch_positions(
            dataset_len=length,
            local_len=len(self),
            batch_size=self.batch_size,
            num_replicas=self.num_replicas,
            rank=self.rank,
            start_offset=start_offset,
        ):
            self.yielded += 1
            if self.schedule is not None:
                yield self.schedule.sample(position, self.epoch, self.rank), position
            else:
                yield int(indices[position]) if indices is not None else position

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self.yielded = 0
        self.next_yielded = None
        if isinstance(self.dataset, EpochAwareDataset):
            self.dataset.set_epoch(self.epoch)

    def state_dict(self):
        return {"epoch": self.epoch, "yielded": self.yielded}

    def load_state_dict(self, state_dict):
        epoch = state_dict.get("epoch")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError(f"InternW0 sampler epoch must be a non-negative integer, got {epoch!r}")
        cursor = validate_resume_cursor(
            state_dict,
            max_len=len(self),
            require_yielded=True,
            bounds_message="InternW0 sampler resume cursor exceeds the local epoch length",
        )
        self.set_epoch(epoch)
        self.yielded = cursor
        self.next_yielded = cursor


@register_sampler_builder("internw0_delta")
def build_internw0_sampler(context):
    dataset = context.dataset
    capabilities = get_internw0_capabilities(dataset)
    if not (capabilities.is_prepared or capabilities.prefer_rank_batch_sampling):
        return default_sampler_builder(context)
    schedule = None
    if capabilities.mixture is not None:
        from .pretrain_sampler import PretrainStratifiedSchedule

        schedule = PretrainStratifiedSchedule(
            dataset,
            capabilities.mixture,
            context.batch_size,
            context.ctx.world_size,
            context.training_args.gradient_accumulation_steps,
        )
    return InternW0RankBatchSampler(
        dataset,
        batch_size=context.batch_size,
        num_replicas=context.ctx.world_size,
        rank=context.ctx.rank,
        shuffle=context.shuffle and not capabilities.prefer_sequential_indices,
        seed=context.seed,
        drop_last=context.training_args.batch_drop_last,
        schedule=schedule,
    )
