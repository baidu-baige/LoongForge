# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shard complete InternW0 rank batches in the official sample order."""

import math

import torch
from torch.utils.data import Sampler

from loongforge.embodied.data.datasets.sampler_builder import default_sampler_builder, register_sampler_builder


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
        if getattr(dataset, "prefer_sequential_indices", False) and len(dataset) % global_batch:
            raise ValueError("InternW0 optimizer-stratified dataset must contain complete global batches")

    def __len__(self):
        global_batch = self.batch_size * self.num_replicas
        length = len(self.schedule) if self.schedule is not None else len(self.dataset)
        batches = length // global_batch if self.drop_last else math.ceil(length / global_batch)
        return batches * self.batch_size

    def __iter__(self):
        length = len(self.schedule) if self.schedule is not None else len(self.dataset)
        indices = (
            torch.randperm(length, generator=torch.Generator().manual_seed(self.seed + self.epoch))
            if self.shuffle and self.schedule is None
            else None
        )
        self.yielded = self.next_yielded or 0
        self.next_yielded = None
        for local in range(self.yielded, len(self)):
            batch, offset = divmod(local, self.batch_size)
            position = ((batch * self.num_replicas + self.rank) * self.batch_size + offset) % length
            self.yielded = local + 1
            if self.schedule is not None:
                yield self.schedule.sample(position, self.epoch, self.rank), position
            else:
                yield int(indices[position]) if indices is not None else position

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self.yielded = 0
        self.next_yielded = None
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(self.epoch)

    def state_dict(self):
        return {"epoch": self.epoch, "yielded": self.yielded}

    def load_state_dict(self, state_dict):
        self.set_epoch(state_dict["epoch"])
        self.next_yielded = int(state_dict["yielded"])
        if not 0 <= self.next_yielded <= len(self):
            raise ValueError("InternW0 sampler resume cursor exceeds the local epoch length")


@register_sampler_builder("internw0_delta")
def build_internw0_sampler(context):
    dataset = context.dataset
    if not (
        getattr(dataset, "is_prepared_internw0_dataset", False) or getattr(dataset, "prefer_rank_batch_sampling", False)
    ):
        return default_sampler_builder(context)
    schedule = None
    if getattr(dataset, "mixture", None) is not None:
        from .pretrain_sampler import PretrainStratifiedSchedule

        schedule = PretrainStratifiedSchedule(
            dataset,
            dataset.mixture,
            context.batch_size,
            context.ctx.world_size,
            context.training_args.gradient_accumulation_steps,
        )
    return InternW0RankBatchSampler(
        dataset,
        batch_size=context.batch_size,
        num_replicas=context.ctx.world_size,
        rank=context.ctx.rank,
        shuffle=context.shuffle and not getattr(dataset, "prefer_sequential_indices", False),
        seed=context.seed,
        drop_last=context.training_args.batch_drop_last,
        schedule=schedule,
    )
