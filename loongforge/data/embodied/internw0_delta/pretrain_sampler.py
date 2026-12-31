# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Optimizer-step stratified sampling of InternW0 source windows."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np


def _stable_hash(*values):
    return int(hashlib.sha256(repr(values).encode()).hexdigest(), 16) & ((1 << 128) - 1)


def _affine(index, size, seed, keys, prefix):
    """A stable random permutation without allocating a full-epoch index array."""
    if size == 1:
        return 0
    multiplier = _stable_hash(seed, *keys, prefix + "_multiplier") % size or 1
    while math.gcd(multiplier, size) != 1:
        multiplier = (multiplier + 1) % size or 1
    offset = _stable_hash(seed, *keys, prefix + "_offset") % size
    return (multiplier * index + offset) % size


def _weighted_quotas(weights, total):
    weights = np.asarray(weights, dtype=np.float64)
    if total < 0 or (weights < 0).any() or not np.isfinite(weights).all():
        raise ValueError("InternW0 source quotas require nonnegative finite weights and sample counts")
    if total == 0:
        return np.zeros(len(weights), dtype=np.int64)
    if weights.sum() <= 0:
        raise ValueError("InternW0 source quotas require positive total sampling weight")
    raw = weights / weights.sum() * total
    quotas = np.floor(raw).astype(np.int64)
    remaining = total - int(quotas.sum())
    order = sorted(np.flatnonzero(weights > 0), key=lambda i: (-(raw[i] - quotas[i]), -weights[i], int(i)))
    quotas[order[:remaining]] += 1
    return quotas


def _capped_quotas(weights, capacities, total):
    if not 0 <= total <= int(capacities.sum()):
        raise ValueError("InternW0 sampling quota is outside the available capacity")
    quotas = np.zeros_like(capacities)
    remaining = int(total)
    while remaining:
        room = capacities - quotas
        active = (room > 0) & (weights > 0)
        if not active.any():
            raise ValueError("InternW0 sampling quotas exceed the available windows")
        weights_left = np.where(active, weights, 0.0)
        raw = weights_left / weights_left.sum() * remaining
        base = np.minimum(np.floor(raw).astype(np.int64), room)
        added = int(base.sum())
        if added:
            quotas += base
            remaining -= added
        else:
            order = sorted(np.flatnonzero(active), key=lambda i: (-(raw[i] - np.floor(raw[i])), -weights[i], int(i)))
            take = min(remaining, len(order))
            quotas[order[:take]] += 1
            remaining -= take
    return quotas


def _family_quotas(weights, capacities, total):
    quotas = _weighted_quotas(weights, total)
    if not (quotas > capacities).any():
        return quotas
    quotas = np.minimum(quotas, capacities)
    raw = weights / weights.sum() * total
    remaining = total - int(quotas.sum())
    while remaining:
        room = capacities - quotas
        candidates = np.flatnonzero(room > 0)
        if not len(candidates):
            raise ValueError("InternW0 family quotas exceed complete-block capacity")
        order = sorted(candidates, key=lambda i: (-(raw[i] - quotas[i]), -weights[i], int(i)))
        for index in order:
            take = min(int(room[index]), remaining)
            quotas[index] += take
            remaining -= take
            if not remaining:
                break
    return quotas


def _locate(cumulative, index):
    position = int(np.searchsorted(cumulative, index, side="right"))
    return position, index - (int(cumulative[position - 1]) if position else 0)


@dataclass(frozen=True)
class PretrainMixtureConfig:
    epoch_length: int | None = None
    seed: int = 20260911
    block_size: int = 4
    episode_tile_size: int = 64
    anchor_family: str = "real"
    cyclic_families: tuple[str, ...] = ("umi", "ego", "ego2robot")
    balance_trajectory_weights: bool = True

    def __post_init__(self):
        if self.block_size <= 0 or self.episode_tile_size <= 0 or self.episode_tile_size % self.block_size:
            raise ValueError("InternW0 pretrain tiles must contain complete positive temporal blocks")
        if self.epoch_length is not None and self.epoch_length <= 0:
            raise ValueError("InternW0 pretrain epoch_length must be positive")


@dataclass
class _SourceStream:
    name: str
    cost: tuple
    family: str
    sources: list[int]
    quota_cumulative: np.ndarray
    full_cumulative: np.ndarray
    residual_cumulative: np.ndarray
    episode_blocks: int
    total_blocks: int


def _decode_bucket(source):
    info = source.reader.info if source.source.version.startswith("v2") else source.reader.meta.info
    codecs = []
    pixels = 0
    for key in source.source.camera_keys:
        feature = info["features"][key]
        video = feature.get("info", {})
        shape = feature.get("shape", ())
        height = int(video.get("video.height", shape[0] if len(shape) >= 2 else 1))
        width = int(video.get("video.width", shape[1] if len(shape) >= 2 else 1))
        pixels += max(1, height * width)
        codec = str(video.get("video.codec") or "unknown").lower()
        aliases = {"av01": "av1", "avc": "h264", "avc1": "h264", "libx264": "h264", "h265": "hevc", "hev1": "hevc"}
        codecs.append(aliases.get(codec, codec))
    return (
        len(source.source.camera_keys),
        "local",
        tuple(sorted(codecs)),
        round(2.0 * math.log2(max(pixels, 1) / (640 * 480))),
    )


class PretrainStratifiedSchedule:
    """Map consecutive logical optimizer batches to native source-window indices."""

    def __init__(self, dataset, config, batch_size, world_size, accumulation):
        self.dataset = dataset
        self.config = config
        self.batch_size = batch_size
        self.world_size = world_size
        self.accumulation = accumulation
        self.block = config.block_size
        if min(batch_size, world_size, accumulation) <= 0 or batch_size % self.block:
            raise ValueError("InternW0 sampling requires complete temporal blocks in rank batches and tiles")
        self.blocks_per_micro = world_size * batch_size // self.block
        self.blocks_per_step = self.blocks_per_micro * accumulation
        self.counts = [np.asarray(source.episode_counts, dtype=np.int64) for source in dataset.datasets]
        self.valid_cumulative = [np.cumsum(count) for count in self.counts]
        self.full_cumulative = [np.cumsum(count // self.block) for count in self.counts]
        self.residual_cumulative = [np.cumsum(count % self.block) for count in self.counts]
        self.capacity = np.asarray([int(count.sum()) for count in self.counts], dtype=np.int64)
        self.weights = np.asarray([source.source.sampling_weight for source in dataset.datasets], dtype=np.float64)
        self.families = np.asarray([source.source.sampling_family for source in dataset.datasets])
        if not np.isfinite(self.weights).all() or (self.weights <= 0).any():
            raise ValueError("InternW0 stratified sources require positive finite sampling weights")
        self.quotas = self._source_quotas()
        self.streams = self._build_streams()
        family_names = sorted(set(stream.family for stream in self.streams))
        self.family_quota = {family: int(self.quotas[self.families == family].sum()) for family in family_names}
        family_capacity = np.asarray(
            [sum(stream.total_blocks for stream in self.streams if stream.family == family) for family in family_names],
            dtype=np.int64,
        )
        requested = int(self.quotas.sum()) if config.epoch_length is None else int(config.epoch_length)
        if requested > int(self.quotas.sum()):
            raise ValueError("InternW0 pretrain epoch_length exceeds the source quotas")
        self.steps = requested // (self.blocks_per_step * self.block)
        if not self.steps:
            raise ValueError("InternW0 pretraining epoch needs at least one complete optimizer step")
        scheduled = _family_quotas(
            np.asarray([self.family_quota[name] for name in family_names], dtype=np.float64),
            family_capacity,
            self.steps * self.blocks_per_step,
        )
        self.family_blocks = dict(zip(family_names, scheduled.tolist()))
        self.major = max(family_names, key=lambda name: (self.family_quota[name], name))
        self.minor = sorted(
            (name for name in family_names if name != self.major), key=lambda name: (self.family_quota[name], name)
        )
        self.family_streams = {}
        for family, total in self.family_blocks.items():
            if total <= 0:
                raise ValueError(f"InternW0 sampling epoch contains no blocks for family {family}")
            ids = [i for i, stream in enumerate(self.streams) if stream.family == family and stream.total_blocks]
            capacity = np.asarray([self.streams[i].total_blocks for i in ids], dtype=np.int64)
            quotas = _capped_quotas(capacity.astype(np.float64), capacity, total)
            self.family_streams[family] = (np.asarray(ids)[quotas > 0], np.cumsum(quotas[quotas > 0]))

    def _source_quotas(self):
        anchor = self.families == self.config.anchor_family
        if not anchor.any() or self.config.anchor_family in self.config.cyclic_families:
            raise ValueError("InternW0 pretraining requires a non-cyclic anchor family")
        quotas = np.zeros_like(self.capacity)
        quotas[anchor] = self.capacity[anchor]
        anchor_weight = float(self.weights[anchor].sum())
        if not np.allclose(
            self.weights[anchor] / anchor_weight,
            self.capacity[anchor] / self.capacity[anchor].sum(),
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError("InternW0 anchor source weights must follow valid-window capacity")
        others = sorted(set(self.families) - {self.config.anchor_family})
        weights = np.asarray([self.weights[self.families == name].sum() for name in others])
        total = int(math.floor(int(quotas.sum()) * float(weights.sum()) / anchor_weight + 0.5))
        for family, amount in zip(others, _weighted_quotas(weights, total)):
            rows = self.families == family
            quotas[rows] = (
                _weighted_quotas(self.weights[rows], int(amount))
                if family in self.config.cyclic_families
                else _capped_quotas(self.weights[rows], self.capacity[rows], int(amount))
            )
        return quotas

    def _build_streams(self):
        groups = {}
        for index, source in enumerate(self.dataset.datasets):
            if self.quotas[index] > 0:
                key = (_decode_bucket(source), source.source.sampling_group or source.source.name)
                groups.setdefault(key, []).append(index)
        streams = []
        for cost, name in sorted(groups, key=repr):
            ids = groups[cost, name]
            family = str(self.families[ids[0]])
            if any(self.families[index] != family for index in ids):
                raise ValueError(f"InternW0 source stream {name} mixes sampling families")
            quotas = np.cumsum(self.quotas[ids])
            full = np.cumsum([int((self.counts[i] // self.block).sum()) for i in ids])
            residual = np.cumsum([int((self.counts[i] % self.block).sum()) for i in ids])
            blocks = (
                int(quotas[-1]) // self.block
                if family in self.config.cyclic_families
                else int(full[-1] + residual[-1] // self.block)
            )
            streams.append(_SourceStream(name, cost, family, ids, quotas, full, residual, int(full[-1]), blocks))
        return streams

    def __len__(self):
        return self.steps * self.blocks_per_step * self.block

    def _minor_count(self, step, micro, total):
        base, remainder = divmod(total, self.accumulation)
        return base + ((micro - step % self.accumulation) % self.accumulation < remainder)

    def _family_position(self, step, micro, slot):
        slot_start = before_step_total = before_micro_total = 0
        for family in self.minor:
            total = self.family_blocks[family]
            before = step * total // self.steps
            count = (step + 1) * total // self.steps - before
            before_micro = sum(self._minor_count(step, m, count) for m in range(micro))
            slots = self._minor_count(step, micro, count)
            if slot < slot_start + slots:
                return family, before + before_micro + slot - slot_start
            slot_start += slots
            before_step_total += before
            before_micro_total += before_micro
        if slot_start > self.blocks_per_micro:
            raise ValueError("InternW0 minor family quotas exceed the microbatch block capacity")
        return (
            self.major,
            step * self.blocks_per_step
            - before_step_total
            + micro * self.blocks_per_micro
            - before_micro_total
            + slot
            - slot_start,
        )

    def _global_index(self, source, local):
        return (self.dataset.cumulative_sizes[source - 1] if source else 0) + int(local)

    def _umi_index(self, stream_id, stream_block, offset, epoch, rank):
        stream = self.streams[stream_id]
        rng = np.random.default_rng(
            _stable_hash(self.config.seed, epoch, rank, stream_id, stream_block, "umi_random_with_replacement")
        )
        weights = self.weights[stream.sources]
        weights = weights / weights.sum()
        for _ in range(128):
            source = int(rng.choice(stream.sources, p=weights))
            counts = self.counts[source]
            trajectory_weights = (
                counts.astype(np.float64) if self.config.balance_trajectory_weights else (counts > 0).astype(np.float64)
            )
            if not trajectory_weights.sum():
                continue
            episode = int(rng.choice(len(counts), p=trajectory_weights / trajectory_weights.sum()))
            last_start = int(counts[episode]) - self.block
            if last_start < 0:
                continue
            rng.choice(1, p=[1.0])  # One contiguous valid-start interval.
            frame = int(rng.integers(0, last_start + 1)) + offset
            return self._global_index(source, (self.valid_cumulative[source][episode - 1] if episode else 0) + frame)
        raise RuntimeError("InternW0 could not sample a complete UMI temporal block")

    def _source_index(self, stream_id, stream_block, offset, epoch, rank):
        stream = self.streams[stream_id]
        if stream.family == "umi":
            return self._umi_index(stream_id, stream_block, offset, epoch, rank)
        if stream.family in self.config.cyclic_families:
            position, local = _locate(stream.quota_cumulative, stream_block * self.block + offset)
            source = stream.sources[position]
            capacity = int(self.capacity[source])
            cycle, local = divmod(local, capacity)
            name = self.dataset.datasets[source].source.name
            rotation = _stable_hash(self.config.seed, epoch, name, cycle, "bucket_wave_quota_rotation") % capacity
            return self._global_index(source, (local + rotation) % capacity)
        if stream_block < stream.episode_blocks:
            position, block = _locate(stream.full_cumulative, stream_block)
            source = stream.sources[position]
            episode, block = _locate(self.full_cumulative[source], block)
            tile, in_tile = divmod(block, self.config.episode_tile_size // self.block)
            tile_start = tile * self.config.episode_tile_size
            blocks = min(self.config.episode_tile_size, int(self.counts[source][episode]) - tile_start) // self.block
            permuted = _affine(in_tile, blocks, self.config.seed, (epoch, source, episode, tile), "episode_tile")
            frame = tile_start + offset * blocks + permuted
        else:
            residual = (stream_block - stream.episode_blocks) * self.block + offset
            position, local = _locate(stream.residual_cumulative, residual)
            source = stream.sources[position]
            episode, local = _locate(self.residual_cumulative[source], local)
            frame = int(self.counts[source][episode]) // self.block * self.block + local
        return self._global_index(source, (self.valid_cumulative[source][episode - 1] if episode else 0) + frame)

    def sample(self, index, epoch, rank):
        rank_batch, offset = divmod(index, self.batch_size)
        block, offset = divmod(offset, self.block)
        global_micro, lane = divmod(rank_batch, self.world_size)
        step, micro = divmod(global_micro, self.accumulation)
        lane_slot = lane * (self.batch_size // self.block) + block
        slot = _affine(
            lane_slot, self.blocks_per_micro, self.config.seed, (epoch, step, micro), "optimizer_stratified_lane"
        )
        family, occurrence = self._family_position(step, micro, slot)
        family_slot = _affine(
            occurrence, self.family_blocks[family], self.config.seed, (epoch, family), "optimizer_stratified_family"
        )
        ids, cumulative = self.family_streams[family]
        position, stream_block = _locate(cumulative, family_slot)
        stream_id = int(ids[position])
        stream = self.streams[stream_id]
        block = _affine(
            stream_block,
            stream.total_blocks,
            self.config.seed,
            (epoch, stream.name, stream.cost),
            "optimizer_stratified_stream",
        )
        return self._source_index(stream_id, block, offset, epoch, rank)
