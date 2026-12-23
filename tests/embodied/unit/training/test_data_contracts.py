# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Training data contracts without model weights, tokenizers or decoders."""

from collections.abc import Iterator
from functools import partial
from typing import Callable

import pytest
import torch
from torch.utils.data import DistributedSampler, IterableDataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

from loongforge.data.embodied.dataloader import _apply_transform
from loongforge.data.embodied.giga_brain07.samplers import GigaBrain07Sampler
from loongforge.data.embodied.lingbot_va.samplers import _LingBotBalancedDistributedSampler
from loongforge.data.embodied.sampler_builder import _BlockShardSampler
from loongforge.engines.torch.distributed import DistributedContext
from loongforge.training.embodied.sft import FinetuneTrainer
from loongforge.training.torch_args import TrainingArgs


class _Indices:
    def __len__(self) -> int:
        return 47

    def __getitem__(self, index: int) -> int:
        if not 0 <= index < len(self):
            raise IndexError(index)
        return index

    def estimate_sample_cost(self, index: int) -> int:
        return 1 + index % 7


class _Stream(IterableDataset):
    def __init__(self) -> None:
        self.cursor = 0

    def __iter__(self) -> Iterator[int]:
        while self.cursor < 47:
            self.cursor += 1
            yield self.cursor - 1

    def state_dict(self) -> dict[str, int]:
        return {"cursor": self.cursor}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.cursor = state["cursor"]


def _encode(index: int) -> dict[str, torch.Tensor]:
    return {"features": torch.arange(1 + index % 4) + index}


@pytest.mark.parametrize("source", [_Indices, _Stream])
def test_online_transform_matches_precomputed_variable_length_inputs(source: type) -> None:
    online = _apply_transform(source(), _encode)
    offline = [_encode(i) for i in range(47)]
    # A list collator retains variable lengths, including the partial final batch.
    actual, expected = [
        list(StatefulDataLoader(dataset, batch_size=3, collate_fn=list)) for dataset in (online, offline)
    ]
    assert len(actual[-1]) == 2
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_stream_resume_preserves_transform_and_cursor() -> None:
    def loader(stream: _Stream) -> StatefulDataLoader:
        return StatefulDataLoader(_apply_transform(stream, _encode), batch_size=3, collate_fn=list)

    original = loader(_Stream())
    live = iter(original)
    for _ in range(4):
        next(live)
    stream = _Stream()
    restored = loader(stream)
    restored.load_state_dict(original.state_dict())
    resumed = iter(restored)
    assert stream.cursor == 12
    torch.testing.assert_close(list(resumed), list(live), rtol=0, atol=0)


_SAMPLERS = {
    "cyclic": StatefulDistributedSampler,
    "plain": partial(DistributedSampler, drop_last=True),
    "block": partial(_BlockShardSampler, batch_size=2),
    "balanced": partial(_LingBotBalancedDistributedSampler, balance_group_size=4),
    "giga": partial(GigaBrain07Sampler, batch_size=2, gradient_accumulation_steps=2),
}


def _reader(factory: Callable[..., Sampler], rank: int, epoch: int, state: dict) -> FinetuneTrainer:
    dataset = _Indices()
    sampler = factory(dataset, num_replicas=2, rank=rank, shuffle=True, seed=19)
    trainer = FinetuneTrainer(TrainingArgs(), None, None)
    trainer.ctx = DistributedContext()
    trainer.dataloaders = {"vla": StatefulDataLoader(dataset, batch_size=2, sampler=sampler, collate_fn=list)}
    trainer.current_epoch = epoch
    trainer._resume_dataloader_state = state
    trainer._restore_dataloader_states()
    trainer._init_data_iterator("vla")
    return trainer


@pytest.mark.parametrize("kind", _SAMPLERS)
@pytest.mark.parametrize("rank", [0, 1])
def test_two_restarts_preserve_next_batches_across_epochs(kind: str, rank: int) -> None:
    """Compare with a live reference through two independent checkpoint restores."""
    factory = _SAMPLERS[kind]
    reference = _reader(factory, rank, 0, {})
    epoch_size = len(reference.dataloaders["vla"])
    expected = [reference._fetch_batch_cpu("vla") for _ in range(2 * epoch_size + 2)]
    reader = _reader(factory, rank, 0, {})
    for index, batch in enumerate(expected):
        if index in (epoch_size + 2, epoch_size + 4):
            reader = _reader(factory, rank, reader.current_epoch, reader._get_dataloader_state())
        assert reader._fetch_batch_cpu("vla") == batch, (kind, rank, index)
        assert reader.current_epoch == index // epoch_size


class _AugmentedData:
    """A map dataset that explicitly checkpoints its worker-local augmentation RNG."""

    def __init__(self):
        self.generator = None

    def __len__(self) -> int:
        return 43

    def __getitem__(self, index: int) -> tuple[int, float]:
        if self.generator is None:
            self.generator = torch.Generator().manual_seed(torch.initial_seed())
        return index, torch.rand((), generator=self.generator).item()

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {} if self.generator is None else {"rng": self.generator.get_state()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        if "rng" in state:
            self.generator = torch.Generator().set_state(state["rng"])


def test_prefetch_restores_worker_augmentations_and_partial_tail() -> None:
    def loader() -> StatefulDataLoader:
        return StatefulDataLoader(
            _AugmentedData(), batch_size=3, num_workers=2, prefetch_factor=2, collate_fn=list, timeout=60,
        )

    original = loader()
    live = iter(original)
    for _ in range(5):
        next(live)
    state = original.state_dict()
    expected = list(live)
    restored = loader()
    restored.load_state_dict(state)
    actual = list(restored)
    assert [index for batch in actual for index, _ in batch] == list(range(15, 43))
    assert actual == expected
