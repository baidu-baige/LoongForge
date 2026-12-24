# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Training data contracts without model weights, tokenizers or decoders."""

from collections.abc import Iterator

import pytest
import torch
from torch.utils.data import IterableDataset
from torchdata.stateful_dataloader import StatefulDataLoader

from loongforge.data.embodied.dataloader import _apply_transform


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


@pytest.mark.parametrize("source", [lambda: range(47), _Stream])
def test_online_transform_matches_precomputed_variable_length_inputs(source: type) -> None:
    online = _apply_transform(source(), _encode)
    offline = [{"features": torch.tensor(list(range(i, i + i % 4 + 1)))} for i in range(47)]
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
