# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""A resumed run must continue with the batches the uninterrupted run would have used."""

from functools import partial
from types import SimpleNamespace

import pytest
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

from loongforge.data.embodied.giga_brain07.samplers import GigaBrain07Sampler
from loongforge.data.embodied.lingbot_va.samplers import _LingBotBalancedDistributedSampler
from loongforge.data.embodied.sampler_builder import _BlockShardSampler
from loongforge.training.embodied.sft import FinetuneTrainer

BATCH_SIZE = 2
STEPS_PER_EPOCH = 6
TOTAL_STEPS = 3 * STEPS_PER_EPOCH

SAMPLERS = {
    "cyclic": StatefulDistributedSampler,
    "block": partial(_BlockShardSampler, batch_size=BATCH_SIZE),
    "giga_brain07": partial(GigaBrain07Sampler, batch_size=BATCH_SIZE),
    "lingbot_balanced": partial(_LingBotBalancedDistributedSampler, balance_group_size=1),
}


class _IndexDataset:
    """Return the index itself, so batches show the sampling order."""

    def __len__(self) -> int:
        return 24

    def __getitem__(self, index: int) -> int:
        return index

    def estimate_sample_cost(self, index: int) -> int:
        return index % 5


def _trainer(build_sampler, num_workers: int) -> FinetuneTrainer:
    """Build a trainer with only the state used by the data iterator methods."""
    dataset = _IndexDataset()
    sampler = build_sampler(dataset, num_replicas=2, rank=1, shuffle=True, seed=7)
    trainer = object.__new__(FinetuneTrainer)
    trainer.ctx = SimpleNamespace(is_main=False)
    trainer.dataloaders = {
        "vla": StatefulDataLoader(
            dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=num_workers, collate_fn=list
        )
    }
    trainer.current_epoch = 0
    trainer._data_iters = {}
    trainer._epochs = {}
    trainer._resume_dataloader_state = {}
    trainer._resume_rng_per_rank = None
    return trainer


def _next_batches(trainer: FinetuneTrainer, count: int) -> list[list[int]]:
    return [trainer._fetch_batch_cpu("vla") for _ in range(count)]


@pytest.mark.parametrize("num_workers", [0, 2])
@pytest.mark.parametrize(
    "completed_steps",
    [
        pytest.param(2, id="first_epoch"),
        pytest.param(STEPS_PER_EPOCH, id="epoch_boundary"),
        pytest.param(STEPS_PER_EPOCH + 2, id="second_epoch"),
    ],
)
@pytest.mark.parametrize("name", SAMPLERS)
def test_resume_continues_the_uninterrupted_batch_order(name, completed_steps, num_workers):
    remaining_steps = TOTAL_STEPS - completed_steps

    original = _trainer(SAMPLERS[name], num_workers)
    original._init_data_iterator("vla")
    _next_batches(original, completed_steps)
    epoch, state = original.current_epoch, original._get_dataloader_state()
    expected = _next_batches(original, remaining_steps)
    original._shutdown_dataloaders()

    resumed = _trainer(SAMPLERS[name], num_workers)
    resumed.current_epoch = epoch
    resumed._resume_dataloader_state = state
    resumed._restore_dataloader_states()
    resumed._init_data_iterator("vla")
    actual = _next_batches(resumed, remaining_steps)
    resumed._shutdown_dataloaders()

    assert actual == expected
