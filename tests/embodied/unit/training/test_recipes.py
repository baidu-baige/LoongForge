# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Compare real registered sampling policies over small deterministic input sources."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from torch.utils.data import IterableDataset

from loongforge.data.embodied import dataloader
from loongforge.data.embodied.dreamzero.transforms.data_configuration_dreamzero import DreamZeroDataConfig
from loongforge.engines.torch.distributed import DistributedContext
from loongforge.models.catalog import MODEL_CONFIG_REGISTRY, TrainingEngine
from loongforge.training.embodied.sft import FinetuneTrainer
from tests.embodied.unit.training.recipes import build_recipe, launcher_flags


class _PlainDataset:
    """Strict integer-indexed dataset without cost hints or epoch tuples."""

    def __len__(self) -> int:
        return 48

    def __getitem__(self, index: int) -> int:
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise TypeError(f"Expected integer index, got {type(index).__name__}: {index!r}")
        idx = int(index)
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        return idx


class _CostDataset(_PlainDataset):
    """Map-style source providing sample cost hints for cost-balanced samplers."""

    def estimate_sample_cost(self, index: int) -> int:
        return 1 + int(index) % 7


class _EpochTupleDataset:
    """Strict (index, epoch) dataset enforcing VLDA's epoch-tagged sampling contract."""

    def __len__(self) -> int:
        return 48

    def __getitem__(self, key: tuple[int, int]) -> tuple[int, int]:
        if not (isinstance(key, tuple) and len(key) == 2):
            raise TypeError(f"Expected (index, epoch) 2-tuple, got {key!r}")
        index, epoch = key
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise TypeError(f"Expected integer index in tuple, got {key!r}")
        if isinstance(epoch, bool) or not isinstance(epoch, (int, np.integer)):
            raise TypeError(f"Expected integer epoch in tuple, got {key!r}")
        idx = int(index)
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        return idx, int(epoch)


class _Episodes(_PlainDataset):
    root = None
    _transform = None
    _step_index = []
    _episodes = [{"episode_index": i, "length": 6} for i in range(8)]


class _Trajectories(_PlainDataset):
    trajectory_ids = range(8)
    trajectory_lengths = [6] * 8
    step_filter = {i: np.arange(6) for i in range(8)}
    all_steps = [(i, j) for i in range(8) for j in range(6)]
    get_trajectory_index = staticmethod(int)
    discard_bad_trajectories = False
    max_delta_index = 0
    language_chunk_sampling = False


def _build_dreamzero_source(model, data, args, patch: pytest.MonkeyPatch) -> object:
    """Isolate DreamZero builder patches inside a single protocol adapter."""
    from loongforge.data.embodied.dreamzero import builder

    patch.setattr(builder, "DreamZeroLeRobotDataset", lambda **kwargs: _Trajectories())
    patch.setattr(builder, "_build_dreamzero_transforms", lambda **kwargs: None)
    # A single synthetic component needs no physical mixture dataset.
    patch.setattr(builder, "DreamZeroLeRobotMixtureDataset", lambda data_mixture, **kwargs: data_mixture[0][0])
    data = replace(data, num_steps_per_shard=24, num_shards_to_sample=8, shard_sampling_rate=0.25)
    return builder.build_dreamzero_dataset(model, data, replace(args, dataset_path=".", tokenizer_path="."))


def _source(recipe: FinetuneTrainer, rank: int, patch: pytest.MonkeyPatch) -> object:
    """Dispatch each recipe to the minimal dataset satisfying its explicit input protocol."""
    model, data, args = recipe.model_cfg, recipe.data_cfg, recipe.training_args
    if getattr(data, "groot_preprocess_mode", None) == "sharded":
        from loongforge.data.embodied.gr00t_n1_7 import gr00t_n1_7_dataset as groot

        patch.setattr(groot, "_resolve_dist_rank_world", lambda: (rank, 2))
        data = replace(data, preprocess_action_horizon=1, num_shards_per_epoch=8, shard_size=6)
        return groot.prepare_groot_n1d7_lerobot_dataset(_Episodes(), model, data, args)
    if isinstance(data, DreamZeroDataConfig):
        return _build_dreamzero_source(model, data, args, patch)
    if args.dataset_strategy == "vlda":
        return _EpochTupleDataset()
    if model.model_type == "lingbot_va":
        return _CostDataset()
    return _PlainDataset()


def _reader(recipe: FinetuneTrainer, rank: int, patch: pytest.MonkeyPatch,
            previous: FinetuneTrainer | None = None) -> FinetuneTrainer:
    """Build a sampler/stream reader with transforms and collation isolated for order checks."""
    trainer = type(recipe)(recipe.training_args, recipe.model_cfg, recipe.data_cfg)
    trainer.ctx = DistributedContext()
    trainer.ctx.rank, trainer.ctx.world_size, trainer.ctx._initialized = rank, 2, True
    source = _source(recipe, rank, patch)
    patch.setattr(dataloader, "_build_dataset", lambda *args: source)
    patch.setattr(dataloader, "build_transforms_from_args", lambda *args: None)
    patch.setattr(dataloader, "_build_preprocessor", lambda *args: list)
    trainer.dataloaders = {"vla": dataloader.build_dataloader(
        trainer.model_cfg, trainer.data_cfg, trainer.training_args, trainer.ctx,
    )}
    if previous is not None:
        trainer.current_epoch = previous.current_epoch
        trainer._resume_dataloader_state = previous._get_dataloader_state()
        trainer._restore_dataloader_states()
    trainer._init_data_iterator("vla")
    return trainer


def test_launcher_flag_extraction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify shell launcher flag coverage separately from synthetic data order checks."""
    parsed = launcher_flags()
    all_recipes = {name for recipes in MODEL_CONFIG_REGISTRY[TrainingEngine.TORCH].values() for name in recipes}
    assert len(parsed) == 17
    assert sum(len(variants) for variants in parsed.values()) == 28
    assert all_recipes - set(parsed) == {
        "dreamzero_agibot_wan21_14b",
        "dreamzero_libero_wan22_5b",
        "dreamzero_yam_wan21_14b",
    }
    for name, launcher in (
        ("fastwam", "run_fastwam_sft_ddp_finetune"),
        ("gr00t_n1_6", "run_gr00t_n1_6_ddp_finetune"),
        ("gr00t_n1_7", "run_gr00t_n1_7_ddp_finetune"),
        ("pi05", "run_pi05_ddp_finetune"),
    ):
        assert "--ddp-static-graph" in parsed[name][launcher]
        trainer = build_recipe(name, tmp_path, monkeypatch, launcher=launcher)
        assert trainer.training_args.ddp_static_graph is True
    vlda = build_recipe("vlda", tmp_path, monkeypatch, launcher="run_vlda_ddp_finetune")
    assert vlda.training_args.ddp_static_graph is False
    assert vlda.training_args.dtype == "bfloat16"
    assert vlda.training_args.ddp_gradient_as_bucket_view is True


@pytest.mark.parametrize("family,name,launcher", [
    pytest.param(family, name, launcher, id=f"{name}-{launcher or 'config-only'}")
    for family, recipes in MODEL_CONFIG_REGISTRY[TrainingEngine.TORCH].items()
    for name in recipes for launcher in (launcher_flags().get(name) or [None])
])
def test_recipe_loader_and_resume(family, name, launcher, tmp_path, monkeypatch) -> None:
    recipe = build_recipe(name, tmp_path, monkeypatch, launcher=launcher)
    if launcher:
        flags = launcher_flags()[name][launcher]
        assert recipe.training_args.distributed_strategy == flags[flags.index("--distributed-strategy") + 1]
        if "--ddp-static-graph" in flags:
            assert recipe.training_args.ddp_static_graph is True
    assert recipe.model_cfg.model_type == family
    stream = getattr(recipe.data_cfg, "groot_preprocess_mode", None) == "sharded"
    trajectory = isinstance(recipe.data_cfg, DreamZeroDataConfig) and recipe.data_cfg.sampler_type == "sharded"
    epoch_keyed = recipe.training_args.dataset_strategy == "vlda"
    partitions = []
    samplers = []
    for rank in range(2):
        live = _reader(recipe, rank, monkeypatch)
        loader = live.dataloaders["vla"]
        assert isinstance(loader.dataset, IterableDataset) == stream
        if trajectory:
            from loongforge.data.embodied.dreamzero.sampler import DreamZeroShardedSampler

            assert isinstance(loader.sampler, DreamZeroShardedSampler)
            samplers.append(loader.sampler)
        size = 12 if stream else len(loader)
        assert size > 4
        indices = []
        seen_epochs = set()
        restarted = None
        for step in range(2 * size + 2):
            if step == size + 2 or (not stream and step == size + 4):
                restarted = _reader(recipe, rank, monkeypatch, restarted or live)
            expected = live._fetch_batch_cpu("vla")
            assert len(expected) == recipe.training_args.per_device_batch_size
            if restarted is not None:
                assert restarted._fetch_batch_cpu("vla") == expected, (rank, step)
                assert restarted.current_epoch == live.current_epoch
            if epoch_keyed:
                assert all(isinstance(item, tuple) and len(item) == 2 for item in expected)
                assert all(epoch == live.current_epoch for _, epoch in expected)
                seen_epochs.update(epoch for _, epoch in expected)
                expected = [index for index, _ in expected]
            else:
                assert all(isinstance(item, int) for item in expected)
            if step < size:
                indices.extend(expected)
        assert live.current_epoch == (0 if stream else 2)
        if epoch_keyed:
            assert seen_epochs == {0, 1, 2}
        assert set(indices) <= set(range(48)) and len(set(indices)) > 1
        partitions.append(indices)
    assert len(partitions[0]) == len(partitions[1]) and partitions[0] != partitions[1]
    if trajectory:
        assert samplers[0]._schedule == samplers[1]._schedule
        for rank, (sampler, indices) in enumerate(zip(samplers, partitions)):
            per_shard = int(sampler.shard_sampling_rate * sampler.num_steps_per_shard)
            assert len(indices) == (len(sampler._schedule) // 2) * per_shard
            allowed_trajs = {t for shard in sampler._schedule[rank::2] for t in sampler._sharded_trajectories[shard]}
            assert {_Trajectories.all_steps[idx][0] for idx in indices} <= allowed_trajs
    elif not stream:
        assert sorted(partitions[0] + partitions[1]) == list(range(48))


class _StreamPositionError(AssertionError):
    pass


@pytest.mark.xfail(strict=True, raises=_StreamPositionError, reason="Repeated replay loses the prior stream offset")
def test_second_stream_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recipe = build_recipe("gr00t_n1_7", tmp_path, monkeypatch)
    live = _reader(recipe, 0, monkeypatch)
    for _ in range(14):
        live._fetch_batch_cpu("vla")
    once = _reader(recipe, 0, monkeypatch, live)
    for _ in range(2):
        assert live._fetch_batch_cpu("vla") == once._fetch_batch_cpu("vla")
    twice = _reader(recipe, 0, monkeypatch, once)
    expected, actual = live._fetch_batch_cpu("vla"), twice._fetch_batch_cpu("vla")
    if expected != actual:
        raise _StreamPositionError((expected, actual))


@pytest.mark.parametrize("balanced", [None, "0", "1"])
def test_cost_balancing_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, balanced: str | None) -> None:
    from loongforge.data.embodied.lingbot_va.samplers import _LingBotBalancedDistributedSampler

    recipe = build_recipe("lingbot_va_libero", tmp_path, monkeypatch)
    if balanced is not None:
        monkeypatch.setenv("LINGBOT_BALANCED_SAMPLER", balanced)
    reader = _reader(recipe, 0, monkeypatch)
    assert isinstance(reader.dataloaders["vla"].sampler, _LingBotBalancedDistributedSampler) == (balanced != "0")


def test_fixed_epoch_order_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recipe = build_recipe("fastwam", tmp_path, monkeypatch, "--sampler-epoch-mode", "fixed")
    live = _reader(recipe, 0, monkeypatch)
    first = [live._fetch_batch_cpu("vla") for _ in range(len(live.dataloaders["vla"]))]
    assert live._fetch_batch_cpu("vla") == first[0]
    resumed = _reader(recipe, 0, monkeypatch, live)
    assert [resumed._fetch_batch_cpu("vla") for _ in first[1:]] == first[1:]


@pytest.mark.parametrize("workers", [1, 2])
def test_shard_schedule_and_lazy_restart(workers: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from loongforge.data.embodied.dreamzero import sampler

    def build(rank):
        return sampler.DreamZeroShardedSampler(
            _Trajectories(), num_replicas=2, rank=rank, num_steps_per_shard=12, num_shards_to_sample=12,
            shard_sampling_rate=0.5, micro_batch_size=2, dataloader_num_workers=workers,
            worker_batching_mode="none" if workers == 1 else "upstream_iterable",
        )

    eager = [build(rank) for rank in range(2)]
    assert eager[0]._schedule == eager[1]._schedule
    monkeypatch.setattr(sampler, "_PRECOMPUTE_INDEX_LIMIT", 0)
    for rank, policy in enumerate(eager):
        expected = list(policy)
        assert len(expected) == len(policy._schedule) // 2 * 6
        # Each worker consumes three two-sample microbatches per scheduled shard.
        for offset, index in enumerate(expected):
            worker = (offset // 2) % workers
            position = (offset // (6 * workers)) * 2 * workers + rank * workers + worker
            shard = policy._schedule[position]
            assert _Trajectories.all_steps[index][0] in policy._sharded_trajectories[shard]
        live = iter(build(rank))
        assert [next(live) for _ in range(7)] == expected[:7]
        restored = iter(build(rank))
        restored.load_state_dict(live.state_dict())
        assert list(restored) == list(live) == expected[7:]
