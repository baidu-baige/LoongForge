# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run actual Torch recipe dispatch and data iteration without loading model weights."""

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from loongforge.data.embodied.dataloader import _build_stateful_dataloader
from loongforge.engines.torch.distributed import DistributedContext
from loongforge.engines.torch.utils import global_vars
from loongforge.models.catalog import (
    MODEL_CONFIG_REGISTRY,
    EmbodiedModelFamilies as Family,
    TrainingEngine,
    get_config_path,
    get_model_spec,
)
from loongforge.training.embodied.sft import FinetuneTrainer
from loongforge.training.trainer_builder import build_model_trainer


@pytest.fixture(
    params=[
        pytest.param((family, name), id=name)
        for family, variants in MODEL_CONFIG_REGISTRY[TrainingEngine.TORCH].items()
        for name in variants
    ],
)
def torch_recipe(request: pytest.FixtureRequest) -> tuple[str, str]:
    return request.param


def test_catalog_resolves_matching_training_recipe(torch_recipe: tuple[str, str]) -> None:
    family, name = torch_recipe
    spec = get_model_spec(name)
    assert (spec.engine, spec.model_family) == (TrainingEngine.TORCH, family)
    recipe = yaml.safe_load(Path(get_config_path(spec)).read_text())
    assert recipe["model"]["model_type"] == family
    assert isinstance(recipe["data"], dict)


class _Samples:
    """Map samples identified by integer position or (position, epoch)."""

    def __len__(self) -> int:
        return 48

    def __getitem__(self, key: int | tuple[int, int]) -> tuple[int, int | None]:
        index, epoch = key if isinstance(key, tuple) else (key, None)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return index, epoch

    def estimate_sample_cost(self, index: int) -> int:
        return index % 7 + 1


def _samples(trainer: FinetuneTrainer) -> _Samples:
    dataset = _Samples()
    if trainer.model_cfg.model_type == Family.DREAMZERO:
        # Keep the recipe's sampling mode. Bound only its synthetic trajectory schedule.
        ids = range(8)
        dataset._dreamzero_sampler_cfg = replace(
            trainer.data_cfg, num_steps_per_shard=24, num_shards_to_sample=8, shard_sampling_rate=0.25,
        )
        dataset._dreamzero_base_dataset = SimpleNamespace(
            trajectory_ids=ids, trajectory_lengths=[6] * len(ids), get_trajectory_index=int,
            step_filter={i: np.arange(6) for i in ids}, all_steps=[(i, j) for i in ids for j in range(6)],
            discard_bad_trajectories=False, max_delta_index=0, language_chunk_sampling=False,
        )
    return dataset


def _reader(recipe: FinetuneTrainer, rank: int, epoch: int = 0, state: dict | None = None) -> FinetuneTrainer:
    trainer = type(recipe)(recipe.training_args, recipe.model_cfg, recipe.data_cfg)
    trainer.ctx = DistributedContext()
    trainer.ctx.rank, trainer.ctx.world_size, trainer.ctx._initialized = rank, 2, True
    loader = _build_stateful_dataloader(
        dataset=_samples(trainer), preprocessor=list, model_type=trainer.model_cfg.model_type,
        batch_size=trainer.training_args.per_device_batch_size, num_workers=trainer.training_args.num_workers,
        mp_context=None, training_args=trainer.training_args, ctx=trainer.ctx,
    )
    trainer.dataloaders = {"vla": loader}
    trainer.current_epoch = epoch
    trainer._resume_dataloader_state = state or {}
    trainer._restore_dataloader_states()
    trainer._init_data_iterator("vla")
    return trainer


@pytest.fixture
def recipe(torch_recipe: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FinetuneTrainer:
    family, name = torch_recipe
    pytest.importorskip("lerobot", reason="Full recipe dispatch requires the embodied training environment")
    pytest.importorskip("hydra", reason="Sampler discovery imports the VPP2 data package")
    for attr in ("_EMBODIED_TRAINING_ARGS", "_EMBODIED_MODEL_CONFIG", "_EMBODIED_DATA_CONFIG"):
        monkeypatch.setattr(global_vars, attr, None)
    for key in ("WAN21_CKPT_DIR", "WAN22_CKPT_DIR", "DREAMZERO_AGIBOT_CKPT_DIR"):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setenv("LINGBOT_BALANCED_SAMPLER", "1")
    mode = "block" if family in (Family.GR00T_N1_6, Family.GR00T_N1_7) else "cyclic"
    strategy = "fsdp" if family == Family.LINGBOT_VA else "ddp"
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--model-name", name, "--training-phase", "sft", "--distributed-strategy", strategy,
        "--distributed-sampler-mode", mode, "--per-device-batch-size", "2", "--gradient-accumulation-steps", "2",
        "--num-workers", "0", "--no-save-training-state",
    ])
    recipe = build_model_trainer(TrainingEngine.TORCH)
    assert recipe.model_cfg.model_type == family
    return recipe


def test_recipe_loader_and_resume(recipe: FinetuneTrainer) -> None:
    # Trajectory sampling can revisit frames. Check its dispatch and order, not set equality.
    sharded = getattr(recipe.data_cfg, "sampler_type", None) == "sharded"
    shards = []
    for rank in range(2):
        reader = _reader(recipe, rank)
        size = len(reader.dataloaders["vla"])
        assert size > 2
        if sharded:
            from loongforge.data.embodied.dreamzero.sampler import DreamZeroShardedSampler

            assert isinstance(reader.dataloaders["vla"].sampler, DreamZeroShardedSampler)
        indices = []
        for _ in range(size):
            batch = reader._fetch_batch_cpu("vla")
            assert len(batch) == recipe.training_args.per_device_batch_size
            indices.extend(index for index, _ in batch)
        shards.append(indices)
        for _ in range(2):
            reader._fetch_batch_cpu("vla")
        assert reader.current_epoch == 1
        restart = _reader(recipe, rank, reader.current_epoch, reader._get_dataloader_state())
        for step in range(size):
            expected = reader._fetch_batch_cpu("vla")
            assert restart._fetch_batch_cpu("vla") == expected, (rank, step)
            assert restart.current_epoch == reader.current_epoch
            assert all(epoch is None or epoch == reader.current_epoch for _, epoch in expected)
    assert len(shards[0]) == len(shards[1])
    assert shards[0] != shards[1]
    if not sharded:
        assert sorted(shards[0] + shards[1]) == list(range(len(_Samples())))
