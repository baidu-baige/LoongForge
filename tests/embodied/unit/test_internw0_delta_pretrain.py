# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Native InternW0 pretraining batch and sampler contracts."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from loongforge.embodied.data.datasets.internw0_delta.samplers import InternW0RankBatchSampler
from loongforge.embodied.data.datasets.internw0_delta import pretrain_dataset
from loongforge.embodied.data.datasets.internw0_delta.pretrain_dataset import (
    PretrainSourceConfig, load_pretrain_manifest,
)
from loongforge.embodied.data.datasets.internw0_delta.pretrain_sampler import (
    PretrainMixtureConfig,
    PretrainStratifiedSchedule,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.pretrain import (
    CanonicalPretrainFields,
    ProjectedPretrainFields,
    RetimedPretrainFields,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.data_configuration_internw0_delta import (
    InternW0DataConfig,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.internw0_delta_collator import (
    InternW0DeltaPreprocessor,
)


from loongforge.embodied.data.datasets.internw0_delta.capabilities import InternW0DatasetCapabilities
from loongforge.embodied.model.arch.factory.internw0_delta.config import InternW0DeltaConfig


class _PreparedDataset(Dataset):
    internw0_capabilities = InternW0DatasetCapabilities(prefer_sequential_indices=True)

    def __init__(self):
        self.epoch = 0

    def __len__(self):
        return 24

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        return {
            "action": torch.full((32, 80), float(index)),
            "proprio": torch.zeros(32, 80),
            "action_loss_weighted_valid_cells": torch.tensor(True),
            "sampling_family": "ego2robot",
            "action_mask": torch.ones(32, 80, dtype=torch.bool),
            "video": torch.zeros(3, 9, 8, 8),
            "memory_video_anchor": torch.zeros(3, 1, 8, 8),
            "memory_video_recent": torch.zeros(3, 1, 8, 8),
            "vlm_current_images": torch.full((1, 3, 8, 8), index, dtype=torch.uint8),
            "vlm_current_view_names": "head",
            "vlm_current_view_valid_mask": torch.ones(1, dtype=torch.bool),
            "vlm_prompt": "Pick up the object.",
            "prompt": "Pick up the object.",
        }


def test_native_sample_pool_order_and_vlm_are_preserved():
    data = InternW0DataConfig(require_vlm_cache=False, action_loss_pool_families=("ego", "ego2robot"))
    model = SimpleNamespace(action_vlm_context_width=4)
    dataset = _PreparedDataset()
    sample = dataset[2]
    batch = InternW0DeltaPreprocessor(model, data)([sample])
    assert torch.equal(batch.action_loss_weighted_valid_cells_pool, torch.tensor([[False, True]]))
    assert batch.action_mask.all()
    assert torch.equal(batch.vlm_miss_images[0], sample["vlm_current_images"])
    assert batch.vlm_miss_view_names == ["head"]
    assert batch.vlm_miss_prompts == [sample["prompt"]]


def test_rank_batches_keep_order_and_restore_dataset_epoch():
    data = InternW0DataConfig(require_vlm_cache=False, action_loss_pool_families=("ego2robot",))
    model = SimpleNamespace(action_vlm_context_width=4)
    dataset = _PreparedDataset()
    sampler = InternW0RankBatchSampler(
        dataset, batch_size=4, num_replicas=3, rank=1, shuffle=False, seed=42, drop_last=True
    )
    assert list(sampler) == [4, 5, 6, 7, 16, 17, 18, 19]
    assert len(sampler) == 8
    sampler.set_epoch(7)
    checkpoint = sampler.state_dict()
    sampler.set_epoch(3)
    sampler.load_state_dict(checkpoint)
    assert dataset.epoch == 7
    loader = DataLoader(dataset, batch_size=4, sampler=sampler, collate_fn=InternW0DeltaPreprocessor(model, data))
    assert next(iter(loader)).action[:, 0, 0].tolist() == [4, 5, 6, 7]
    state = sampler.state_dict()
    assert state["yielded"] == 4
    sampler.load_state_dict(state)
    assert list(sampler) == [16, 17, 18, 19]


def test_posttrain_shuffle_shards_complete_rank_batches_and_pads_tail():
    dataset = list(range(5))
    samplers = [
        InternW0RankBatchSampler(
            dataset, batch_size=2, num_replicas=2, rank=rank, shuffle=True, seed=42, drop_last=False
        )
        for rank in range(2)
    ]
    rank_indices = [list(sampler) for sampler in samplers]
    expected = torch.randperm(5, generator=torch.Generator().manual_seed(42)).tolist()
    expected += expected[:3]
    actual = rank_indices[0][:2] + rank_indices[1][:2] + rank_indices[0][2:] + rank_indices[1][2:]
    assert actual == expected
    assert list(map(len, samplers)) == [4, 4]


def test_stateful_dataloader_resumes_without_repeating_rank_batch():
    from torchdata.stateful_dataloader import StatefulDataLoader

    dataset = list(range(24))

    def make_loader():
        sampler = InternW0RankBatchSampler(
            dataset, batch_size=4, num_replicas=3, rank=1, shuffle=False, seed=42, drop_last=True
        )
        return StatefulDataLoader(dataset, batch_size=4, sampler=sampler)

    loader = make_loader()
    iterator = iter(loader)
    assert next(iterator).tolist() == [4, 5, 6, 7]
    state = loader.state_dict()
    resumed = make_loader()
    resumed.load_state_dict(state)
    assert next(iter(resumed)).tolist() == [16, 17, 18, 19]


def _canonical_stats(tmp_path):
    path = tmp_path / "stats.json"
    feature = {"global_q01": [-1.0] * 80, "global_q99": [1.0] * 80}
    path.write_text(json.dumps({"groups": {"test": {kind: {"default": feature} for kind in ("action", "state")}}}))
    return str(path)


def _source_config(tmp_path):
    return PretrainSourceConfig(
        name="source", root=str(tmp_path), version="v2.1", camera_keys=("image",), video_concat="single",
        normalization_stats=_canonical_stats(tmp_path), stats_group="test", text_embedding_cache_dir=str(tmp_path),
    )


@pytest.mark.parametrize("template", [
    "plain", "{{task}}", "{task}{task}", "{other}", "{task.x}", "{task[0]}",
    "{task!r}", "{task:>5}", "{task", "{task}}",
])
def test_invalid_prompt_template_rejected_before_processing(tmp_path, template):
    with pytest.raises(ValueError, match="source.*prompt_template"):
        replace(_source_config(tmp_path), prompt_template=template)
    with pytest.raises(ValueError, match="prompt_template"):
        InternW0DataConfig(prompt_template=template)


def test_manifest_t5_and_online_vlm_use_the_same_raw_task(tmp_path):
    from dataclasses import asdict

    from loongforge.embodied.data.datasets.transforms.utils.wan_text_cache import DEFAULT_ROBOT_PROMPT
    from tools.embodied.precompute_text_embeds import _source_prompts

    source = replace(_source_config(tmp_path), prompt_template="Scene: {task}")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(json.dumps({"sources": [asdict(source)]}))
    meta = tmp_path / "meta"
    meta.mkdir()
    task = "Scene: pick cup."
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "  " + task + " "}))
    (text, _, _), = _source_prompts(SimpleNamespace(manifest=manifest))
    transform = pretrain_dataset.InternW0PretrainTransform(
        InternW0DeltaConfig(action_vlm_context_width=4),
        InternW0DataConfig(native_pretrain=True, require_vlm_cache=False),
        fields=None, source=source,
    )
    sample = {"task": task, "vlm_current_images": torch.zeros(1, 3, 8, 8)}
    assert transform._prompt(sample) == text == "Scene: Scene: pick cup."
    online = transform._vlm_inputs(sample, text, None)
    assert online["vlm_prompt"] == DEFAULT_ROBOT_PROMPT.format(task=task)


def test_manifest_loader_rejects_duplicate_source_names(tmp_path):
    from dataclasses import asdict

    source = asdict(_source_config(tmp_path))
    path = tmp_path / "manifest.yaml"
    path.write_text(json.dumps({"sources": [source, {**source, "root": str(tmp_path / "other")}]}))
    with pytest.raises(ValueError, match="source names must be unique"):
        load_pretrain_manifest(path)


@pytest.mark.parametrize("mode", ("canonical", "projected", "retimed"))
def test_native_reader_queries_preserve_source_windows(monkeypatch, tmp_path, mode):
    source = _source_config(tmp_path)
    if mode == "canonical":
        lengths = {f"derived.{key}80": length for key, length in (
            ("state", 33), ("state_mask", 33), ("action", 32), ("action_mask", 32),
        )}
        metadata_key = "derived.contract"
    else:
        projection = {
            "slots": {"right": {"joint": {"state_key": "state", "action_key": "action", "target_slice": [0, 2]}}},
            "required_semantics": {"key": "convention", "value": "test"},
        }
        if mode == "retimed":
            projection["action_pose_semantics"] = "state_delta_common"
        source = replace(source, projection=projection, slow_motion_factor=2 if mode == "retimed" else 1)
        lengths = dict.fromkeys(("state", "action"), 18 if mode == "retimed" else 33)
        metadata_key = "convention"
    sources = [source, replace(source, version="v3.0")]
    calls = []
    monkeypatch.setattr(pretrain_dataset, "load_pretrain_manifest", lambda _: ({}, sources))
    monkeypatch.setattr(pretrain_dataset, "LeRobotV2Dataset", lambda **kw: calls.append(kw))
    monkeypatch.setattr(pretrain_dataset, "_InternW0PretrainV3Dataset", lambda **kw: calls.append(kw))
    monkeypatch.setattr(pretrain_dataset, "_PretrainSourceDataset", lambda *args: _PreparedDataset())
    pretrain_dataset.build_internw0_pretrain_dataset(
        InternW0DeltaConfig(action_vlm_context_width=None),
        InternW0DataConfig(native_pretrain=True, require_vlm_cache=False),
        SimpleNamespace(dataset_path="manifest.yaml", streaming=False, video_backend="pyav"),
    )

    table = pd.DataFrame({**dict.fromkeys(lengths, [[1.0], [2.0]]), metadata_key: ["a", "b"]})
    v2, v3 = calls
    sample = v2["state_action_query_fn"](table, 0, 32)
    assert sample[metadata_key] == "a"
    image = "observation.images.image"
    timestamps = v3["delta_timestamps_fn"](None, {"features": {image: {"dtype": "video"}}}, 10)
    for key, length in lengths.items():
        assert sample[key].shape == (length, 1)
        assert sample[key][-1].item() == 2.0
        assert sample[f"{key}_is_pad"].tolist() == [False, False, *([True] * (length - 2))]
        assert timestamps[key] == [offset / 10 for offset in range(length)]
    assert timestamps[image] == [offset / 10 for offset in v2["observation_delta_indices"]]


def test_canonical_pretrain_fields_keep_validity_and_next_frame_padding(tmp_path):
    fields = CanonicalPretrainFields(_canonical_stats(tmp_path), "test", {}, {})
    sample = {
        "derived.contract": "internw0.pose80.v1",
        "derived.state80": torch.full((3, 80), 0.5),
        "derived.action80": torch.full((2, 80), 0.5),
        "derived.state_mask80": torch.ones(3, 80, dtype=torch.bool),
        "derived.action_mask80": torch.ones(2, 80, dtype=torch.bool),
        "derived.state80_is_pad": torch.tensor([False, False, True]),
        "derived.action80_is_pad": torch.tensor([False, False]),
    }
    sample["derived.action_mask80"][0, 7] = False
    result = fields(sample, 2)
    assert result["action_is_pad"].tolist() == [False, True]
    assert result["action_mask"][0, 7].item() is False
    assert result["action"][0, 7].item() == 0
    assert not result["action"][1].any()
    assert result["action_dim_is_pad"][13:16].all()


@pytest.mark.parametrize("next_value", ("action_from_next_state", "action_from_next_action"))
def test_next_frame_action_uses_matching_validity_rows(tmp_path, next_value):
    projection = {
        "slots": {"right": {"joint": {
            "state_key": "state", "action_key": "action", "target_slice": [0, 2],
            "validity_key": "valid", next_value: True,
        }}}
    }
    fields = ProjectedPretrainFields(_canonical_stats(tmp_path), "test", {}, {}, projection)
    sample = {
        "state": torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        "action": torch.tensor([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]]),
        "valid": torch.tensor([[True, False], [False, True], [True, True]]),
        "action_is_pad": torch.zeros(3, dtype=torch.bool),
    }
    result = fields(sample, 2)
    assert torch.equal(result["action_mask"][:, :2], sample["valid"][1:])
    assert result["action"][0, 0] == 0


def test_retimed_pretrain_reconstructs_eef_delta(tmp_path):
    projection = {
        "action_pose_semantics": "state_delta_common",
        "slots": {
            "right": {
                "pose": {
                    "state_key": "state",
                    "action_key": "action",
                    "state_target_slice": [47, 56],
                    "action_target_slice": [47, 53],
                }
            }
        },
    }
    fields = RetimedPretrainFields(_canonical_stats(tmp_path), "test", {}, {}, projection, factor=2)
    state = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]).repeat(4, 1)
    state[:, 0] = torch.arange(4)
    sample = {
        "state": state,
        "action": torch.zeros(4, 6),
        "state_is_pad": torch.zeros(4, dtype=torch.bool),
        "action_is_pad": torch.zeros(4, dtype=torch.bool),
    }
    result = fields(sample, 4)
    torch.testing.assert_close(result["proprio"][:, 47], torch.tensor([0.0, 0.5, 1.0, 1.5]), rtol=0, atol=0)
    torch.testing.assert_close(result["action"][:, 47], torch.full((4,), 0.5), rtol=0, atol=0)
    assert result["action_mask"][:, 47:53].all()


def test_pretrain_stratified_sampler_restores_logical_cursor():
    def source(name, family, weight, length):
        config = SimpleNamespace(
            name=name,
            sampling_family=family,
            sampling_weight=weight,
            sampling_group=None,
            version="v2.1",
            camera_keys=("image",),
        )
        reader = SimpleNamespace(info={"features": {"image": {"shape": [3, 480, 640]}}})
        return SimpleNamespace(source=config, reader=reader, episode_counts=[length])

    dataset = SimpleNamespace(
        datasets=[source("real", "real", 0.8, 20), source("ego", "ego", 0.2, 8)], cumulative_sizes=[20, 28]
    )
    config = PretrainMixtureConfig(epoch_length=16, block_size=2, episode_tile_size=4, cyclic_families=("ego",))
    schedule = PretrainStratifiedSchedule(dataset, config, batch_size=4, world_size=2, accumulation=1)
    sampler = InternW0RankBatchSampler(
        dataset, batch_size=4, num_replicas=2, rank=1, shuffle=False, seed=42, drop_last=True, schedule=schedule
    )
    expected = list(sampler)
    iterator = iter(sampler)
    assert [next(iterator) for _ in range(4)] == expected[:4]
    checkpoint = sampler.state_dict()
    sampler.load_state_dict(checkpoint)
    assert sampler.state_dict() == checkpoint
    sampler.load_state_dict(sampler.state_dict())
    assert list(sampler) == expected[4:]
    for state in ({"yielded": 0}, {"epoch": True, "yielded": 0}, {"epoch": 1.5, "yielded": 0}):
        with pytest.raises(ValueError, match="epoch"):
            sampler.load_state_dict(state)
    assert sampler.state_dict()["yielded"] == len(sampler)
    assert [logical for _, logical in expected] == [4, 5, 6, 7, 12, 13, 14, 15]


def test_pretrain_warmup_starts_at_explicit_minimum_learning_rate():
    from loongforge.embodied.optimizer.lr_scheduler import build_scheduler
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

    peak, minimum = 5e-5, 1e-6
    reference = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=peak)
    candidate = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=peak)
    decay = CosineAnnealingLR(reference, T_max=95, eta_min=minimum)
    warmup = LinearLR(reference, start_factor=minimum / peak, total_iters=5)
    expected = SequentialLR(reference, [warmup, decay], milestones=[5])
    actual = build_scheduler(
        candidate,
        SimpleNamespace(
            lr_decay_style="linear_warmup_cosine_annealing",
            train_iters=100,
            lr_decay_iters=100,
            lr_warmup_iters=5,
            min_lr=minimum,
            lr_warmup_start_factor=minimum / peak,
        ),
    )
    for _ in range(100):
        assert actual.get_last_lr() == expected.get_last_lr()
        reference.step()
        candidate.step()
        expected.step()
        actual.step()


def test_shared_rank_sharding_preserves_vpp2_and_internw0_contracts():
    from loongforge.embodied.data.datasets.internw0_delta.capabilities import (
        InternW0DatasetCapabilities,
        get_internw0_capabilities,
    )
    from loongforge.embodied.data.datasets.vpp2.samplers import VPP2BlockShardSampler

    class _SeqDataset:
        internw0_capabilities = InternW0DatasetCapabilities(prefer_rank_batch_sampling=True)

        def __init__(self, n: int):
            self.n = n
            self.epochs: list[int] = []

        def __len__(self):
            return self.n

        def set_epoch(self, epoch: int):
            self.epochs.append(epoch)

    ds = _SeqDataset(5)
    assert get_internw0_capabilities(ds).prefer_rank_batch_sampling is True

    # VPP2 keeps single-rank partial tail and checks missing / out-of-bounds cursor.
    vpp2_single = VPP2BlockShardSampler(
        ds, batch_size=4, num_replicas=1, rank=0, shuffle=False, seed=0, drop_last=False
    )
    assert list(vpp2_single) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError, match="sample cursor"):
        vpp2_single.load_state_dict({"epoch": 0})
    for bad_cursor in (-1, len(vpp2_single) + 1, True, 1.5):
        with pytest.raises(ValueError):
            vpp2_single.load_state_dict({"epoch": 0, "yielded": bad_cursor})
    vpp2_single.load_state_dict({"epoch": 0, "yielded": 2})
    assert list(vpp2_single) == [2, 3, 4]

    # InternW0 wraps single-rank tail to full batch, notifies dataset.set_epoch,
    # and keeps state atomic when load_state_dict rejects an invalid cursor.
    intern_single = InternW0RankBatchSampler(
        ds, batch_size=4, num_replicas=1, rank=0, shuffle=False, seed=0, drop_last=False
    )
    assert list(intern_single) == [0, 1, 2, 3, 4, 0, 1, 2]
    intern_single.set_epoch(3)
    assert ds.epochs == [3]
    with pytest.raises(ValueError):
        intern_single.load_state_dict({"epoch": 7, "yielded": 999})
    assert intern_single.epoch == 3 and ds.epochs == [3]
