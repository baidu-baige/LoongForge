# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for VAP action rebasing, history and trainer inputs."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from loongforge.data.embodied.dataloader import _apply_transform, build_dataloader
from loongforge.data.embodied.transforms.utils.action_transform import rotation_6d_to_matrix
from loongforge.data.embodied.wall_wm_2_0_vap.actions import (
    load_action_stats,
    prepare_actions,
    validate_action_keys,
)
from loongforge.data.embodied.wall_wm_2_0_vap.dataset import (
    SyntheticVapDataset,
    VapX2RobotDataset,
    build_vap_dataset,
)
from loongforge.data.embodied.wall_wm_2_0_vap.samplers import VapSampler
from loongforge.data.embodied.wall_wm_2_0_vap.transforms import (
    WallWm20VapDataConfig,
    WallWm20VapPreparedBatch,
    WallWm20VapPreprocessor,
)
from loongforge.models.embodied.composable.streams.blocks import QwenTextEncoder
from loongforge.models.embodied.composable.streams.blocks.qwen_text_encoder import _identity
from loongforge.training.embodied.sft import FinetuneTrainer

from tests.embodied.unit.test_composable_wall_wm_2_0_vap_checkpoint import _shell
from tests.embodied.unit.test_composable_wall_wm_2_0_vap_training import _config


def _loader(config, rank=0, world=1):
    args = SimpleNamespace(
        dataset_format="lerobot_datasets", dataset_strategy=config.model_type, per_device_batch_size=2,
        num_workers=0, dataloader_multiprocessing_context=None, dataloader_seed_workers=True, seed=82,
        batch_drop_last=True, sampler_shuffle=True, dtype="float32",
    )
    data = WallWm20VapDataConfig(backend="synthetic_wall_wm_2_0_vap", future_length=8, synthetic_size=16)
    return build_dataloader(config, data, args, SimpleNamespace(world_size=world, rank=rank))


def test_trainer_iteration_reaches_both_ptf_warmups():
    config = _config(robust=True, ptf=dict(
        action_prefix_noise_probability=1.0, action_prefix_noise_warmup_steps=600,
        action_prefix_embedding_dropout_rate=0.5, action_prefix_embedding_dropout_sample_probability=1.0,
        action_prefix_embedding_dropout_warmup_steps=601,
    ))
    trainer = object.__new__(FinetuneTrainer)
    trainer.model_cfg = config
    trainer.training_args = SimpleNamespace(dtype="float32")
    trainer.model = _shell(config).train()
    batch = next(iter(_loader(config)))
    assert isinstance(batch, WallWm20VapPreparedBatch)
    draws = []
    trainer.model.core.register_step_hook(lambda _, event, value: draws.append(value) if event == "draw" else None)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(25)
        for step in (599, 600, 601):
            trainer.completed_steps = step
            loss, metrics = trainer._train_forward(batch)
            assert torch.isfinite(loss) and torch.equal(metrics["total_loss"], loss)
            loss.backward()
            trainer.model.zero_grad(set_to_none=True)
    assert [d.prefix_delta is None for d in draws] == [True, False, False]
    assert [d.prefix_scale is None for d in draws] == [True, True, False]
    assert set(draws[-1].prefix_scale.unique().tolist()) == {0.0, 2.0}
    assert "global_step" not in batch.to_sample()


def test_loader_rank_shards_and_epoch_resume():
    cfg = _config()
    first, second = (_loader(cfg, rank, 2) for rank in range(2))
    for loader in (first, second):
        loader.sampler.set_epoch(3)
    assert set(first.sampler).isdisjoint(second.sampler)
    batches = iter(first)
    next(batches)
    state = first.state_dict()
    expected = next(batches)
    resumed = _loader(cfg, 0, 2)
    resumed.load_state_dict(state)
    actual = next(iter(resumed))
    assert expected.sample_id == actual.sample_id
    assert expected.sample_id[0].startswith("3:")
    for key, value in expected.to_sample().items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, actual.to_sample()[key])
    before = resumed.sampler.state_dict()
    with pytest.raises(ValueError, match="sampler epoch"):
        resumed.sampler.load_state_dict(dict(yielded=0))
    with pytest.raises(ValueError, match="cursor"):
        resumed.sampler.load_state_dict(dict(epoch=1, yielded=9))
    assert resumed.sampler.state_dict() == before


def test_sampler_rejects_empty_rank_after_sharding():
    with pytest.raises(ValueError, match="0 samples cannot fill"):
        _loader(_config(), world=16)


@pytest.mark.parametrize("step,ages", [
    (0, [0, 0, 0, 0, 0, 0]), (32, [32, 0, 0, 0, 0, 0]),
    (33, [33, 0, 0, 0, 0, 32]), (257, [257, 256, 128, 96, 64, 32]),
])
def test_history_does_not_count_the_anchor_twice(step, ages):
    from dataclasses import replace

    model = replace(_config(memory=True), history_offsets=(32, 64, 96, 128, 256))
    sample = SyntheticVapDataset(model, 300, seed=42)[step]
    valid = sample["memory_valid"]
    assert sample["memory_age_steps"].tolist() == ages
    assert valid.tolist() == [True, *(i > 0 for i in ages[1:])]
    assert not sample["memory_video"][:, :, ~valid].any()


def test_rotation_6d_rejects_scalar_inputs():
    with pytest.raises(ValueError, match="six rotation values"):
        rotation_6d_to_matrix(torch.tensor(0.), vectors="rows")


@pytest.mark.parametrize("vectors,axis", [("rows", -2), ("columns", -1)])
def test_rotation_6d_conventions_and_gradients(vectors, axis):
    rotation = torch.tensor([[0., 1., 0., -1., 1., 0.], [1., 0., 1., 2., 5., 3.]], requires_grad=True)
    actual = rotation_6d_to_matrix(rotation, vectors=vectors)
    x = torch.nn.functional.normalize(rotation[..., :3], dim=-1)
    v = rotation[..., 3:]
    y = torch.nn.functional.normalize(v - (x * v).sum(-1, keepdim=True) * x, dim=-1)
    expected = torch.stack((x, y, torch.cross(x, y, dim=-1)), dim=axis)
    assert torch.equal(actual, expected)
    probe = torch.arange(actual.numel(), dtype=actual.dtype).view_as(actual)
    assert torch.equal(torch.autograd.grad(actual, rotation, probe)[0],
                       torch.autograd.grad(expected, rotation, probe)[0])


def test_ee20_rebase_preserves_absolute_grippers(tmp_path):
    pose = torch.tensor([0., 0., 0., 0., -1., 0., 1., 0., 0., 0.3] * 2)
    action = pose.repeat(4, 1)
    action[:, 0] = torch.arange(4) / 4
    mask = torch.ones_like(action, dtype=torch.bool)
    path = tmp_path / "normalizer_action.pth"
    torch.save({"min.default": -torch.ones(20), "delta.default": torch.full((20,), 2.0)}, path)
    stats = load_action_stats(path)
    result = prepare_actions(action, mask, stats, "default")
    torch.testing.assert_close(result[:2], action[:2])
    torch.testing.assert_close(result[2:, 0], torch.tensor([0.25, 0.5]))
    torch.testing.assert_close(result[2, 3:9], torch.tensor([1., 0., 0., 0., 1., 0.]))
    torch.testing.assert_close(result[:, [9, 19]], action[:, [9, 19]])
    with pytest.raises(ValueError, match="statistics"):
        prepare_actions(action, mask, stats, "unknown")


def test_synthetic_and_cached_inputs_do_not_import_optional_backends(tmp_path):
    import subprocess

    from tests.embodied.unit.test_composable_wall_wm_2_0_vap_checkpoint import _CACHE_ID, _cache

    cache = tmp_path / "features.pt"
    torch.save(_cache(), cache)
    # Start without the global training parser and its imports for other models.
    script = """
import sys
sys.modules.update(transformers=None, x2robot_dataset_v2=None, x2robot_utils=None, wall_x=None, dmuon=None)
import torch
from loongforge.data.embodied.wall_wm_2_0_vap.dataset import SyntheticVapDataset
from loongforge.data.embodied.x2robot_dataset import X2RobotIndexedDataset
assert "loongforge.models.embodied.composable.factory" not in sys.modules
from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap import WallWm20VapArchModel, WallWm20VapConfig

cfg = WallWm20VapConfig(tokenizer_max_len=6, text_capacity=4, text_feature_hidden_dim=12,
                        text_feature_cache_path=sys.argv[1], text_feature_cache_id=sys.argv[2])
with torch.device("meta"):
    core = WallWm20VapArchModel.build_core(cfg.build_spec(), config=cfg)
model = WallWm20VapArchModel(cfg, core=core, vae=torch.nn.Identity())
assert model.rank_local_tower("text") is None
assert SyntheticVapDataset(cfg, 1, seed=42)[0]["text_hidden"].shape == (4, 12)
"""
    subprocess.run([sys.executable, "-c", script, str(cache), _CACHE_ID], check=True)


def test_online_tower_declared_only_on_demand_and_excluded_from_checkpoint(monkeypatch):
    with pytest.raises(ValueError, match="model path"):
        _config(text_encoder_backend="qwen35_online")
    cfg = _config(text_encoder_backend="qwen35_online", qwen35_model_path="fake")
    tower = cfg.build_spec().condition("text").source_encoder
    assert tower is not None and tower.impl is QwenTextEncoder and tower.params["text_slot"] == "text"

    def init(self, *, path, model_id, length, micro_batch, **kwargs):
        assert (path, model_id) == ("fake", cfg.qwen35_model_id)
        assert (length, micro_batch) == (cfg.tokenizer_max_len, cfg.qwen35_encode_micro_batch)
        nn.Module.__init__(self)
        self.context_dim = cfg.text_feature_hidden_dim
        self.encoder = nn.Linear(1, 1, dtype=torch.bfloat16)
        self.encoder.register_buffer("inv_freq", torch.tensor([0.123456]), persistent=False)

    def encode(self, prompts):
        return torch.ones(len(prompts), 2, 12), torch.ones(len(prompts), 2, dtype=torch.bool)

    monkeypatch.setattr(QwenTextEncoder, "__init__", init)
    monkeypatch.setattr(QwenTextEncoder, "forward", encode)
    model = _shell(cfg).train()
    qwen = model.rank_local_tower("text")
    assert not qwen.training and not any(p.requires_grad for p in qwen.parameters())
    assert not any(k.startswith("text.") for k in model.state_dict())
    model.bfloat16().float()
    assert qwen.encoder.weight.dtype == torch.bfloat16
    assert qwen.encoder.inv_freq.dtype == torch.float32
    assert torch.equal(qwen.encoder.inv_freq, torch.tensor([0.123456]))
    batch = next(iter(_loader(cfg))).to_sample()
    batch.pop("text_hidden")
    batch.pop("text_valid")
    assert model.encode_batch(batch)["text_hidden"].shape == (2, 2, 12)


@pytest.mark.parametrize("prefix,anchor", [("follow", "follow"), ("master", "state")])
def test_action_stats_and_processor_agree_on_order(tmp_path, prefix, anchor):
    keys = {f"{prefix}_{side}_{name}": width for side in ("left", "right")
            for name, width in (("ee_cartesian_pos_relative", 3), ("ee_rotation_6D_relative", 6), ("gripper", 1))}
    obs = {key.replace(prefix, anchor).removesuffix("_relative"): width for key, width in keys.items()}
    validate_action_keys(dict(predict_action_keys=keys, obs_action_keys=obs))
    path = tmp_path / "stats.json"
    row = {key: dict(q001=[-i] * width, delta_001=[2.] * width) for i, (key, width) in enumerate(keys.items())}
    path.write_text(json.dumps(dict(robot=row)))
    low, delta = load_action_stats(path)["robot"]
    assert low.tolist() == [0] * 3 + [-1] * 6 + [-2] + [-3] * 3 + [-4] * 6 + [-5]
    assert (delta == 2).all()
    with pytest.raises(ValueError, match="order"):
        validate_action_keys(dict(predict_action_keys=list(reversed(keys)), obs_action_keys=obs))
    keys[next(iter(keys))] = 4
    with pytest.raises(ValueError, match="dimensions"):
        validate_action_keys(dict(predict_action_keys=keys, obs_action_keys=obs))


def test_qwen_identity_requires_all_weight_shards(tmp_path):
    (tmp_path / "pytorch_model.bin").write_bytes(b"unhashed")
    with pytest.raises(ValueError, match="safetensors"):
        _identity(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"p": "a.safetensors"}}))
    (tmp_path / "other.safetensors").write_bytes(b"extra")
    with pytest.raises(ValueError, match="safetensors"):
        _identity(tmp_path)
    shard = tmp_path / "a.safetensors"
    shard.write_bytes(b"first")
    identity = _identity(tmp_path)
    shard.write_bytes(b"second")
    assert _identity(tmp_path) != identity


@pytest.mark.parametrize("slots", [0, 1, 2])
def test_x2_preprocessor_batches_once_and_preserves_order_masks_and_rng(monkeypatch, slots):
    from dataclasses import replace

    names = ["face_view", "left_wrist_view", "right_wrist_view"]
    cameras = SimpleNamespace(PHYSICAL_VIEW_IDS=dict(zip(names, [1, 0, 2])))
    monkeypatch.setitem(sys.modules, "x2robot_utils.constants.camera", cameras)
    keys = ["view1", "view2", "view3"]
    batch = dict(
        obs={key: torch.arange(6).view(2, 3, 1, 1, 1).expand(-1, -1, 2, 2, 3) for key in keys},
        next_obs={key: torch.zeros(2, 8, 2, 2, 3) for key in keys},
        camera_names=[names, names[::-1]], instruction=["move", "drop"], uid=["first", "second"], frame=[2, 5],
        dataset_name=["robot", "other"], action=torch.full((2, 16, 20), 0.25),
        unnorm_action=torch.ones(2, 16, 20), dof_mask=torch.ones(2, 16, 20),
        action_valid_mask=torch.arange(16)[None] < torch.tensor([[14], [3]]),
    )
    batch["dof_mask"][1, :, 0] = 0
    if slots:
        batch["episode_first_obs"] = {"view1": torch.arange(2 * slots * 12).reshape(2, slots, 2, 2, 3)}
        if slots == 1:
            batch["episode_first_memory_age_steps"] = [0, 123]
        else:
            batch.update(memory_age_steps=torch.tensor([[0, 0], [123, 32]]),
                         memory_valid=torch.tensor([[True, False], [True, True]]))

    calls = []

    class Source:
        def set_epoch(self, epoch):
            self.epoch = epoch

        def __getitem__(self, index):
            torch.random.default_generator.manual_seed(99)
            return index

        def collate_fn(self, examples):
            torch.random.default_generator.manual_seed(100)
            calls.append(examples)
            return batch.copy()

    reader = object.__new__(VapX2RobotDataset)
    reader.source = Source()
    model = _config(memory=bool(slots))
    if slots == 1:
        model = replace(model, history_offsets=())
    reader.stats = {"robot": (torch.zeros(20), torch.ones(20)), "other": (torch.zeros(20), torch.full((20,), 2.))}
    data = WallWm20VapDataConfig(future_length=8)
    wrapped = _apply_transform(reader, lambda x: x)
    collate = WallWm20VapPreprocessor.from_config(model, data, dataset=wrapped)
    before = torch.get_rng_state()
    examples = [wrapped[3, 2], wrapped[3, 5]]
    assert not calls
    result = collate(examples)
    assert calls == [[2, 5]]
    assert torch.equal(before, torch.get_rng_state())
    assert reader.source.epoch == 3
    assert result.sample_id == ["first:2", "second:5"] and result.prompt == ["move", "drop"]
    assert result.video.shape == (2, 3, 3, 9, 2, 2)
    assert result.video[:, 0, 0, 0, 0, 0].tolist() == [2, 5]
    assert result.video_camera_ids.tolist() == [[1, 0, 2], [2, 0, 1]]
    # Use the physical commands, then normalize in each sample's own domain.
    assert result.action[:, 0, 1].tolist() == [1.0, 0.0]
    assert result.action[:, 8, 1].tolist() == [-1.0, -1.0]
    assert not result.action[1, :, 0].any()
    assert result.action_dof_mask.sum((1, 2)).tolist() == [14 * 20, 3 * 19]
    if slots:
        assert result.memory_video.shape == (2, 1, 3, slots, 2, 2)
        assert result.memory_age_steps[:, 0].tolist() == [0, 123]
        assert result.memory_valid[:, -1].tolist() == [slots == 1, True]
    else:
        assert result.memory_video is None
    reader[1, 2]
    assert reader.source.epoch == 1
    del batch["action_valid_mask"]
    assert torch.equal(collate(examples).action_dof_mask, batch["dof_mask"].bool())
    del batch["unnorm_action"]
    with pytest.raises(ValueError, match="physical"):
        collate(examples)
    batch.clear()
    batch["_x2robot_all_bad_batch"] = True
    with pytest.raises(RuntimeError, match="all-bad"):
        collate(examples)
    batch.clear()
    batch["uid"] = ["survivor"]
    with pytest.raises(ValueError, match="fewer samples"):
        collate(examples)


@pytest.mark.parametrize("state", [torch.ones(20), {0: torch.ones(20)}])
def test_action_stats_reject_malformed_state_dict(tmp_path, state):
    path = tmp_path / "normalizer_action.pth"
    torch.save(state, path)
    with pytest.raises(ValueError, match="normalizer_action.pth"):
        load_action_stats(path)


def test_action_stats_require_matching_keys_and_fp32(tmp_path):
    path = tmp_path / "normalizer_action.pth"
    raw = {"min.source": torch.zeros(20, dtype=torch.float64)}
    torch.save(raw, path)
    with pytest.raises(ValueError, match="delta.source"):
        load_action_stats(path)
    raw["delta.source"] = torch.ones(20, dtype=torch.float64)
    torch.save(raw, path)
    stats = load_action_stats(path)
    assert all(v.dtype == torch.float32 for v in stats["source"])


def test_action_source_override_must_preserve_horizon_and_ee20_order(x2_dataset):
    config, make = x2_dataset
    params = config["processors"]["action"]["params"]
    override = SimpleNamespace(action_horizon=32, **params)
    overrides = {"action": override}
    source = SimpleNamespace(name="robot", total_frames=2,
                             resolve_processor=lambda name, default: overrides.get(name, default))
    with pytest.raises(ValueError, match="horizon"):
        make(sources=[source])
    override.action_horizon = 64
    make(sources=[source])
    override.predict_action_keys = list(reversed(params["predict_action_keys"]))
    with pytest.raises(ValueError, match="order"):
        make(sources=[source])
    overrides.clear()
    make(sources=[source])
    for name in ("action", "vision"):
        overrides[name] = None
        with pytest.raises(ValueError, match=f"Missing {name} processor.*robot"):
            make(sources=[source])
        overrides.clear()


def test_indexed_reader_resolves_source_processors_and_optional_defaults():
    from loongforge.data.embodied.x2robot_dataset import X2RobotIndexedDataset

    reader = object.__new__(X2RobotIndexedDataset)
    reader.source = SimpleNamespace(_processors={"text": "shared"})
    overrides = {}
    source = SimpleNamespace(name="local", resolve_processor=lambda name, default: overrides.get(name, default))
    assert reader.resolve_processor(source, "text") == "shared"
    overrides["text"] = "local"
    assert reader.resolve_processor(source, "text") == "local"
    overrides["text"] = None
    assert reader.resolve_processor(source, "text") is None
    with pytest.raises(ValueError, match="Missing vision processor.*local"):
        reader.resolve_processor(source, "vision", required=True)
    reader.validate_episode(source, None, object())


@pytest.fixture
def x2_dataset(monkeypatch, tmp_path):
    from copy import deepcopy

    from loongforge.data.embodied import x2robot_dataset
    from loongforge.models.embodied.composable.factory import WallWm20VapConfig

    keys = {f"follow_{side}_{field}": width for side in ("left", "right")
            for field, width in (("ee_cartesian_pos_relative", 3), ("ee_rotation_6D_relative", 6), ("gripper", 1))}
    params = dict(predict_action_keys=keys, obs_action_keys=[k.removesuffix("_relative") for k in keys])
    vision = {"params": {"cam_augmentation_args": {"rotation_degrees": 2.5}}}
    processors = {"vision": vision, "action": {"type": "default", "params": params}, "epilogue": {"type": "vga"}}
    window = dict(action_horizon=64, future_length=32, future_interval=2)
    config = dict(processors=processors, window=window, sources=[])
    result = SimpleNamespace(_processors={"action": SimpleNamespace(action_horizon=64, **params),
                                          "vision": SimpleNamespace(resize_mode="native")})

    def build(config, *, split, is_train):
        result.options = config["dataset"]
        whitelist = result.options["processors"]["epilogue"]["params"].get("output_keys")
        if whitelist == "default":
            whitelist = []
        result.epilogue = SimpleNamespace(
            _effective_output_keys=None if whitelist is None else frozenset(whitelist))
        result.split, result.is_train = split, is_train
        return result, None

    monkeypatch.setitem(sys.modules, "x2robot_dataset_v2", SimpleNamespace(
        X2RobotDataset=SimpleNamespace(from_config=build)))
    monkeypatch.setattr(x2robot_dataset, "_load_config", lambda _: dict(dataset=deepcopy(config)))
    model = WallWm20VapConfig()
    manifest = tmp_path / "data.yml"
    manifest.touch()
    args = SimpleNamespace(dataset_path=str(manifest), per_device_batch_size=1, seed=10233,
                           pretrained_checkpoint=None)
    monkeypatch.setattr("loongforge.data.embodied.wall_wm_2_0_vap.dataset.load_action_stats", lambda _: {})

    def make(*, train=True, aug=True, sources=()):
        result.sources = sources
        data = WallWm20VapDataConfig(augment=aug, norm_stats_path="stats")
        return build_vap_dataset(model, data, args, is_train=train, split="train" if train else "val").source

    return config, make


def test_indexed_dataset_supports_other_batch_schemas_without_optional_towers(monkeypatch):
    from loongforge.data.embodied.x2robot_dataset import X2RobotIndexedDataset

    class Source:
        sources = [SimpleNamespace(name="generic", total_frames=3)]

        def set_epoch(self, epoch):
            torch.random.default_generator.manual_seed(epoch)
            self.epoch = epoch

        def __getitem__(self, index):
            return self.epoch, index

        def collate_fn(self, samples):
            return {"uid": samples, "value": torch.rand(len(samples))}

    factory = SimpleNamespace(from_config=lambda config, **kwargs: (Source(), range(3)))
    monkeypatch.setitem(sys.modules, "x2robot_dataset_v2", SimpleNamespace(X2RobotDataset=factory))
    with pytest.raises(ValueError, match="indexed"):
        X2RobotIndexedDataset({"dataset": {"dataset_type": "streaming"}}, split="train", is_train=True)
    dataset = X2RobotIndexedDataset({"dataset": {}}, split="train", is_train=True)
    before = torch.get_rng_state()
    batch = dataset.collate([dataset[3, 1], dataset[3, 2]])
    assert batch["uid"] == [(3, 1), (3, 2)] and set(batch) == {"uid", "value"}
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("train,augment", [(True, False), (True, True), (False, False), (False, True)])
def test_x2_augmentation_never_changes_training_mode(x2_dataset, train, augment):
    _, make = x2_dataset
    dataset = make(train=train, aug=augment)
    assert dataset.split == ("train" if train else "val")
    assert dataset.is_train is train
    assert bool(dataset.options["processors"]["vision"]["params"]["cam_augmentation_args"]) == (train and augment)


@pytest.mark.parametrize("key,value", [("all_bad_batch_policy", "synchronized_skip"),
                                        ("partial_batch_policy", "refill")])
def test_x2_rejects_incompatible_bad_sample_policies_before_loading(x2_dataset, key, value):
    config, make = x2_dataset
    config["bad_sample_tolerance"] = {"enabled": True, key: value}
    with pytest.raises(ValueError, match=key):
        make()
    config["bad_sample_tolerance"] = {"enabled": True, "max_retries": 4}
    assert make().options["bad_sample_tolerance"]["max_retries"] == 4


def test_x2_sampler_seed_and_rank_overrides(x2_dataset):
    config, make = x2_dataset
    assert make().options["sampler"] == dict(batch_size=1, seed=10233)
    for seed in (0, 42):
        config["sampler"] = dict(rank=3, num_replicas=4, seed=seed)
        assert make().options["sampler"] == dict(batch_size=1, seed=seed)
    for seed in (None, False, -1):
        config["sampler"] = dict(seed=seed)
        with pytest.raises(ValueError, match="dataset.sampler.seed"):
            make()


@pytest.mark.parametrize("wrapped", [False, True])
def test_x2_resume_uses_original_tagged_cursor_and_epoch(wrapped):
    # These two sources were already shuffled and partitioned by the community sampler.
    class SourceSampler:
        def set_epoch(self, epoch):
            self.epoch = epoch

        def __iter__(self):
            return iter([7, 601, 9, 800] if self.epoch == 0 else [701, 21, 802, 12])

        def __len__(self):
            return 4

    def create():
        dataset = object.__new__(VapX2RobotDataset)
        dataset.source = range(839)
        dataset.sampler = SourceSampler()
        if wrapped:
            dataset = _apply_transform(dataset, lambda sample: sample)
        return VapSampler(SimpleNamespace(dataset=dataset, batch_size=2, ctx=SimpleNamespace(rank=1, world_size=2),
                                          seed=42, shuffle=True, training_args=SimpleNamespace(batch_drop_last=True)))

    sampler = create()
    assert len(sampler) == 4
    sampler.set_epoch(0)
    current = iter(sampler)
    assert [next(current), next(current)] == [(0, 7), (0, 601)]
    resumed = create()
    resumed.load_state_dict(sampler.state_dict())
    assert list(resumed) == list(current) == [(0, 9), (0, 800)]
    resumed.set_epoch(1)
    assert list(resumed) == [(1, 701), (1, 21), (1, 802), (1, 12)]
    with pytest.raises(ValueError, match="cursor"):
        resumed.load_state_dict(dict(epoch=1, yielded=5))


def test_layout_is_shared_per_config_and_recomputed_on_replace():
    from dataclasses import replace

    from loongforge.data.embodied.wall_wm_2_0_vap.transforms.data_configuration_wall_wm_2_0_vap import (
        resolve_vap_model_config,
    )

    model = _config()
    data = WallWm20VapDataConfig(backend="synthetic_wall_wm_2_0_vap", future_length=8)
    resolved = resolve_vap_model_config(None, model, data)
    assert resolved.input_geometry is model.input_geometry
    assert _loader(model).dataset.model.input_geometry is model.input_geometry
    changed = replace(model, action_steps_per_chunk=16)
    assert changed.input_geometry.action_horizon == 32
    assert model.input_geometry.action_horizon == 16
    assert changed.input_geometry is changed.build_spec().geometry


@pytest.mark.parametrize("override", [{"prediction_start_offset": 0}, {"relative_action_chunk_size": 32}])
@pytest.mark.parametrize("source_override", [False, True])
def test_x2_rejects_incompatible_action_timing(x2_dataset, override, source_override):
    config, make = x2_dataset
    if source_override:
        config["sources"] = [{"processors": {"action": {"params": override}}}]
    else:
        config["processors"]["action"]["params"].update(override)
    with pytest.raises(ValueError, match="sample-relative"):
        make()


def test_x2_does_not_silently_ignore_window_resampling(x2_dataset, monkeypatch):
    from copy import deepcopy

    from loongforge.data.embodied import x2robot_dataset

    config, make = x2_dataset
    manifest = {"dataset": config, "vap_critical_window_sampling": {"enabled": False}}
    monkeypatch.setattr(x2robot_dataset, "_load_config", lambda _: deepcopy(manifest))
    make()
    manifest["vap_critical_window_sampling"]["enabled"] = True
    with pytest.raises(ValueError, match="critical window"):
        make()


def test_vap_source_preflight_checks_each_source_without_decoding(monkeypatch, tmp_path):
    paths = {name: tmp_path / (name + ".mp4") for name in ("high", "left", "right")}
    for path in paths.values():
        path.write_bytes(b"placeholder")
    locator = SimpleNamespace(resolve_cam_mp4=lambda ep, key: paths[key], usable_mp4=lambda p: p.is_file())
    monkeypatch.setitem(sys.modules, "x2robot_dataset_v2.common.cam_video", locator)

    vision = SimpleNamespace(resize_mode="fixed", fixed_size_by_camera={}, fixed_height=64, fixed_width=96)
    cameras = SimpleNamespace(PHYSICAL_VIEW_IDS={"front": 1, "left": 0, "right": 2})
    monkeypatch.setitem(sys.modules, "x2robot_utils.constants.camera", cameras)
    views = dict(high="front", left="left", right="right")

    def source(name):
        episode = SimpleNamespace(path=tmp_path, cam_mapping=views, episode_type=name, end_effector_type="ee")
        return SimpleNamespace(name=name, frame_index=SimpleNamespace(iter_episodes=lambda: iter([episode, episode])),
                               resolve_processor=lambda _, default: default)

    class Dataset:
        _processors = {"vision": vision}
        sources = [source("first"), source("second")]

        def __len__(self):
            return 4

    dataset = object.__new__(VapX2RobotDataset)
    dataset.source = Dataset()
    config = _config()
    dataset.geometry = config.input_geometry
    dataset.camera_count = config.camera_count
    dataset.stats = {"first": object()}
    with pytest.raises(ValueError, match="second"):
        dataset.validate_sources()
    dataset.stats["second"] = object()
    dataset.validate_sources()
    views["right"] = "unknown"
    with pytest.raises(ValueError, match="camera"):
        dataset.validate_sources()
    views["right"] = "right"
    vision.fixed_size_by_camera["front"] = (64, 64)
    with pytest.raises(ValueError, match="camera size"):
        dataset.validate_sources()
    vision.fixed_size_by_camera.clear()
    paths["right"].unlink()
    with pytest.raises(FileNotFoundError, match="right.mp4"):
        dataset.validate_sources()


def test_online_preflight_requires_local_assets(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing"):
        QwenTextEncoder.load_metadata(tmp_path / "missing", "identity", 4096)
    with pytest.raises(ValueError, match="safetensors"):
        QwenTextEncoder.load_metadata(tmp_path, "identity", 4096)


def test_x2_sampler_checks_fresh_epochs_without_consuming_the_cursor():
    class Source:
        epoch = 0

        def __len__(self):
            return 2 - self.epoch

        def set_epoch(self, epoch):
            self.epoch = epoch

    dataset = object.__new__(VapX2RobotDataset)
    dataset.source, dataset.sampler = range(3), Source()
    args = SimpleNamespace(batch_drop_last=True)
    context = SimpleNamespace(dataset=dataset, batch_size=2, ctx=SimpleNamespace(rank=1, world_size=2),
                              seed=42, shuffle=True, training_args=args)
    sampler = VapSampler(context)
    sampler.load_state_dict(dict(epoch=0, yielded=2))
    sampler.set_epoch(0)
    assert sampler.resume == 2
    with pytest.raises(ValueError, match="epoch 1, rank 1: 1 samples"):
        sampler.set_epoch(1)
    assert sampler.state_dict() == dict(epoch=0, yielded=2)
    assert sampler.resume == 2 and dataset.sampler.epoch == 0
    dataset.sampler.set_epoch(1)
    with pytest.raises(ValueError, match="--no-batch-drop-last"):
        VapSampler(context)
    args.batch_drop_last = False
    sampler = VapSampler(context)
    assert len(sampler) == 1
    sampler.load_state_dict(dict(epoch=0, yielded=2))
    with pytest.raises(ValueError, match="cursor"):
        sampler.load_state_dict(dict(epoch=1, yielded=2))
    assert sampler.state_dict() == dict(epoch=0, yielded=2)
    assert sampler.resume == 2 and dataset.sampler.epoch == 0
    with pytest.raises(ValueError, match="0 samples"):
        sampler.set_epoch(2)


@pytest.mark.parametrize("keys", [None, "default", [], ["custom", "memory_valid"]])
def test_x2_epilogue_preserves_required_outputs_after_filtering(x2_dataset, keys):
    config, make = x2_dataset
    config["processors"]["epilogue"]["params"] = {"output_keys": keys}
    effective = make().epilogue._effective_output_keys
    if keys is None:
        assert effective is None
    else:
        assert {"obs", "next_obs", "instruction", "camera_names", "dof_mask",
                "action_valid_mask", "unnorm_action"} <= effective
        if isinstance(keys, list):
            assert set(keys) <= effective


def test_x2_global_augmentation_and_null_overrides(x2_dataset):
    config, make = x2_dataset
    config["sources"] = [{"processors": None}, {"processors": {"vision": {"params": None}}}]
    vision = config["processors"]["vision"]
    vision["params"] = {"use_globals": dict(cam_augmentation_args="aug", fixed_height="height")}
    dataset = make(aug=False)
    assert dataset.options["processors"]["vision"]["params"] == {
        "cam_augmentation_args": {}, "use_globals": {"fixed_height": "height"}}
    assert dataset.options["sources"][0]["processors"] == {}
    assert dataset.options["sources"][1]["processors"]["vision"]["params"] == {"cam_augmentation_args": {}}
    config["processors"]["action"]["params"] = None
    with pytest.raises(ValueError, match="action.params"):
        make()


def test_missing_dataset_is_reported_before_missing_statistics(tmp_path):
    args = SimpleNamespace(dataset_path=str(tmp_path / "missing.yml"))
    with pytest.raises(FileNotFoundError, match="missing.yml"):
        build_vap_dataset(_config(), WallWm20VapDataConfig(), args)


def test_preflight_resolves_static_caption_through_text_strategy(monkeypatch):
    from loongforge.data.embodied.x2robot_dataset import _static_prompt

    class Text:
        pass

    class VG:
        enable_cfg = False
        instruction_key_prob = None

        def _resolve_event_caption(self, episode, sample, frame, *, is_train):
            assert sample == "abc" and not is_train
            return "lift "

    base = "x2robot_dataset_v2."
    monkeypatch.setitem(sys.modules, base + "processors.text.unified", SimpleNamespace(TextProcessor=Text))
    monkeypatch.setitem(sys.modules, base + "processors.text.vg_text_processor", SimpleNamespace(VGTextProcessor=VG))
    monkeypatch.setitem(sys.modules, base + "common.caption_utils", SimpleNamespace(normalize_caption_text=str.strip))
    episode = SimpleNamespace(path="data/abc", event_bounds=None, event_caption_source=None)
    processor = Text()
    processor._strategy = VG()
    assert _static_prompt(processor, episode) == "lift"
    processor._strategy.instruction_key_prob = {"instruction": 1}
    assert _static_prompt(processor, episode) is None


@pytest.mark.parametrize("micro_batch", [1, 2])
def test_grouped_online_text_restores_order_eos_and_padding(monkeypatch, micro_batch):
    from loongforge.models.embodied.composable.spec.core import Spec, build

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def forward(self, *, input_ids, attention_mask, use_cache, return_dict):
            assert len(input_ids) <= micro_batch and attention_mask.all()
            assert not use_cache and return_dict
            return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1) * self.weight)

    tokenizer = SimpleNamespace(eos_token_id=9, encode=lambda text, **kwargs: list(map(int, text)))
    metadata = SimpleNamespace(model_type="qwen3_5_text")
    monkeypatch.setattr(QwenTextEncoder, "load_metadata", staticmethod(lambda *args: (metadata, tokenizer)))
    loader = SimpleNamespace(from_pretrained=lambda *args, **kwargs: (Encoder(), {}))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(Qwen3_5Model=None, Qwen3_5TextModel=loader))
    slots = {"instruction": SimpleNamespace(width=1)}
    encoder = build(Spec(QwenTextEncoder, {"text_slot": "instruction"}), spec=SimpleNamespace(condition=slots.get),
                    device=torch.device("cpu"), dtype=torch.float32, path="local", model_id="test",
                    length=3, micro_batch=micro_batch)
    assert encoder.context_dim == 1 and not encoder.training
    hidden, valid = encoder(["2", "34", "5", "678"])
    assert hidden.squeeze(-1).tolist() == [[2, 9, 0], [3, 4, 9], [5, 9, 0], [6, 7, 9]]
    assert valid.sum(1).tolist() == [2, 3, 2, 3]
    with torch.no_grad():
        encoder.encoder.weight.fill_(float("inf"))
    with pytest.raises(ValueError, match="Nonfinite"):
        encoder(["1"])


def test_prepared_memory_mask_stays_on_host_for_vae_selection():
    batch = next(iter(_loader(_config(memory=True))))
    valid = batch.memory_valid
    batch.to(torch.device("meta"))
    assert batch.memory_valid is valid and valid.device.type == "cpu"
    assert batch.memory_video.is_meta and batch.memory_age_steps.is_meta
    assert "cpu_only_fields" not in batch.to_sample()
