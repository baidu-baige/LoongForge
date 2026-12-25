# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Native v2/v3 queries, multi-root indices and reader integration."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from loongforge.data.embodied.internw0_delta.internw0_delta_dataset import (
    _InternW0EpisodeQuery,
    build_internw0_delta_dataset,
)
from loongforge.data.embodied.internw0_delta.transforms.data_configuration_internw0_delta import (
    InternW0DataConfig,
    resolve_internw0_model_config,
)
from loongforge.data.embodied.datasets.lerobot_dataset import (
    EpisodeRelativeObservationQuery,
    LeRobotV2Dataset,
    LeRobotV3Dataset,
    MultiLeRobotV2Dataset,
    MultiLeRobotV3Dataset,
)
from loongforge.models.embodied.composable.factory.internw0_delta.config import InternW0DeltaConfig
from loongforge.models.embodied.composable.streams.blocks import QwenVLEncoderConfig


class _IndexTransform:
    def __call__(self, sample):
        # Cache catalogs are indexed by the concatenated global sample number.
        sample["cache_lookup_index"] = int(sample["index"])
        sample["transform_count"] = sample.get("transform_count", 0) + 1
        return sample


def _v2(root, suite):
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    state_fields = {
        f"observation.states.{name}_state": {"dtype": "float32", "shape": [width]}
        for name, width in (("joint", 7), ("ee", 6), ("gripper", 2))
    }
    (root / "meta/info.json").write_text(json.dumps({"fps": 10, "chunks_size": 1000, "features": state_fields}))
    (root / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": f"task {suite}"}) + "\n")
    episodes = [{"episode_index": i, "length": 4} for i in range(2)]
    (root / "meta/episodes.jsonl").write_text("".join(json.dumps(ep) + "\n" for ep in episodes))
    for episode in range(2):
        pd.DataFrame(
            {
                "action": [np.full(7, suite + episode, np.float32)] * 4,
                "observation.state": [np.zeros(8, np.float32)] * 4,
                **{
                    key: [np.full(meta["shape"], suite + episode, np.float32)] * 4 for key, meta in state_fields.items()
                },
                "task_index": [0] * 4,
                "timestamp": np.arange(4) / 10,
                "frame_index": np.arange(4),
                "episode_index": [episode] * 4,
                "index": np.arange(4) + episode * 4,
            }
        ).to_parquet(root / f"data/chunk-000/episode_{episode:06d}.parquet")


def _v3(root, suite, *, fps=10, extra=False):
    features = {
        "action": {"dtype": "float32", "shape": (7,), "names": None},
        "observation.states.joint_state": {"dtype": "float32", "shape": (7,), "names": None},
        "observation.states.ee_state": {"dtype": "float32", "shape": (6,), "names": None},
        "observation.states.gripper_state": {"dtype": "float32", "shape": (2,), "names": None},
    }
    if extra:
        features["extra_feature"] = {"dtype": "float32", "shape": (1,), "names": None}
    dataset = LeRobotDataset.create(repo_id=f"toy/{root.name}", fps=fps, root=root, features=features, use_videos=False)
    for episode in range(2):
        for step in range(37):
            frame = {
                "action": np.full(7, suite + episode, np.float32),
                "observation.states.joint_state": np.full(7, step, np.float32),
                "observation.states.ee_state": np.zeros(6, np.float32),
                "observation.states.gripper_state": np.zeros(2, np.float32),
                "task": f"task {suite}",
            }
            if extra:
                frame["extra_feature"] = np.ones(1, np.float32)
            dataset.add_frame(frame)
        dataset.save_episode()
    dataset.finalize()


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    root = tmp_path_factory.mktemp("internw0-readers")
    for suite in range(2):
        _v2(root / f"v2/suite{suite}", suite)
        _v3(root / f"v3/suite{suite}", suite, extra=suite == 0)
    return root


def test_shared_v2_reader_preserves_child_index_after_transform(roots):
    dataset = MultiLeRobotV2Dataset(
        roots=[roots / "v2/suite0", roots / "v2/suite1"],
        transform=_IndexTransform(),
    )
    sample = dataset[8]
    assert sample["task"] == "task 1"
    assert int(sample["index"]) == sample["cache_lookup_index"] == 0
    assert sample["transform_count"] == 1
    assert "observation.state" in sample
    assert "observation.states.joint_state" not in sample


def test_internw0_v2_keeps_source_specific_state_components(tmp_path):
    _v2(tmp_path, 0)
    key = "observation.states.extra_state"
    meta = tmp_path / "meta/info.json"
    info = json.loads(meta.read_text())
    info["features"][key] = {"dtype": "float32", "shape": [1]}
    meta.write_text(json.dumps(info))
    table = tmp_path / "data/chunk-000/episode_000000.parquet"
    rows = pd.read_parquet(table)
    rows[key] = [[42.0]] * len(rows)
    rows.to_parquet(table)
    args = SimpleNamespace(dataset_path=str(tmp_path), streaming=False, lerobotdataset_version="v2.1",
                           video_backend="pyav")
    ds = build_internw0_delta_dataset(InternW0DeltaConfig(), InternW0DataConfig(), args)
    assert ds[0][key].tolist() == [42.0]

    # The same column may be present but undeclared in a different source.
    other = tmp_path / "other"
    _v2(other, 1)
    rows.to_parquet(other / "data/chunk-000/episode_000000.parquet")
    args.dataset_path = f"{tmp_path},{other}"
    multi = build_internw0_delta_dataset(InternW0DeltaConfig(), InternW0DataConfig(), args)
    assert multi[0][key].tolist() == [42.0]
    assert key not in multi[len(ds)]


def test_reader_reuses_resolved_geometry_and_rechecks_changed_inputs(roots, monkeypatch):
    calls = []
    build_spec = InternW0DeltaConfig.build_spec

    def counted(config):
        calls.append(config)
        return build_spec(config)

    monkeypatch.setattr(InternW0DeltaConfig, "build_spec", counted)
    args = SimpleNamespace(dataset_path=str(roots / "v2/suite0"), streaming=False,
                           lerobotdataset_version="v2.1", video_backend="pyav")
    data = InternW0DataConfig()
    config = resolve_internw0_model_config(args, InternW0DeltaConfig(), data)
    build_internw0_delta_dataset(config, data, args)
    assert calls == [config]
    with pytest.raises(ValueError, match="num_video_frames"):
        build_internw0_delta_dataset(config, replace(data, num_video_frames=5), args)
    changed = replace(config, geometry={"frame_height": 192})
    assert changed.input_geometry.frame_height == 192
    assert config.input_geometry.frame_height == 384


def test_v2_reader_retains_padding_for_samples_without_video_fields(roots):
    dataset = LeRobotV2Dataset(roots / "v2/suite0", observation_delta_indices=[-2, 0, 100])
    assert dataset[0]["image_is_pad"].tolist() == [True, False, True]
    assert dataset[3]["image_is_pad"].tolist() == [False, False, True]


@pytest.mark.parametrize("version", ["v2.0", "v2.1"])
def test_single_root_v2_exposes_the_internw0_state_fields(roots, version):
    args = SimpleNamespace(
        dataset_path=str(roots / "v2/suite1"),
        streaming=False,
        lerobotdataset_version=version,
        video_backend="pyav",
    )
    dataset = build_internw0_delta_dataset(InternW0DeltaConfig(), InternW0DataConfig(), args)
    sample = dataset[0]
    assert sample["observation.states.joint_state"].tolist() == [1.0] * 7
    assert sample["action"][0].tolist() == [1.0] * 7
    assert sample["action_is_pad"][:5].tolist() == [False, False, False, False, True]


@pytest.mark.parametrize("version", ["v2.0", "v2.1", "v3.0"])
def test_multi_root_transform_sees_global_cache_index_once(roots, version):
    directory = roots / ("v3" if version == "v3.0" else "v2")
    cfg = InternW0DataConfig(
        require_text_embedding_cache=False,
        normalization_mode="identity",
        require_libero_state_fields=True,
        memory_recent_offset=-32,
    )
    args = SimpleNamespace(
        dataset_path=f"{directory}/suite0,{directory}/suite1",
        streaming=False,
        lerobotdataset_version=version,
        video_backend="pyav",
    )
    dataset = build_internw0_delta_dataset(InternW0DeltaConfig(), cfg, args)
    dataset._transform = _IndexTransform()
    boundary = 74 if version == "v3.0" else 8
    assert len(dataset) == boundary * 2
    for index in (0, boundary - 1, boundary, boundary * 2 - 1):
        sample = dataset[index]
        assert sample["cache_lookup_index"] == int(sample["index"]) == index
        assert sample["transform_count"] == 1
        assert int(sample["dataset_index"]) == index // boundary
        assert sample["task"] == f"task {index // boundary}"
    if version == "v3.0":
        assert isinstance(dataset, MultiLeRobotV3Dataset)
        assert "extra_feature" in dataset.disabled_features
        assert "extra_feature" not in dataset[0]
        assert "observation.states.joint_state" in dataset.features
        assert "observation.states.joint_state" in dataset.stats
        assert set(dataset.stats["action"]) == set(dataset._datasets[0].meta.stats["action"])
    else:
        sample = dataset[boundary]
        for name, width in (("joint", 7), ("ee", 6), ("gripper", 2)):
            assert sample[f"observation.states.{name}_state"].tolist() == [1.0] * width


def test_official_v3_filtered_episode_keeps_absolute_index_for_memory_queries(roots):
    dataset = LeRobotV3Dataset(
        repo_id="toy/suite0", root=roots / "v3/suite0", action_horizon=2, episodes=[1], video_backend="pyav"
    )
    query = EpisodeRelativeObservationQuery(_InternW0EpisodeQuery(tuple(range(0, 33, 4)), recent_lag=32))
    owner = SimpleNamespace(meta=SimpleNamespace(episodes=dataset.meta.episodes, video_keys=["camera"]))
    assert len(dataset) == 37
    for local, recent, pad in ((31, 37, True), (32, 37, False), (33, 38, False)):
        sample = dataset[local]
        assert int(sample["index"]) == 37 + local
        assert int(sample["episode_index"]) == 1
        indices, padding = query.query_v3(owner, int(sample["index"]), int(sample["episode_index"]))
        assert indices["camera"][:3] == [37, recent, 37 + local]
        assert padding["camera_is_pad"][:3] == [False, pad, False]
        assert bool(sample["action_is_pad"].any()) is False


def test_episode_query_includes_embedded_image_cameras():
    dataset = SimpleNamespace(
        meta=SimpleNamespace(
            episodes=[{"dataset_from_index": 100, "dataset_to_index": 200}],
            camera_keys=["observation.images.image"],
            video_keys=[],
        )
    )
    query = EpisodeRelativeObservationQuery(_InternW0EpisodeQuery(tuple(range(0, 33, 4)), recent_lag=32))
    indices, padding = query.query_v3(dataset, 132, 0)
    assert indices["observation.images.image"][:3] == [100, 100, 132]
    assert padding["observation.images.image_is_pad"][:3] == [False, False, False]


def test_timestamps_include_image_and_video_features():
    from loongforge.data.embodied.internw0_delta.internw0_delta_dataset import _build_internw0_delta_timestamps

    offsets = [-8, -32, *range(0, 33, 4)]
    dataset = SimpleNamespace(_strategy_kwargs={"observation_frame_offsets": offsets}, _action_horizon=32)
    result = _build_internw0_delta_timestamps(
        dataset,
        {
            "features": {
                "observation.images.image": {"dtype": "image"},
                "observation.images.wrist_image": {"dtype": "video"},
            }
        },
        10,
    )
    assert result["observation.images.image"] == result["observation.images.wrist_image"] == [i / 10 for i in offsets]


def test_v3_hook_replaces_embedded_image_indices(monkeypatch):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotV3Dataset.__new__(LeRobotV3Dataset)
    dataset.meta = SimpleNamespace(
        episodes=[{"dataset_from_index": 100, "dataset_to_index": 200}],
        camera_keys=["observation.images.image"],
        video_keys=[],
    )
    query = EpisodeRelativeObservationQuery(_InternW0EpisodeQuery(tuple(range(0, 33, 4)), recent_lag=32))
    dataset._observation_query_fn = query.query_v3
    monkeypatch.setattr(LeRobotDataset, "_get_query_indices", lambda self, a, e: ({"action": [a]}, {}))
    indices, padding = dataset._get_query_indices(132, 0)
    assert indices["action"] == [132]
    assert indices["observation.images.image"][:3] == [100, 100, 132]
    assert padding["observation.images.image_is_pad"].tolist()[:3] == [False, False, False]


@pytest.mark.parametrize("step,length,indices,padding", (
    (0, 3, [0, 0, 0] + [2] * 8, [False, True, False] + [True] * 8),
    (31, 100, [0, 0, 31, 35, 39, 43, 47, 51, 55, 59, 63], [False, True] + [False] * 9),
    (32, 100, [0, 0, 32, 36, 40, 44, 48, 52, 56, 60, 64], [False] * 11),
    (33, 70, [0, 1, 33, 37, 41, 45, 49, 53, 57, 61, 65], [False] * 11),
))
def test_episode_queries_preserve_memory_boundaries_and_absolute_ranges(step, length, indices, padding):
    query = EpisodeRelativeObservationQuery(_InternW0EpisodeQuery(tuple(range(0, 33, 4)), recent_lag=32))
    assert query.query_v2(None, step, step, length) == (indices, padding)
    dataset = SimpleNamespace(meta=SimpleNamespace(
        episodes=[{"dataset_from_index": 100, "dataset_to_index": 100 + length}],
        video_keys=["observation.images.camera"]))
    actual, padded = query.query_v3(dataset, step + 100, 0)
    assert actual["observation.images.camera"] == [100 + index for index in indices]
    assert padded["observation.images.camera_is_pad"] == padding


def test_anchor_order_validation_only_applies_to_relative_sampler():
    InternW0DataConfig(memory_recent_offset=-32, episode_aware_sampling=True)
    with pytest.raises(ValueError, match="earlier"):
        InternW0DataConfig(memory_recent_offset=-32, episode_aware_sampling=False)


def _per_camera_query(_episode_index: int, step_idx: int, episode_length: int):
    return (
        {"cam_a": [0, min(step_idx + 1, episode_length - 1)]},
        {"cam_a": [False, step_idx + 1 >= episode_length]},
    )


def test_v2_dataset_explicit_state_keys_and_observation_query_without_delta_indices(roots):
    query = EpisodeRelativeObservationQuery(_InternW0EpisodeQuery(tuple(range(0, 5, 2)), recent_lag=2))
    dataset = LeRobotV2Dataset(
        roots / "v2/suite1",
        observation_delta_indices=None,
        observation_query_fn=query.query_v2,
        state_keys=("observation.state", "observation.states.joint_state"),
    )
    sample = dataset[0]
    assert "image_is_pad" in sample
    assert sample["image_is_pad"].tolist() == [False, True, False, False, True]
    assert sample["observation.states.joint_state"].tolist() == [1.0] * 7


def test_episode_relative_observation_query_is_picklable_and_supports_v3_per_camera_override():
    import pickle

    from loongforge.data.embodied.datasets.lerobot_dataset import EpisodeRelativeObservationQuery

    shared = EpisodeRelativeObservationQuery(_InternW0EpisodeQuery((0, 4), recent_lag=2))
    restored_v2 = pickle.loads(pickle.dumps(shared.query_v2))
    restored_v3 = pickle.loads(pickle.dumps(shared.query_v3))
    assert restored_v2(None, 0, 1, 5) == ([0, 0, 1, 4], [False, True, False, True])

    per_cam = pickle.loads(pickle.dumps(EpisodeRelativeObservationQuery(_per_camera_query)))
    owner = SimpleNamespace(
        meta=SimpleNamespace(
            episodes=[{"dataset_from_index": 50, "dataset_to_index": 55}],
            camera_keys=["cam_a", "cam_b"],
        )
    )
    indices, padding = per_cam.query_v3(owner, 54, 0)
    assert indices == {"cam_a": [50, 54]}
    assert padding == {"cam_a_is_pad": [False, True]}
    v3_indices, v3_padding = restored_v3(owner, 51, 0)
    assert v3_indices == {"cam_a": [50, 50, 51, 54], "cam_b": [50, 50, 51, 54]}
    assert v3_padding == {"cam_a_is_pad": [False, True, False, True], "cam_b_is_pad": [False, True, False, True]}


def test_v3_rejects_state_action_query_fn_explicitly(roots):
    from loongforge.data.embodied.datasets.lerobot_dataset import _build_lerobot_dataset

    dummy = lambda *args, **kwargs: {}
    with pytest.raises(ValueError, match="state_action_query_fn"):
        LeRobotV3Dataset(repo_id="toy/suite0", root=roots / "v3/suite0", state_action_query_fn=dummy)
    with pytest.raises(ValueError, match="state_action_query_fn"):
        MultiLeRobotV3Dataset(repo_ids=["suite0"], root=roots / "v3", state_action_query_fn=dummy)
    with pytest.raises(ValueError, match="state_action_query_fn"):
        _build_lerobot_dataset(
            repo_id="toy/suite0",
            root=roots / "v3/suite0",
            lerobotdataset_version="v3.0",
            state_action_query_fn=dummy,
        )


@pytest.mark.parametrize("recipe", ("ebench", "robotwin", "robodojo", "ebench_joint_ee"))
def test_native_posttrain_validates_vlm_source_and_window(recipe):
    cfg = InternW0DeltaConfig(action_vlm_context_width=4)
    data = InternW0DataConfig(
        native_posttrain_recipe=recipe, native_posttrain_augmentation=False,
        norm_stats_path="stats.json", require_vlm_cache=False,
    )
    with pytest.raises(ValueError, match="vlm_cache_dir"):
        resolve_internw0_model_config(None, cfg, data)
    cached = replace(data, vlm_cache_dir="features")
    resolve_internw0_model_config(None, cfg, cached)
    resolve_internw0_model_config(None, replace(cfg, action_vlm_encoder=QwenVLEncoderConfig(model_path="test/model")), data)
    with pytest.raises(ValueError, match="num_video_frames"):
        resolve_internw0_model_config(None, cfg, replace(cached, num_video_frames=5))
    # Inline inputs can be supplied directly, but the native v2 reader needs a cache directory.
    required = replace(data, require_vlm_cache=True)
    resolve_internw0_model_config(None, cfg, required)
    args = SimpleNamespace(streaming=False, lerobotdataset_version="v2.1")
    with pytest.raises(ValueError, match="vlm_cache_dir"):
        resolve_internw0_model_config(args, cfg, required)
    resolve_internw0_model_config(args, cfg, replace(required, vlm_cache_dir="features"))


@pytest.mark.parametrize("version", ("v2.0", "v2.1"))
def test_libero_v2_requires_external_vlm_cache_for_cache_only_inputs(version):
    cfg = InternW0DeltaConfig(action_vlm_context_width=4, action_vlm_encoder=QwenVLEncoderConfig(model_path="test/model"))
    data = InternW0DataConfig(native_posttrain_recipe="libero", libero_augmentation=False, require_vlm_cache=True)
    args = SimpleNamespace(streaming=False, lerobotdataset_version=version)
    with pytest.raises(ValueError, match="vlm_cache_dir"):
        resolve_internw0_model_config(args, cfg, data)
    valid = resolve_internw0_model_config(args, cfg, replace(data, vlm_cache_dir="features"))
    assert not valid.has_online_vlm
    assert resolve_internw0_model_config(args, cfg, replace(data, require_vlm_cache=False)).has_online_vlm
    args.lerobotdataset_version = "v3.0"
    resolve_internw0_model_config(args, cfg, data)


@pytest.mark.parametrize("recipe", [None, "libero"])
def test_legacy_aggregate_frame_count_fails_before_dataset_access(recipe):
    from loongforge.data.embodied.internw0_delta.transforms.data_configuration_internw0_delta import (
        validate_internw0_runtime_config,
    )

    cfg = InternW0DeltaConfig(geometry={"num_frames": 17})
    with pytest.raises(ValueError, match=r"num_frames.*17.*num_video_frames.*9"):
        validate_internw0_runtime_config(None, cfg, InternW0DataConfig(native_posttrain_recipe=recipe))


def test_lightweight_read_source_tasks_and_pure_runtime_validator(roots):
    from loongforge.data.embodied.internw0_delta.transforms.data_configuration_internw0_delta import (
        validate_internw0_runtime_config,
    )
    from loongforge.data.embodied.datasets.lerobot_metadata import read_source_tasks

    assert read_source_tasks(roots / "v2/suite0", "v2.1") == {0: "task 0"}

    model_cfg = InternW0DeltaConfig()
    pretrain_cfg = InternW0DataConfig(native_pretrain=True)
    # Pretrain resolves per-source version from manifest, so CLI lerobotdataset_version is allowed.
    validate_internw0_runtime_config(
        SimpleNamespace(streaming=False, lerobotdataset_version="v3.0"), model_cfg, pretrain_cfg
    )
    with pytest.raises(ValueError, match="num_video_frames"):
        validate_internw0_runtime_config(None, model_cfg, replace(pretrain_cfg, num_video_frames=5))
    with pytest.raises(ValueError, match="action_horizon"):
        validate_internw0_runtime_config(None, replace(model_cfg, geometry={"action_horizon": 16}), pretrain_cfg)
    with pytest.raises(ValueError, match="map-style"):
        validate_internw0_runtime_config(
            SimpleNamespace(streaming=True, lerobotdataset_version="v3.0"), model_cfg, pretrain_cfg
        )
    bimanual_cfg = InternW0DataConfig(native_posttrain_recipe="robotwin", norm_stats_path="/nonexistent/stats.json")
    with pytest.raises(ValueError, match="v2 reader"):
        validate_internw0_runtime_config(
            SimpleNamespace(streaming=False, lerobotdataset_version="v3.0"), model_cfg, bimanual_cfg
        )


@pytest.mark.parametrize("fps", [(10, 20), (20, 10)])
def test_multi_v3_default_action_window_keeps_consecutive_frames(tmp_path, fps):
    for suite, rate in enumerate(fps):
        _v3(tmp_path / f"suite{suite}", suite, fps=rate)
    ds = MultiLeRobotV3Dataset(["suite0", "suite1"], tmp_path, video_backend="pyav", action_horizon=4)
    for child, rate in zip(ds._datasets, fps, strict=True):
        assert child.delta_indices["action"] == [0, 1, 2, 3]
        assert child.delta_timestamps["action"] == [i / rate for i in range(4)]


def test_multi_v3_uses_each_sources_frame_rate_without_episode_queries(tmp_path):
    for suite, fps in enumerate((10, 20)):
        _v3(tmp_path / f"suite{suite}", suite, fps=fps)
    args = SimpleNamespace(
        dataset_path=f"{tmp_path}/suite0,{tmp_path}/suite1",
        streaming=False,
        lerobotdataset_version="v3.0",
        video_backend="pyav",
    )
    config = InternW0DataConfig(episode_aware_sampling=False)
    ds = build_internw0_delta_dataset(InternW0DeltaConfig(), config, args)
    assert [child.delta_timestamps["action"][1] for child in ds._datasets] == [0.1, 0.05]
    assert [child.delta_indices["action"][1] for child in ds._datasets] == [1, 1]


@pytest.mark.parametrize("with_observations", [False, True])
def test_multi_v3_default_preserves_parent_hook_and_quantiles(roots, with_observations):
    owners = []

    def timestamps(dataset, info, fps):
        owners.append(dataset)
        dataset.bounds = 10
        return {"action": [0.0, 1 / fps]}

    ds = MultiLeRobotV3Dataset(
        ["suite0", "suite1"], roots / "v3", action_horizon=2, video_backend="pyav",
        delta_timestamps_fn=timestamps, length_fn=lambda dataset: dataset.bounds,
        observation_query_fn=(lambda *_: ({}, {})) if with_observations else None,
    )
    assert owners == [ds] and len(ds) == 10
    assert all(child.delta_timestamps["action"] == [0.0, 0.1] for child in ds._datasets)
    assert ds._strategy_kwargs["action_horizon"] == 2
    assert set(ds.stats["action"]) == set(ds._datasets[0].meta.stats["action"])


def test_multi_v3_custom_reader_and_per_source_tolerance(roots):
    class Reader(LeRobotV3Dataset):
        pass

    ds = MultiLeRobotV3Dataset(["suite0", "suite1"], roots / "v3", video_backend="pyav",
                               tolerances_s={"suite1": 0.002}, dataset_cls=Reader)
    assert all(isinstance(child, Reader) for child in ds._datasets)
    assert [child.tolerance_s for child in ds._datasets] == [1e-4, 0.002]


def test_multi_v3_handles_empty_partial_episodes_positional_arg_and_root_transform(roots):
    # Empty dict and partial episode mappings leave unlisted sources unfiltered.
    ds_empty = MultiLeRobotV3Dataset(["suite0", "suite1"], roots / "v3", {})
    assert len(ds_empty) == 148
    ds_partial = MultiLeRobotV3Dataset(
        repo_ids=["suite0", "suite1"], root=roots / "v3", episodes={"suite0": [0]},
    )
    assert len(ds_partial) == 37 + 74

    # MultiLeRobotV3Dataset always runs transform at root after disabled_features
    # filtering and dataset_index injection; rewrite_global_index controls index.
    seen_extra: list[bool] = []
    seen_ds_index: list[bool] = []

    def inspect_transform(sample):
        seen_extra.append("extra_feature" in sample)
        seen_ds_index.append("dataset_index" in sample)
        return _IndexTransform()(sample)

    ds_local = MultiLeRobotV3Dataset(
        repo_ids=["suite0", "suite1"],
        root=roots / "v3",
        transform=inspect_transform,
        rewrite_global_index=False,
    )
    sample_local = ds_local[0]
    assert sample_local["transform_count"] == 1
    assert seen_extra == [False] and seen_ds_index == [True]
    assert ds_local[74]["cache_lookup_index"] == int(ds_local[74]["index"]) == 0

    ds_global = MultiLeRobotV3Dataset(
        repo_ids=["suite0", "suite1"],
        root=roots / "v3",
        transform=_IndexTransform(),
        rewrite_global_index=True,
    )
    sample_global = ds_global[74]
    assert sample_global["transform_count"] == 1
    assert sample_global["cache_lookup_index"] == int(sample_global["index"]) == 74


def test_episode_relative_observation_query_validates_lengths_and_avoids_aliasing():
    bad = EpisodeRelativeObservationQuery(lambda _ep, _step, _len: ([0, 1], [False]))
    with pytest.raises(ValueError, match="length mismatch"):
        bad.query_v2(None, 0, 0, 4)

    bad_map = EpisodeRelativeObservationQuery(lambda _ep, _step, _len: ([0, 1], {"cam": [False, False]}))
    with pytest.raises(TypeError, match="flat"):
        bad_map.query_v2(None, 0, 0, 4)

    missing_pad = EpisodeRelativeObservationQuery(lambda _ep, _step, _len: ({"cam_a": [0]}, {}))
    owner = SimpleNamespace(
        meta=SimpleNamespace(
            episodes=[{"dataset_from_index": 0, "dataset_to_index": 4}],
            camera_keys=["cam_a", "cam_b"],
        )
    )
    with pytest.raises(KeyError, match="missing padding entry"):
        missing_pad.query_v3(owner, 1, 0)

    shared = EpisodeRelativeObservationQuery(_InternW0EpisodeQuery((0, 2), recent_lag=1))
    indices, padding = shared.query_v3(owner, 1, 0)
    assert indices["cam_a"] is not indices["cam_b"]
    assert padding["cam_a_is_pad"] is not padding["cam_b_is_pad"]


def test_fastwam_precompute_discovers_v3_and_mixed_roots(roots, tmp_path):
    from loongforge.data.embodied.fastwam.transforms.precompute_text_embeds import _tasks_from_lerobot_root

    assert _tasks_from_lerobot_root(roots / "v3/suite0") == ["task 0"]
    assert _tasks_from_lerobot_root(roots / "v3") == ["task 0", "task 1"]
    (tmp_path / "a").symlink_to(roots / "v2/suite0", target_is_directory=True)
    (tmp_path / "b").symlink_to(roots / "v3/suite1", target_is_directory=True)
    assert _tasks_from_lerobot_root(tmp_path) == ["task 0", "task 1"]


def test_fastwam_prompt_file_skips_blank_aliases_without_changing_prompt_hashes(tmp_path):
    from loongforge.data.embodied.fastwam.transforms.precompute_text_embeds import _tasks_from_file

    path = tmp_path / "prompts.jsonl"
    rows = [{"task": "   ", "instruction": " pick cup "}, "place cup", {"text": "  "}]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert _tasks_from_file(path) == [" pick cup ", "place cup"]


def test_fastwam_precompute_preserves_task_aliases_order_and_whitespace(tmp_path):
    from loongforge.data.embodied.fastwam.transforms.precompute_text_embeds import _tasks_from_lerobot_root

    rows = [
        {"task_index": 3, "language_instruction": "pick cup"},
        {"task_index": 1, "description": " turn cup "},
        {"task_index": 2, "__index_level_0__": "wash cup"},
        {"task_index": 0, "task": "  ", "instruction": "dry cup"},
        {"task_index": 4, "task": "place cup"},
    ]
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert _tasks_from_lerobot_root(tmp_path) == ["dry cup", " turn cup ", "wash cup", "pick cup", "place cup"]


def test_read_source_task_texts_and_fastwam_precompute_handle_unindexed_jsonl(tmp_path):
    from loongforge.data.embodied.fastwam.transforms.precompute_text_embeds import _tasks_from_lerobot_root
    from loongforge.data.embodied.datasets.lerobot_metadata import read_source_task_texts

    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "tasks.jsonl").write_text(
        json.dumps({"task": "pick up the mug"}) + "\n" + json.dumps({"instruction": "place on table"}) + "\n",
        encoding="utf-8",
    )
    assert read_source_task_texts(tmp_path) == ["pick up the mug", "place on table"]
    assert _tasks_from_lerobot_root(tmp_path) == ["pick up the mug", "place on table"]


def test_text_precompute_uses_selected_encoder_id_without_an_explicit_tag(tmp_path, monkeypatch):
    from loongforge.data.embodied.internw0_delta import precompute_text_embeds as tool

    _v2(tmp_path, 0)
    prompt = tool.format_robot_prompt("task 0")
    target = tool.cache_path(tmp_path, prompt, 2, "wan21i2v14b480p")
    target.touch()
    monkeypatch.setattr(sys, "argv", [
        "precompute_text_embeds", "--dataset-root", str(tmp_path), "--output-dir", str(tmp_path),
        "--context-len", "2", "--model-id", "Wan-AI/Wan2.1-I2V-14B-480P", "--check-only",
    ])
    tool.main()
    assert not tool.cache_path(tmp_path, prompt, 2, "wan22ti2v5b").exists()


def test_text_precompute_requires_the_exact_destination_tag(tmp_path, monkeypatch):
    from loongforge.data.embodied.vpp2.transforms.vpp2_transform import VPP2KeyMappingTransform
    from loongforge.data.embodied.internw0_delta import precompute_text_embeds as tool

    _v2(tmp_path, 0)
    prompt = tool.format_robot_prompt("task 0")
    old = tool.cache_path(tmp_path, prompt, 2, "wan22ti2v5b")
    old.write_bytes(b"previous encoder")
    args = ["precompute_text_embeds", "--dataset-root", str(tmp_path), "--output-dir", str(tmp_path),
            "--context-len", "2", "--cache-tag", "custom", "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", [*args, "--check-only"])
    with pytest.raises(SystemExit) as missing:
        tool.main()
    assert missing.value.code == 1
    monkeypatch.setattr("loongforge.data.embodied.fastwam.transforms.precompute_text_embeds._load_text_encoder",
                        lambda *args: (None, None))
    monkeypatch.setattr("loongforge.data.embodied.fastwam.transforms.precompute_text_embeds._encode_batch",
                        lambda *args: (torch.ones(1, 2, 3), torch.ones(1, 2, dtype=torch.bool)))
    monkeypatch.setattr(sys, "argv", args)
    tool.main()
    monkeypatch.setattr(sys, "argv", [*args, "--check-only"])
    tool.main()
    reader = VPP2KeyMappingTransform(context_len=2, text_embedding_cache_dir=str(tmp_path),
                                    text_embedding_cache_tag="custom")
    assert reader._load_context(prompt)[0].shape == (2, 3)
    assert old.read_bytes() == b"previous encoder"


def test_custom_posttrain_prompt_matches_offline_cache_key(tmp_path):
    from loongforge.data.embodied.internw0_delta.transforms.internw0_delta_transform import (
        InternW0KeyMappingTransform,
    )
    from loongforge.data.embodied.internw0_delta.precompute_text_embeds import _source_prompts, cache_path

    _v2(tmp_path, 0)
    template = "{{robot}} Task: {task}."
    args = SimpleNamespace(manifest=None, dataset_root=[tmp_path], prompt_template=template,
                           output_dir=tmp_path, cache_tag="tag")
    prompt, directory, tag = next(_source_prompts(args))
    model = InternW0DeltaConfig()
    cfg = InternW0DataConfig(prompt_template=template, text_embedding_cache_dir=str(directory),
                            text_embedding_cache_tag=tag)
    transform = InternW0KeyMappingTransform(model, cfg)
    task = LeRobotV2Dataset(tmp_path, action_horizon=1)[0]["task"]
    assert transform._prompt({"task": task}) == prompt == "{robot} Task: task 0."
    path = cache_path(directory, prompt, 128, tag)
    torch.save({"context": torch.ones(128, 4096), "mask": torch.ones(128, dtype=torch.bool)}, path)
    context, mask = transform._feature_cache.load_text(
        transform._prompt({"task": task}), length=128, width=4096, encoder_id="other",
    )
    assert mask.all() and context.eq(1).all()


def test_posttrain_text_cache_hashes_the_same_untrimmed_prompt_as_the_reader(tmp_path):
    from loongforge.data.embodied.fastwam.transforms.fastwam_transform import FastWAMKeyMappingTransform
    from loongforge.data.embodied.fastwam.transforms.precompute_text_embeds import (
        _format_prompt, _tasks_from_lerobot_root,
    )
    from loongforge.data.embodied.datasets.lerobot_metadata import read_source_tasks
    from loongforge.data.embodied.internw0_delta.precompute_text_embeds import DEFAULT_PROMPT, _source_prompts

    _v2(tmp_path, 0)
    rows = [{"task_index": 0, "task": "  pick up cup  "}, {"task_index": 1, "task": "   "}]
    (tmp_path / "meta/tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    sample = LeRobotV2Dataset(tmp_path, action_horizon=1)[0]
    expected = FastWAMKeyMappingTransform()._build_prompt(sample)
    assert [_format_prompt(task) for task in _tasks_from_lerobot_root(tmp_path)] == [expected]
    args = SimpleNamespace(manifest=None, dataset_root=[tmp_path], prompt_template=DEFAULT_PROMPT,
                           output_dir=tmp_path, cache_tag="tag")
    assert list(_source_prompts(args)) == [(expected, tmp_path, "tag")]
    # Native pretraining normalizes task strings before applying its source template.
    assert read_source_tasks(tmp_path, "v2.1") == {0: "pick up cup"}
