# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Native v2/v3 queries, multi-root indices and reader integration."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from loongforge.embodied.data.datasets.internw0_delta.internw0_delta_dataset import (
    _InternW0EpisodeQuery,
    build_internw0_delta_dataset,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.data_configuration_internw0_delta import (
    InternW0DataConfig,
)
from loongforge.embodied.data.datasets.lerobot_dataset import (
    LeRobotV2Dataset,
    LeRobotV3Dataset,
    MultiLeRobotV2Dataset,
    MultiLeRobotV3Dataset,
)
from loongforge.embodied.model.arch.factory.internw0_delta.config import InternW0DeltaConfig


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


def _v3(root, suite, *, extra=False):
    features = {
        "action": {"dtype": "float32", "shape": (7,), "names": None},
        "observation.states.joint_state": {"dtype": "float32", "shape": (7,), "names": None},
        "observation.states.ee_state": {"dtype": "float32", "shape": (6,), "names": None},
        "observation.states.gripper_state": {"dtype": "float32", "shape": (2,), "names": None},
    }
    if extra:
        features["extra_feature"] = {"dtype": "float32", "shape": (1,), "names": None}
    dataset = LeRobotDataset.create(repo_id=f"toy/{root.name}", fps=10, root=root, features=features, use_videos=False)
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
    else:
        sample = dataset[boundary]
        for name, width in (("joint", 7), ("ee", 6), ("gripper", 2)):
            assert sample[f"observation.states.{name}_state"].tolist() == [1.0] * width


def test_official_v3_filtered_episode_keeps_absolute_index_for_memory_queries(roots):
    dataset = LeRobotV3Dataset(
        repo_id="toy/suite0", root=roots / "v3/suite0", action_horizon=2, episodes=[1], video_backend="pyav"
    )
    query = _InternW0EpisodeQuery(tuple(range(0, 33, 4)), recent_lag=32)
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
    query = _InternW0EpisodeQuery(tuple(range(0, 33, 4)), recent_lag=32)
    indices, padding = query.query_v3(dataset, 132, 0)
    assert indices["observation.images.image"][:3] == [100, 100, 132]
    assert padding["observation.images.image_is_pad"][:3] == [False, False, False]


def test_timestamps_include_image_and_video_features():
    from loongforge.embodied.data.datasets.internw0_delta.internw0_delta_dataset import _build_internw0_delta_timestamps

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
    query = _InternW0EpisodeQuery(tuple(range(0, 33, 4)), recent_lag=32)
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
    query = _InternW0EpisodeQuery(tuple(range(0, 33, 4)), recent_lag=32)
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
