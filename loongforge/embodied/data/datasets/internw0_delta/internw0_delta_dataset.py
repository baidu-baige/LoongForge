# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LeRobot dataset strategy for the native InternW0-Delta data contract."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from lerobot.datasets.lerobot_dataset import MultiLeRobotDataset

from loongforge.embodied.data.datasets.compute_stats import aggregate_stats
from loongforge.embodied.data.datasets.lerobot_dataset import (
    LeRobotV2Dataset,
    LeRobotV3Dataset,
    MultiLeRobotV2Dataset,
    MultiLeRobotV3Dataset,
    _build_lerobot_dataset,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _InternW0EpisodeQuery:
    """Build the community anchor/recent/window query for one sample."""

    window_frame_offsets: tuple[int, ...]
    recent_lag: int

    def _layout(
        self,
        step_idx: int,
        episode_length: int,
    ) -> tuple[list[int], list[bool]]:
        if episode_length <= 0:
            raise ValueError("InternW0 episodes must contain at least one frame")
        step_idx = int(step_idx)
        episode_length = int(episode_length)
        anchor_index = 0
        recent_is_real = step_idx >= self.recent_lag
        recent_index = step_idx - self.recent_lag if recent_is_real else 0
        window_indices = [min(max(step_idx + offset, 0), episode_length - 1) for offset in self.window_frame_offsets]
        window_is_pad = [
            step_idx + offset < 0 or step_idx + offset >= episode_length for offset in self.window_frame_offsets
        ]
        return (
            [anchor_index, recent_index, *window_indices],
            [False, not recent_is_real, *window_is_pad],
        )

    def query_v2(
        self, _dataset: Any, _episode_index: int, step_idx: int, episode_length: int,
    ) -> tuple[list[int], list[bool]]:
        """Return frame indices relative to the v2 episode."""
        return self._layout(step_idx, episode_length)

    def query_v3(
        self, dataset: Any, abs_idx: int, episode_index: int,
    ) -> tuple[dict[str, list[int]], dict[str, list[bool]]]:
        """Return absolute frame indices and padding for each v3 camera."""
        episode = dataset.meta.episodes[int(episode_index)]
        episode_start = int(episode["dataset_from_index"])
        episode_end = int(episode["dataset_to_index"])
        relative_indices, padding = self._layout(int(abs_idx) - episode_start, episode_end - episode_start)
        indices = [episode_start + value for value in relative_indices]
        camera_keys = getattr(dataset.meta, "camera_keys", None)
        if camera_keys is None:
            camera_keys = dataset.meta.video_keys
        return (
            {key: indices for key in camera_keys},
            {f"{key}_is_pad": padding for key in camera_keys},
        )


def _build_internw0_delta_timestamps(
    dataset: Any,
    info: dict[str, Any],
    fps: int,
) -> dict[str, list[float]]:
    """Build one action chunk and the anchor/recent/window RGB sample."""
    offsets = list(dataset._strategy_kwargs["observation_frame_offsets"])
    timestamps: dict[str, list[float]] = {"action": [index / fps for index in range(dataset._action_horizon)]}
    if dataset._strategy_kwargs.get("query_proprio_window"):
        for key in info.get("features", {}):
            if key == "observation.state" or key.startswith("observation.states."):
                timestamps[key] = list(timestamps["action"])
    image_keys = [key for key, value in info.get("features", {}).items() if value.get("dtype") in {"video", "image"}]
    for key in image_keys:
        timestamps[key] = [offset / fps for offset in offsets]
    return timestamps


class _InternW0V2Dataset(LeRobotV2Dataset):
    """Read the raw state components needed by the InternW0 transform."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._state_keys += tuple(
            key for key in self.info.get("features", {}) if key.startswith("observation.states.")
        )


class _InternW0MultiV2Dataset(MultiLeRobotV2Dataset):
    """Apply cache lookups only after assigning the concatenated global index."""

    _dataset_cls = _InternW0V2Dataset

    def __init__(self, *args, transform=None, **kwargs):
        self._internw0_transform = transform
        super().__init__(*args, transform=None, **kwargs)

    @property
    def _transform(self):
        return self._internw0_transform

    @_transform.setter
    def _transform(self, value):
        self._internw0_transform = value

    def __getitem__(self, index):
        dataset_index, local_index = self._locate_index(index)
        sample = self._datasets[dataset_index][local_index]
        sample["dataset_index"] = torch.tensor(dataset_index, dtype=torch.int64)
        sample["index"] = torch.tensor(index, dtype=torch.int64)
        return self._transform(sample) if self._transform is not None else sample


class _InternW0MultiV3Dataset(MultiLeRobotV3Dataset):
    """Build each source's temporal queries using its own metadata and FPS."""

    def __init__(
        self, *, repo_ids, root, action_horizon, video_backend,
        observation_query_fn, observation_frame_offsets, query_proprio_window,
    ):
        self.repo_ids = repo_ids
        self.root = root
        self._transform = None
        self._length_fn = None
        self.tolerances_s = dict.fromkeys(repo_ids, 1e-4)
        self._datasets = [
            LeRobotV3Dataset(
                repo_id=repo_id,
                root=root / repo_id,
                action_horizon=action_horizon,
                video_backend=video_backend,
                delta_timestamps_fn=_build_internw0_delta_timestamps,
                observation_query_fn=observation_query_fn,
                observation_frame_offsets=observation_frame_offsets,
                query_proprio_window=query_proprio_window,
            )
            for repo_id in repo_ids
        ]
        feature_sets = [set(dataset.features) for dataset in self._datasets]
        common = set.intersection(*feature_sets)
        if not common:
            raise RuntimeError("InternW0 v3 datasets must have at least one common feature")
        self.disabled_features = set.union(*feature_sets) - common
        if self.disabled_features:
            logger.warning("Disabled non-shared dataset features: %s", sorted(self.disabled_features))
        self.image_transforms = None
        self.delta_timestamps = self._datasets[0].delta_timestamps
        self.stats = aggregate_stats([dataset.meta.stats for dataset in self._datasets])

    def __getitem__(self, index):
        sample = MultiLeRobotDataset.__getitem__(self, index)
        sample["index"] = torch.tensor(index, dtype=torch.int64)
        return self._transform(sample) if self._transform is not None else sample


def build_internw0_delta_dataset(model_cfg, data_cfg, training_args):
    """Build the native InternW0 reader with its full temporal sample."""
    if data_cfg.native_pretrain:
        from .pretrain_dataset import build_internw0_pretrain_dataset

        return build_internw0_pretrain_dataset(model_cfg, data_cfg, training_args)
    dataset_path = training_args.dataset_path
    if not dataset_path:
        raise ValueError("Must specify --dataset-path")
    if training_args.streaming:
        raise ValueError(
            "internw0_delta requires map-style sampling because anchor/recent "
            "frames and their padding masks are part of one sample"
        )

    roots = [Path(item.strip()) for item in str(dataset_path).split(",") if item.strip()]
    if not roots:
        raise ValueError("internw0_delta requires at least one dataset root")

    geometry = model_cfg.build_spec().geometry
    ratio = geometry.action_video_freq_ratio
    window_offsets = tuple(range(0, data_cfg.num_video_frames * ratio, ratio))
    offsets = [data_cfg.memory_anchor_offset, data_cfg.memory_recent_offset, *window_offsets]
    observation_query = (
        _InternW0EpisodeQuery(
            window_frame_offsets=window_offsets,
            recent_lag=-data_cfg.memory_recent_offset,
        )
        if data_cfg.episode_aware_sampling
        else None
    )
    version = training_args.lerobotdataset_version
    if data_cfg.require_libero_state_fields:
        if not data_cfg.episode_aware_sampling or -data_cfg.memory_recent_offset != geometry.action_horizon:
            raise ValueError("InternW0 LIBERO recent offset must match action_horizon with episode-aware sampling")
        if window_offsets[-1] != geometry.action_horizon:
            raise ValueError(
                "InternW0 LIBERO video window must cover model.geometry.action_horizon. "
                f"Got last video offset {window_offsets[-1]} and action_horizon {geometry.action_horizon}."
            )
    state_action_query = None
    episodes = None
    if data_cfg.uses_bimanual_fields:
        from .transforms.posttrain_fields import InternW0PosttrainFields

        if version not in ("v2.0", "v2.1"):
            raise ValueError("InternW0 native posttrain field layouts currently require a v2 reader")
        state_action_query = InternW0PosttrainFields(data_cfg.native_posttrain_recipe, data_cfg.norm_stats_path)
        if data_cfg.native_posttrain_recipe == "robotwin" and data_cfg.robotwin_clean_episodes:
            selected = set()
            for root in roots:
                with (root / "meta" / "episodes.jsonl").open(encoding="utf-8") as handle:
                    selected.update(
                        entry["episode_index"]
                        for entry in map(json.loads, (line for line in handle if line.strip()))
                        if entry["episode_index"] % 550 < 50
                    )
            episodes = sorted(selected)
            if not episodes:
                raise ValueError("InternW0 RoboTwin episode selection has no clean episodes")
    elif data_cfg.native_posttrain_recipe == "libero":
        from .transforms.posttrain_fields import LiberoStateActionQuery

        state_action_query = LiberoStateActionQuery()
    if version in ("v2.0", "v2.1"):
        query_v2 = observation_query.query_v2 if observation_query is not None else None
        if len(roots) == 1:
            dataset = _InternW0V2Dataset(
                root=roots[0],
                action_horizon=geometry.action_horizon,
                episodes=episodes,
                video_backend=training_args.video_backend,
                observation_delta_indices=offsets,
                observation_query_fn=query_v2,
                state_action_query_fn=state_action_query,
            )
        else:
            dataset = _InternW0MultiV2Dataset(
                roots=roots,
                action_horizon=geometry.action_horizon,
                episodes=episodes,
                video_backend=training_args.video_backend,
                observation_delta_indices=offsets,
                observation_query_fn=query_v2,
                state_action_query_fn=state_action_query,
            )
        if data_cfg.native_posttrain_recipe is not None:
            dataset.prefer_rank_batch_sampling = True
        return dataset

    if version != "v3.0":
        raise ValueError(f"Unsupported lerobotdataset_version: {version!r}")
    query_v3 = observation_query.query_v3 if observation_query is not None else None
    if len(roots) == 1:
        dataset = _build_lerobot_dataset(
            repo_id=roots[0].name,
            root=str(roots[0]),
            action_horizon=geometry.action_horizon,
            streaming=False,
            episodes=None,
            video_backend=training_args.video_backend,
            tolerance_s=1e-4,
            lerobotdataset_version="v3.0",
            observation_delta_indices=offsets,
            delta_timestamps_fn=_build_internw0_delta_timestamps,
            observation_query_fn=query_v3,
            observation_frame_offsets=offsets,
            query_proprio_window=data_cfg.native_posttrain_recipe == "libero",
        )
        if data_cfg.native_posttrain_recipe is not None:
            dataset.prefer_rank_batch_sampling = True
        return dataset

    common_root = Path(os.path.commonpath([str(root) for root in roots]))
    repo_ids = [str(root.relative_to(common_root)) for root in roots]
    if any(repo_id in {"", "."} for repo_id in repo_ids):
        raise ValueError("internw0_delta v3.0 dataset roots must be distinct child paths under a common parent")
    dataset = _InternW0MultiV3Dataset(
        repo_ids=repo_ids,
        root=common_root,
        action_horizon=geometry.action_horizon,
        video_backend=training_args.video_backend,
        observation_query_fn=query_v3,
        observation_frame_offsets=offsets,
        query_proprio_window=data_cfg.native_posttrain_recipe == "libero",
    )
    if data_cfg.native_posttrain_recipe is not None:
        dataset.prefer_rank_batch_sampling = True
    return dataset
