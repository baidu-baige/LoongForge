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

from loongforge.embodied.data.datasets.lerobot_dataset import (
    EpisodeRelativeObservationQuery,
    LeRobotV2Dataset,
    MultiLeRobotV2Dataset,
    MultiLeRobotV3Dataset,
    _build_lerobot_dataset,
    _read_dataset_info,
)

from .capabilities import InternW0DatasetCapabilities
from .transforms.data_configuration_internw0_delta import validate_internw0_runtime_config


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _InternW0EpisodeQuery:
    """Build the community anchor/recent/window query for one sample."""

    window_frame_offsets: tuple[int, ...]
    recent_lag: int

    def __call__(
        self,
        _episode_index: int,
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

    def __init__(self, root: str | Path, *args, state_keys: tuple[str, ...] = ("observation.state",), **kwargs):
        info = _read_dataset_info(Path(root))
        extra_state_keys = tuple(
            key
            for key in info.get("features", {})
            if key.startswith("observation.states.") and key not in state_keys
        )
        super().__init__(root, *args, state_keys=tuple(state_keys) + extra_state_keys, **kwargs)


class _InternW0MultiV2Dataset(MultiLeRobotV2Dataset):
    """Apply cache lookups only after assigning the concatenated global index."""

    _dataset_cls = _InternW0V2Dataset

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("apply_transform_at_root", True)
        super().__init__(*args, **kwargs)


def build_internw0_delta_dataset(model_cfg, data_cfg, training_args):
    """Build the native InternW0 reader with its full temporal sample."""
    validate_internw0_runtime_config(training_args, model_cfg, data_cfg)
    if data_cfg.native_pretrain:
        from .pretrain_dataset import build_internw0_pretrain_dataset

        return build_internw0_pretrain_dataset(model_cfg, data_cfg, training_args)
    dataset_path = training_args.dataset_path
    if not dataset_path:
        raise ValueError("Must specify --dataset-path")

    roots = [Path(item.strip()) for item in str(dataset_path).split(",") if item.strip()]
    if not roots:
        raise ValueError("internw0_delta requires at least one dataset root")

    geometry = model_cfg.build_spec().geometry
    ratio = geometry.action_video_freq_ratio
    window_offsets = tuple(range(0, data_cfg.num_video_frames * ratio, ratio))
    offsets = [data_cfg.memory_anchor_offset, data_cfg.memory_recent_offset, *window_offsets]
    observation_query = (
        EpisodeRelativeObservationQuery(
            _InternW0EpisodeQuery(
                window_frame_offsets=window_offsets,
                recent_lag=-data_cfg.memory_recent_offset,
            )
        )
        if data_cfg.episode_aware_sampling
        else None
    )
    version = training_args.lerobotdataset_version
    state_action_query = None
    episodes = None
    if data_cfg.uses_bimanual_fields:
        from .transforms.fields import InternW0PosttrainFields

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
        from .transforms.fields import LiberoStateActionQuery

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
            dataset.internw0_capabilities = InternW0DatasetCapabilities(prefer_rank_batch_sampling=True)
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
            dataset.internw0_capabilities = InternW0DatasetCapabilities(prefer_rank_batch_sampling=True)
        return dataset

    common_root = Path(os.path.commonpath([str(root) for root in roots]))
    repo_ids = [str(root.relative_to(common_root)) for root in roots]
    if any(repo_id in {"", "."} for repo_id in repo_ids):
        raise ValueError("internw0_delta v3.0 dataset roots must be distinct child paths under a common parent")
    dataset = MultiLeRobotV3Dataset(
        repo_ids=repo_ids,
        root=common_root,
        action_horizon=geometry.action_horizon,
        video_backend=training_args.video_backend,
        delta_timestamps_fn=_build_internw0_delta_timestamps,
        observation_query_fn=query_v3,
        rewrite_global_index=True,
        observation_frame_offsets=offsets,
        query_proprio_window=data_cfg.native_posttrain_recipe == "libero",
    )
    if data_cfg.native_posttrain_recipe is not None:
        dataset.internw0_capabilities = InternW0DatasetCapabilities(prefer_rank_batch_sampling=True)
    return dataset
