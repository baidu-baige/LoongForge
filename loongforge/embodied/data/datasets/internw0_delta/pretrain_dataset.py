# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Native pretraining strategy for InternW0 LeRobot sources."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import ConcatDataset, Dataset

from loongforge.embodied.data.datasets.lerobot_dataset import (
    EpisodeRelativeObservationQuery,
    LeRobotV2Dataset,
    LeRobotV3Dataset,
)
from loongforge.embodied.data.datasets.lerobot_metadata import read_source_tasks
from loongforge.embodied.data.datasets.transforms.utils.wan_text_cache import (
    DEFAULT_ROBOT_PROMPT,
    validate_prompt_template,
)
from loongforge.embodied.data.datasets.video_backends import decode_video_frames_by_timestamps

from .capabilities import InternW0DatasetCapabilities
from .internw0_delta_dataset import _InternW0EpisodeQuery
from .pretrain_sampler import PretrainMixtureConfig
from .transforms.pretrain import (
    CanonicalPretrainFields,
    InternW0PretrainTransform,
    ProjectedPretrainFields,
    RetimedPretrainFields,
)


@dataclass(frozen=True)
class PretrainSourceConfig:
    """One canonical source and its local preprocessing configuration."""

    name: str
    root: str
    version: str
    camera_keys: tuple[str, ...]
    video_concat: str
    normalization_stats: str
    stats_group: str
    text_embedding_cache_dir: str
    allow_padding_at_end: bool = False
    prompt_template: str = DEFAULT_ROBOT_PROMPT
    text_embedding_cache_tag: str = "wan22ti2v5b"
    action_loss_weight: float = 1.0
    action_gripper_loss_weight: float = 1.0
    sampling_family: str = "real"
    action_loss_normalization: str = "legacy_per_sample"
    projection: dict | None = None
    slow_motion_factor: int = 1
    task_index_authority: str = "parquet"
    sampling_weight: float = 1.0
    sampling_group: str | None = None

    def __post_init__(self):
        validate_prompt_template(self.prompt_template, field=f"source {self.name!r}.prompt_template")
        if self.version not in {"v2.0", "v2.1", "v3.0"}:
            raise ValueError(f"Unsupported InternW0 pretrain LeRobot version: {self.version}")
        object.__setattr__(self, "camera_keys", tuple(self.camera_keys))
        expected_views = {
            "robotwin": (1, 2, 3),
            "vertical": (1, 2),
            "single_masked": (1,),
            "single": (1,),
            "grid2x2": (3, 4),
            "head_right_wrist_masked": (2,),
            "head_left_wrist_masked": (2,),
        }
        if len(self.camera_keys) not in expected_views.get(self.video_concat, ()):
            raise ValueError(f"Invalid InternW0 pretrain camera layout for {self.name}")
        if self.action_loss_normalization not in {"legacy_per_sample", "weighted_valid_cells"}:
            raise ValueError(f"Unsupported InternW0 action loss normalization: {self.action_loss_normalization}")
        if self.slow_motion_factor not in {1, 2} or (self.slow_motion_factor != 1 and self.projection is None):
            raise ValueError("InternW0 native retiming requires a supported factor and canonical projection")
        if self.task_index_authority not in {"parquet", "episode_metadata"}:
            raise ValueError("InternW0 task index authority must be parquet or episode_metadata")


def load_pretrain_manifest(path: str | Path) -> tuple[dict, list[PretrainSourceConfig]]:
    """Load the source configuration and resolve paths relative to the manifest."""
    path = Path(path).expanduser().resolve()
    manifest = yaml.safe_load(path.read_text())
    if not isinstance(manifest, dict):
        raise ValueError("InternW0 pretrain manifest must be a mapping")
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("InternW0 pretrain manifest requires a nonempty sources list")
    configs = []
    for item in sources:
        source = PretrainSourceConfig(**item)
        configs.append(
            replace(
                source,
                **{
                    key: str(path.parent / Path(getattr(source, key)).expanduser())
                    for key in ("root", "normalization_stats", "text_embedding_cache_dir")
                },
            )
        )
    if len({source.name for source in configs}) != len(configs):
        raise ValueError("InternW0 source names must be unique")
    return manifest, configs


class _PretrainSourceDataset(Dataset):
    """Expose valid source windows using the generic LeRobot reader."""

    def __init__(self, reader, transform, source, horizon):
        self.reader = reader
        self.transform = transform
        self.source = source
        self.starts = []
        self.ends = []
        self.episode_metadata = []
        self.episode_counts = []
        self.tasks = read_source_tasks(source.root, source.version)
        start = 0
        episodes = reader._episodes if source.version.startswith("v2") else reader.meta.episodes
        for episode in episodes:
            length = int(episode["length"])
            if source.version == "v3.0":
                start = int(episode["dataset_from_index"])
            count = length if source.allow_padding_at_end else max(0, length - horizon)
            self.episode_counts.append(count)
            if count:
                self.starts.append(start)
                self.ends.append((self.ends[-1] if self.ends else 0) + count)
                self.episode_metadata.append(episode)
            start += length
        if not self.ends:
            raise ValueError(f"InternW0 pretrain source has no valid windows: {source.name}")

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        episode = bisect_right(self.ends, index)
        previous = self.ends[episode - 1] if episode else 0
        sample = self.reader[self.starts[episode] + index - previous]
        task_index = sample.get("task_index")
        if self.source.task_index_authority == "episode_metadata":
            task_index = self.episode_metadata[episode].get("task_index", task_index)
        if task_index is not None and int(task_index) in self.tasks:
            sample["task"] = self.tasks[int(task_index)]
        if self.source.action_loss_weight != 1.0 or self.source.action_gripper_loss_weight != 1.0:
            weights = torch.full((80,), self.source.action_loss_weight, dtype=torch.float32)
            weights[[16, 56]] = self.source.action_gripper_loss_weight
            sample["action_dim_loss_weight"] = weights
            sample["action_loss_weight"] = torch.tensor(self.source.action_loss_weight, dtype=torch.float32)
        if self.source.action_loss_normalization == "weighted_valid_cells":
            sample["action_loss_weighted_valid_cells"] = torch.tensor(True)
            sample["sampling_family"] = self.source.sampling_family
        return self.transform(sample)


class InternW0PretrainDataset(ConcatDataset):
    """Concatenate source windows for LoongForge's distributed sampler."""

    def __init__(self, datasets, mixture=None):
        super().__init__(datasets)
        self.internw0_capabilities = InternW0DatasetCapabilities(
            is_prepared=True,
            prefer_rank_batch_sampling=True,
            mixture=mixture,
        )

    def __getitem__(self, index):
        if isinstance(index, tuple):
            index, logical_index = index
        else:
            logical_index = index
        sample = super().__getitem__(index)
        sample["idx"] = torch.tensor(logical_index, dtype=torch.long)
        return sample


class _InternW0PretrainV3Dataset(LeRobotV3Dataset):
    """Read native pretraining sources with their original parquet fields."""

    def _query_videos(self, query_timestamps: dict[str, list[float]], ep_idx: int) -> dict[str, torch.Tensor]:
        """Use the shared decoder for v3 files containing multiple episodes."""
        episode = self.meta.episodes[ep_idx]
        result = {}
        for key, values in query_timestamps.items():
            start = float(episode[f"videos/{key}/from_timestamp"])
            path = self.root / self.meta.get_video_file_path(ep_idx, key)
            timestamps = [start + value for value in values]
            frames = decode_video_frames_by_timestamps(str(path), timestamps, self.video_backend)
            result[key] = (torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0).squeeze(0)
        return result

    def load_hf_dataset(self):
        """Keep the source parquet schema, including one-element numeric arrays."""
        import datasets
        import pyarrow.parquet as pq
        from lerobot.datasets.utils import get_hf_features_from_features, hf_transform_to_torch, load_nested_dataset

        data_dir = self.root / "data"
        paths = sorted(data_dir.glob("*/*.parquet"))
        if not paths:
            raise FileNotFoundError(f"InternW0 pretrain source has no parquet files: {data_dir}")
        features = datasets.Features.from_arrow_schema(pq.read_schema(paths[0]).remove_metadata())
        declared = get_hf_features_from_features(self.features)
        for name, feature in self.features.items():
            if feature.get("dtype") == "image":
                features[name] = declared[name]
        dataset = load_nested_dataset(data_dir, features=features, episodes=self.episodes)
        dataset.set_transform(hf_transform_to_torch)
        return dataset


@dataclass(frozen=True)
class _PretrainFieldQuery:
    """Read source columns with the same windows from LeRobot v2 and v3."""

    windows: tuple[tuple[tuple[str, ...], int], ...]
    metadata_key: str | None
    observation_offsets: tuple[int, ...]

    def query_v2(self, table, step: int, horizon: int) -> dict:
        del horizon  # The source's window lengths are resolved at construction.
        result = {}
        for keys, length in self.windows:
            rows = np.arange(step, step + length)
            pad = torch.from_numpy(rows >= len(table))
            indices = np.minimum(rows, len(table) - 1)
            for key in keys:
                result[key] = torch.from_numpy(np.stack(table[key].iloc[indices].to_numpy()))
                result[f"{key}_is_pad"] = pad
        if self.metadata_key is not None:
            result[self.metadata_key] = table[self.metadata_key].iloc[step]
        return result

    def delta_timestamps(self, dataset, info: dict, fps: int) -> dict[str, list[float]]:
        del dataset
        values = {
            key: [offset / fps for offset in range(length)]
            for keys, length in self.windows
            for key in keys
        }
        for key, feature in info["features"].items():
            if feature.get("dtype") in {"video", "image"}:
                values[key] = [offset / fps for offset in self.observation_offsets]
        return values


def build_internw0_pretrain_dataset(model_cfg, data_cfg, training_args):
    """Build the canonical source mixture from a resolved local manifest."""
    if not training_args.dataset_path:
        raise ValueError("InternW0 native pretraining requires a dataset manifest")
    if training_args.streaming:
        raise ValueError("InternW0 native pretraining requires episode-aware map-style readers")
    manifest, sources = load_pretrain_manifest(training_args.dataset_path)
    geometry = model_cfg.input_geometry
    horizon = geometry.action_horizon
    datasets = []
    for source in sources:
        field_args = (
            source.normalization_stats,
            source.stats_group,
            manifest.get("stats", {}),
            manifest.get("post_normalize_transforms", {}),
        )
        factor = int(source.slow_motion_factor)
        if horizon % factor or geometry.action_video_freq_ratio % factor:
            raise ValueError("InternW0 pretrain retiming requires integral video queries")
        raw_horizon = horizon // factor
        if source.projection is None:
            fields = CanonicalPretrainFields(*field_args)
            windows = ((fields.state_columns, horizon + 1), (fields.action_columns, horizon))
            metadata_key = fields.contract_column
        else:
            fields = (
                ProjectedPretrainFields(*field_args, source.projection)
                if factor == 1 else RetimedPretrainFields(*field_args, source.projection, factor=factor)
            )
            windows = ((fields.projection.columns, fields.source_horizon(horizon) + 1),)
            semantics = fields.projection.required_semantics
            metadata_key = semantics["key"] if semantics else None
        frame_offsets = tuple(range(0, raw_horizon + 1, geometry.action_video_freq_ratio // factor))
        query = EpisodeRelativeObservationQuery(_InternW0EpisodeQuery(frame_offsets, raw_horizon))
        is_v2 = source.version.startswith("v2")
        offsets = (0, -raw_horizon, *frame_offsets)
        field_query = _PretrainFieldQuery(windows, metadata_key, offsets)
        camera_keys = source.camera_keys
        if is_v2:
            camera_keys = tuple(
                key if key.startswith("observation.images.") else f"observation.images.{key}" for key in camera_keys
            )
        source_data = replace(
            data_cfg,
            camera_keys=camera_keys,
            video_concat="single_repeat"
            if len(camera_keys) == 1 and source.video_concat != "single_masked"
            else source.video_concat,
            camera_resize_size=None,
            image_resize_antialias=False,
            normalization_mode="identity",
            norm_stats_path=None,
            text_embedding_cache_dir=source.text_embedding_cache_dir,
            text_embedding_cache_tag=source.text_embedding_cache_tag,
            text_cache_attend_zero_padding=True,
        )
        if is_v2:
            reader = LeRobotV2Dataset(
                root=source.root,
                action_horizon=horizon,
                video_backend=training_args.video_backend,
                observation_delta_indices=list(offsets),
                observation_query_fn=query.query_v2,
                state_action_query_fn=field_query.query_v2,
            )
        else:
            reader = _InternW0PretrainV3Dataset(
                repo_id=Path(source.root).name,
                root=source.root,
                action_horizon=horizon,
                video_backend=training_args.video_backend,
                observation_query_fn=query.query_v3,
                observation_frame_offsets=offsets,
                delta_timestamps_fn=field_query.delta_timestamps,
            )
        transform = InternW0PretrainTransform(model_cfg, source_data, fields, source)
        datasets.append(_PretrainSourceDataset(reader, transform, source, raw_horizon))
    mixture = PretrainMixtureConfig(**manifest["mixture"]) if manifest.get("mixture") else None
    return InternW0PretrainDataset(datasets, mixture)
