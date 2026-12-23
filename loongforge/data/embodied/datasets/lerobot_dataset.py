"""
LeRobot VLA Dataset - Multi-version support for LeRobot dataset formats.

Provides:
    - LeRobotV3Dataset(LeRobotDataset): v3.0 Map-style dataset (wraps official lerobot)
    - StreamingLeRobotV3Dataset(StreamingLeRobotDataset): v3.0 Iterable streaming dataset
    - LeRobotV2Dataset(Dataset): v2.0/v2.1 format (no lerobot lib dependency)
    - _build_lerobot_dataset(): version-dispatch factory
    - build_default_lerobot_dataset(): the "default" dataset strategy builder
      (fn(model_cfg, data_cfg, training_args) -> Dataset)

Output format (all versions):
    {
        "observation.images.<name>": tensor [C, H, W] float32 in [0, 1],
        "observation.state": tensor [state_dim] float32,
        "action": tensor [action_horizon, action_dim] float32,
        "action_is_pad": tensor [action_horizon] bool,
        "task": str,
        "task_index": tensor int64,
        "timestamp": tensor float32,
        "frame_index": tensor int64,
        "episode_index": tensor int64,
        "index": tensor int64,
    }
"""

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from lerobot.datasets.compute_stats import aggregate_stats as aggregate_v3_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset, MultiLeRobotDataset
from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset


from loongforge.data.embodied.compute_stats import aggregate_stats

logger = logging.getLogger(__name__)


def _read_dataset_info(dataset_root: Path) -> Dict[str, Any]:
    """Read info.json from dataset meta directory."""
    info_file = dataset_root / "meta" / "info.json"
    if info_file.exists():
        with open(info_file) as f:
            return json.load(f)
    return {}


def _build_delta_timestamps(action_horizon: int, fps: int) -> Dict[str, list]:
    """Build delta_timestamps from action_horizon and fps."""
    return {
        "action": [i / fps for i in range(action_horizon)],
    }


@dataclass(frozen=True)
class EpisodeRelativeObservationQuery:
    """Picklable adapter mapping an episode-relative query to v2 and v3 hooks.

    ``query_fn(episode_index, step_idx, episode_length)`` returns either:
    - ``(relative_indices, is_pad)`` shared across all cameras, or
    - ``(per_camera_relative_indices, per_camera_is_pad)`` mappings for v3
      camera-specific overrides.
    """

    query_fn: Callable[[int, int, int], tuple[Any, Any]]

    def query_v2(
        self,
        _dataset: Any,
        episode_index: int,
        step_idx: int,
        episode_length: int,
    ) -> tuple[list[int], list[bool]]:
        """Return frame indices and padding relative to the v2 episode."""
        relative_indices, padding = self.query_fn(int(episode_index), int(step_idx), int(episode_length))
        if isinstance(relative_indices, Mapping) or isinstance(padding, Mapping):
            raise TypeError("LeRobotV2Dataset observation queries require flat relative frame indices and padding")
        indices = [int(value) for value in relative_indices]
        pad_list = [bool(value) for value in padding]
        if len(indices) != len(pad_list):
            raise ValueError(
                f"EpisodeRelativeObservationQuery length mismatch: {len(indices)} indices vs {len(pad_list)} pad flags"
            )
        return indices, pad_list

    def query_v3(
        self,
        dataset: Any,
        abs_idx: int,
        episode_index: int,
    ) -> tuple[dict[str, list[int]], dict[str, list[bool]]]:
        """Return absolute frame indices and padding for each v3 camera."""
        episode = dataset.meta.episodes[int(episode_index)]
        episode_start = int(episode["dataset_from_index"])
        episode_end = int(episode["dataset_to_index"])
        relative_indices, padding = self.query_fn(
            int(episode_index),
            int(abs_idx) - episode_start,
            episode_end - episode_start,
        )
        camera_keys = getattr(dataset.meta, "camera_keys", None)
        if camera_keys is None:
            camera_keys = dataset.meta.video_keys
        if isinstance(relative_indices, Mapping):
            out_indices = {
                key: [episode_start + int(value) for value in values]
                for key, values in relative_indices.items()
            }
            if isinstance(padding, Mapping):
                out_padding = {
                    (key if key.endswith("_is_pad") else f"{key}_is_pad"): [bool(value) for value in values]
                    for key, values in padding.items()
                }
            else:
                pad_list = [bool(value) for value in padding]
                out_padding = {f"{key}_is_pad": list(pad_list) for key in out_indices}
            for key, values in out_indices.items():
                pad_key = f"{key}_is_pad"
                if pad_key not in out_padding:
                    raise KeyError(
                        f"EpisodeRelativeObservationQuery missing padding entry {pad_key!r} for camera {key!r}"
                    )
                if len(values) != len(out_padding[pad_key]):
                    raise ValueError(
                        f"EpisodeRelativeObservationQuery length mismatch for {key!r}: "
                        f"{len(values)} indices vs {len(out_padding[pad_key])} pad flags"
                    )
            return out_indices, out_padding
        if isinstance(padding, Mapping):
            raise TypeError(
                "EpisodeRelativeObservationQuery received mapping padding for flat relative frame indices"
            )
        indices = [episode_start + int(value) for value in relative_indices]
        pad_list = [bool(value) for value in padding]
        if len(indices) != len(pad_list):
            raise ValueError(
                f"EpisodeRelativeObservationQuery length mismatch: {len(indices)} indices vs {len(pad_list)} pad flags"
            )
        return (
            {key: list(indices) for key in camera_keys},
            {f"{key}_is_pad": list(pad_list) for key in camera_keys},
        )


class LeRobotV3Dataset(LeRobotDataset):
    """Decoupled VLA dataset built on top of LeRobotDataset (Map-style).

    Provides a simplified constructor that builds delta_timestamps from
    action_horizon and dataset fps, without needing lerobot's PolicyConfig
    or TrainPipelineConfig.

    The class carries **no model-specific logic**. Behaviour that differs per
    model is injected through three optional hooks (all default to the standard
    single-anchor pi05 behaviour). Any extra keyword arguments are stored on
    ``self._strategy_kwargs`` and are available to the hooks:

    - ``delta_timestamps_fn(dataset, info, fps) -> dict``: builds the
      ``delta_timestamps`` passed to lerobot (default: pi05 action chunk). Runs
      *before* ``super().__init__`` and may stash geometry on ``dataset`` for
      later use (e.g. the transform builder / the other hooks).
    - ``length_fn(dataset) -> int``: overrides ``__len__`` (default: the real
      lerobot flat length).
    - ``index_map_fn(dataset, idx) -> int``: maps the sampler ``idx`` to the
      global flat frame index fed to ``LeRobotDataset.__getitem__`` (default:
      identity).
    - ``observation_query_fn(dataset, abs_idx, ep_idx)``: overrides camera
      indices and their padding for episode-aware temporal windows.

    See ``motus/motus_dataset.py`` for the Motus multi-frame hook set, and
    ``../fastwam/fastwam_dataset.py`` for the FastWAM multi-frame-observation hook.

    Args:
        repo_id: HuggingFace repo_id or local dataset identifier
        root: Path to local LeRobot v3.0 dataset root directory
        action_horizon: Number of future action steps (maps to chunk_size in PI05Config)
        episodes: Specific episode indices to load (None = all)
        image_transforms: Transform applied to visual modalities
        revision: Git revision (branch/tag/commit hash)
        video_backend: Video decoding backend ("torchcodec", "pyav", etc.)
        tolerance_s: Timestamp tolerance for sync checks
        download_videos: Whether to download videos from Hub
        transform: Per-sample transform applied after lerobot decode
        delta_timestamps_fn / length_fn / index_map_fn / observation_query_fn: Optional behaviour hooks
            (see above).
        **strategy_kwargs: Extra params consumed by the hooks.
    """

    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        action_horizon: int = 50,
        episodes: list[int] | None = None,
        image_transforms: Callable | None = None,
        revision: str | None = None,
        video_backend: str = "torchcodec",
        tolerance_s: float = 1e-4,
        download_videos: bool = False,
        transform: Callable | None = None,
        delta_timestamps_fn: Callable | None = None,
        length_fn: Callable | None = None,
        index_map_fn: Callable | None = None,
        meta_name: str | None = None,
        observation_query_fn: Callable | None = None,
        state_action_query_fn: Callable | None = None,
        **strategy_kwargs,
    ):
        if state_action_query_fn is not None:
            raise ValueError(
                "LeRobotV3Dataset does not support state_action_query_fn; "
                "use delta_timestamps_fn or a v2 reader instead."
            )
        self._action_horizon = action_horizon
        self._transform = transform
        self._length_fn = length_fn
        self._index_map_fn = index_map_fn
        self._observation_query_fn = observation_query_fn
        # When set, attach the dataset-level meta object under this key in every
        # returned sample (route-B parity with giga's ``meta_name`` injection).
        # Default ``None`` keeps the stock output untouched for all other models.
        self._meta_name = meta_name
        self._strategy_kwargs = dict(strategy_kwargs)

        # Resolve root for reading info.json before parent __init__
        dataset_root = Path(root) if root is not None else None
        if dataset_root is not None and dataset_root.exists():
            info = _read_dataset_info(dataset_root)
        else:
            info = {}
        fps = info.get("fps", 10)

        # Build delta_timestamps: custom hook (e.g. motus / fastwam), else pi05 default.
        if delta_timestamps_fn is not None:
            delta_timestamps = delta_timestamps_fn(self, info, fps)
        else:
            delta_timestamps = _build_delta_timestamps(action_horizon, fps)

        # Call parent LeRobotDataset.__init__ with aligned parameters
        super().__init__(
            repo_id=repo_id,
            root=root,
            episodes=episodes,
            image_transforms=image_transforms,
            delta_timestamps=delta_timestamps,
            tolerance_s=tolerance_s,
            revision=revision,
            download_videos=download_videos,
            video_backend=video_backend,
        )

        logger.info(
            f"LeRobotV3Dataset: repo_id={repo_id}, len={len(self)}, "
            f"action_horizon={action_horizon}, fps={fps}, "
            f"video_backend={video_backend}"
        )

    def __len__(self):
        if self._length_fn is not None:
            return self._length_fn(self)
        return super().__len__()

    def __getitem__(self, idx):
        if self._index_map_fn is not None:
            idx = self._index_map_fn(self, idx)
        data = super().__getitem__(idx)
        if self._meta_name is not None and self._meta_name not in data:
            data[self._meta_name] = self.meta
        if self._transform is not None:
            data = self._transform(data)
        return data

    def _get_query_indices(self, abs_idx: int, ep_idx: int):
        """Replace camera queries with a strategy-specific episode layout."""
        query_indices, padding = super()._get_query_indices(abs_idx, ep_idx)
        if self._observation_query_fn is None:
            return query_indices, padding

        observation_indices, observation_padding = self._observation_query_fn(
            self, int(abs_idx), int(ep_idx)
        )
        for key in self.meta.camera_keys:
            if key in observation_indices:
                query_indices[key] = list(observation_indices[key])
            pad_key = f"{key}_is_pad"
            if pad_key in observation_padding:
                padding[pad_key] = torch.as_tensor(
                    observation_padding[pad_key], dtype=torch.bool
                )
        return query_indices, padding


class MultiLeRobotV3Dataset(MultiLeRobotDataset):
    """Multi-task counterpart of :class:`LeRobotV3Dataset` (wraps several repos).

    Concatenates multiple underlying ``LeRobotDataset`` instances (via lerobot's
    ``MultiLeRobotDataset``) while exposing the *same* three model-agnostic
    behaviour hooks as :class:`LeRobotV3Dataset`:

    - ``delta_timestamps_fn(dataset, info, fps) -> dict``: runs *before*
      ``MultiLeRobotDataset.__init__`` (its result is forwarded to every
      sub-dataset) and may stash geometry on ``dataset`` for the other hooks /
      the transform builder. ``info`` is read from the first repo's
      ``meta/info.json``.
    - ``length_fn(dataset) -> int``: overrides ``__len__`` (default: the real
      concatenated frame count).
    - ``index_map_fn(dataset, idx) -> int``: maps the sampler ``idx`` to the
      global flat frame index fed to ``MultiLeRobotDataset.__getitem__``
      (default: identity). The flat space is the concatenation of the
      sub-datasets in ``repo_ids`` order (by ``num_frames``).
    - ``observation_query_fn(dataset, abs_idx, ep_idx)``: forwarded to each
      child dataset for episode-aware temporal observation queries.

    Setting ``observation_query_fn``, ``dataset_cls`` or
    ``per_source_timestamps`` builds the child readers directly instead of
    through ``MultiLeRobotDataset.__init__``. Built-in action windows then use
    each source's frame rate, and ``per_source_timestamps`` runs
    ``delta_timestamps_fn`` on each child with its own metadata.

    Any extra keyword arguments are stored on ``self._strategy_kwargs`` for the
    hooks. The class itself carries no model-specific logic.

    See ``motus/motus_dataset.py`` for the Motus multi-frame hook set.
    """

    def __init__(
        self,
        repo_ids: list[str],
        root: str | Path | None = None,
        episodes: dict | list[int] | None = None,
        image_transforms: Callable | None = None,
        video_backend: str = "torchcodec",
        download_videos: bool = False,
        transform: Callable | None = None,
        delta_timestamps_fn: Callable | None = None,
        length_fn: Callable | None = None,
        index_map_fn: Callable | None = None,
        *,
        per_source_timestamps: bool = False,
        tolerances_s: dict[str, float] | None = None,
        observation_query_fn: Callable | None = None,
        dataset_cls: type[LeRobotV3Dataset] = LeRobotV3Dataset,
        rewrite_global_index: bool = False,
        state_action_query_fn: Callable | None = None,
        **strategy_kwargs,
    ):
        if state_action_query_fn is not None:
            raise ValueError(
                "MultiLeRobotV3Dataset does not support state_action_query_fn; "
                "use delta_timestamps_fn or a v2 reader instead."
            )

        self._transform = transform
        self._length_fn = length_fn
        self._index_map_fn = index_map_fn
        self._rewrite_global_index = bool(rewrite_global_index)
        self._strategy_kwargs = dict(strategy_kwargs)

        # Sources missing from an episode mapping stay unfiltered.
        if episodes is not None:
            episodes = {repo: episodes.get(repo) if isinstance(episodes, Mapping) else episodes for repo in repo_ids}
        # The built-in action window is in seconds; one table would stretch it
        # on sources recorded at a different frame rate.
        mixed_fps = delta_timestamps_fn is None and root is not None and len(
            {_read_dataset_info(Path(root) / repo).get("fps", 10) for repo in repo_ids}) > 1
        if (observation_query_fn is not None or dataset_cls is not LeRobotV3Dataset
                or per_source_timestamps or mixed_fps):
            self._init_child_readers(
                repo_ids, root, episodes, image_transforms, video_backend, download_videos,
                delta_timestamps_fn, per_source_timestamps, tolerances_s, observation_query_fn, dataset_cls,
            )
            return

        # Resolve the first repo's root to read info.json before parent __init__.
        base_root = Path(root) if root is not None else None
        info: Dict[str, Any] = {}
        if base_root is not None and repo_ids:
            first_repo_root = base_root / repo_ids[0]
            if first_repo_root.exists():
                info = _read_dataset_info(first_repo_root)
        fps = info.get("fps", 10)

        # Build delta_timestamps: custom hook, else pi05 default.
        if delta_timestamps_fn is not None:
            delta_timestamps = delta_timestamps_fn(self, info, fps)
        else:
            delta_timestamps = _build_delta_timestamps(
                self._strategy_kwargs.get("action_horizon", 50), fps
            )

        super().__init__(
            repo_ids=repo_ids,
            root=root,
            episodes=episodes,
            image_transforms=image_transforms,
            delta_timestamps=delta_timestamps,
            tolerances_s=tolerances_s,
            download_videos=download_videos,
            video_backend=video_backend,
        )

        logger.info(
            f"MultiLeRobotV3Dataset: repo_ids={repo_ids}, len={len(self)}, "
            f"fps={fps}, video_backend={video_backend}"
        )

    def _init_child_readers(
        self,
        repo_ids: list[str],
        root: str | Path | None,
        episodes: dict | None,
        image_transforms: Callable | None,
        video_backend: str,
        download_videos: bool,
        delta_timestamps_fn: Callable | None,
        per_source_timestamps: bool,
        tolerances_s: dict[str, float] | None,
        observation_query_fn: Callable | None,
        dataset_cls: type[LeRobotV3Dataset],
    ) -> None:
        """Build one ``dataset_cls`` reader per repo, replacing ``MultiLeRobotDataset.__init__``."""
        if not repo_ids:
            raise ValueError("MultiLeRobotV3Dataset requires at least one repo_id (got an empty list).")
        if episodes is not None:
            episodes = {repo: episodes.get(repo) for repo in repo_ids}
        tolerances = {repo: (tolerances_s or {}).get(repo, 1e-4) for repo in repo_ids}
        child_timestamps_fn = delta_timestamps_fn
        if delta_timestamps_fn is not None and not per_source_timestamps:
            info = _read_dataset_info(Path(root) / repo_ids[0]) if root is not None else {}
            delta_timestamps = delta_timestamps_fn(self, info, info.get("fps", 10))

            # Child readers handle camera indices, but the parent owns the shared time grid.
            def shared_timestamps(_dataset, _info, _fps):
                return delta_timestamps

            child_timestamps_fn = shared_timestamps

        # LeRobot's multi-reader only accepts one timestamp table for all sources.
        Dataset.__init__(self)
        self.repo_ids = list(repo_ids)
        self.root = Path(root) if root is not None else None
        self.tolerances_s = tolerances
        self._datasets = [
            dataset_cls(
                repo_id=repo_id,
                root=self.root / repo_id if self.root is not None else None,
                episodes=episodes[repo_id] if episodes else None,
                image_transforms=image_transforms,
                video_backend=video_backend,
                tolerance_s=self.tolerances_s[repo_id],
                download_videos=download_videos,
                delta_timestamps_fn=child_timestamps_fn,
                observation_query_fn=observation_query_fn,
                **self._strategy_kwargs,
            )
            for repo_id in repo_ids
        ]
        feature_sets = [set(ds.features) for ds in self._datasets]
        common = set.intersection(*feature_sets)
        if not common:
            raise RuntimeError(
                "Multiple datasets were provided but they had no keys common to all of them. "
                "The multi-dataset functionality currently only keeps common keys."
            )
        self.disabled_features = set.union(*feature_sets) - common
        if self.disabled_features:
            logger.warning("Disabled non-shared dataset features: %s", sorted(self.disabled_features))

        self.image_transforms = image_transforms
        self.delta_timestamps = self._datasets[0].delta_timestamps
        self.stats = aggregate_v3_stats([ds.meta.stats for ds in self._datasets])

        logger.info(
            f"MultiLeRobotV3Dataset: repo_ids={self.repo_ids}, len={len(self)}, "
            f"fps={[ds.meta.info.get('fps', 10) for ds in self._datasets]}, video_backend={video_backend}"
        )

    def __len__(self):
        if self._length_fn is not None:
            return self._length_fn(self)
        return super().__len__()

    def __getitem__(self, idx):
        if self._index_map_fn is not None:
            idx = self._index_map_fn(self, idx)
        data = super().__getitem__(idx)
        if self._rewrite_global_index:
            data["index"] = torch.tensor(idx, dtype=torch.int64)
        if self._transform is not None:
            data = self._transform(data)
        return data


class LeRobotV2Dataset(Dataset):
    """LeRobot v2.0/v2.1 format dataset (does not depend on the official lerobot library).

    v2.0/v2.1 layout:
      - meta/info.json: fps, chunks_size, video keys, etc.
      - meta/episodes.jsonl: one episode per line  {episode_index, length, ...}
      - meta/tasks.jsonl: one task per line  {task_index, task}
      - data/{chunk}/episode_{idx:06d}.parquet: one parquet file per episode
      - videos/{key}/{chunk}/episode_{idx:06d}.mp4: video files

    Output format is aligned with the v3.0 LeRobotV3Dataset. The optional
    ``observation_query_fn(dataset, episode_index, step_idx, episode_length)``
    hook chooses episode-aware video indices and their padding, and
    ``state_action_query_fn(ep_data, step_idx, action_horizon)`` replaces the
    built-in state and action-chunk fields.
    """

    def __init__(
        self,
        root: str | Path,
        action_horizon: int = 50,
        episodes: list[int] | None = None,
        video_backend: str = "torchcodec",
        transform: Callable | None = None,
        observation_delta_indices: Optional[List[int]] = None,
        observation_query_fn: Callable | None = None,
        state_action_query_fn: Callable | None = None,
        state_keys: tuple[str, ...] = ("observation.state",),
    ):
        self.root = Path(root)
        self.action_horizon = action_horizon
        self.video_backend = video_backend
        self._transform = transform
        self._observation_delta_indices = observation_delta_indices
        self._observation_query_fn = observation_query_fn
        self._state_action_query_fn = state_action_query_fn

        # Load metadata
        self.info = _read_dataset_info(self.root)
        self.fps = self.info.get("fps", 10)
        self.chunks_size = self.info.get("chunks_size", 1000)

        # Identify keys from features (video dtype entries)
        features = self.info.get("features", {})
        self._video_keys = [k for k, v in features.items() if v.get("dtype") == "video"]
        self._state_keys = tuple(state_keys)
        self._video_path_tpl = self.info.get(
            "video_path",
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        )

        # Load episodes and tasks
        self._episodes = self._load_episodes()
        self._tasks = self._load_tasks()

        # Filter episodes if specified
        if episodes is not None:
            self._episodes = [e for e in self._episodes if e["episode_index"] in episodes]

        # Build flat step index: list of (episode_index, local_step_idx)
        self._step_index: List[Tuple[int, int]] = []
        for ep in self._episodes:
            ep_idx = ep["episode_index"]
            for step in range(ep["length"]):
                self._step_index.append((ep_idx, step))

        # Cache for loaded episode data
        self._cached_ep_idx: int | None = None
        self._cached_ep_data: pd.DataFrame | None = None

        # Build stats (lazy)
        self._stats: Dict | None = None

        logger.info(
            f"LeRobotV2Dataset: root={root}, episodes={len(self._episodes)}, "
            f"total_steps={len(self._step_index)}, action_horizon={action_horizon}, fps={self.fps}"
        )

    @property
    def meta(self):
        """Compatibility shim for stats access (matches v3.0 interface)."""
        class _Meta:
            pass
        m = _Meta()
        m.stats = self.stats
        m.camera_keys = self._video_keys
        return m

    @property
    def stats(self) -> Dict:
        """Load or compute dataset statistics."""
        if self._stats is None:
            stats_path = self.root / "meta" / "stats.json"
            if stats_path.exists():
                with open(stats_path) as f:
                    raw = json.load(f)
                self._stats = {
                    k: {sk: torch.tensor(sv) for sk, sv in v.items()}
                    for k, v in raw.items()
                }
            else:
                # v2.1: aggregate from episodes_stats.jsonl
                self._stats = self._aggregate_episodes_stats()
        return self._stats

    def _aggregate_episodes_stats(self) -> Dict:
        """Aggregate per-episode stats from episodes_stats.jsonl into global stats.

        Reads each episode's stats from meta/episodes_stats.jsonl, aggregates using
        the parallel/weighted algorithm in compute_stats.aggregate_stats, then converts
        to torch tensors and appends q01/q99 aliases.
        """


        ep_stats_path = self.root / "meta" / "episodes_stats.jsonl"
        if not ep_stats_path.exists():
            return {}
        records = []
        with open(ep_stats_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        if not records:
            return {}

        # Parse jsonl into a list of per-episode stats dicts with np.ndarray values
        stats_list = []
        for rec in records:
            ep_stats = {}
            for key, sv in rec.get("stats", {}).items():
                ep_stats[key] = {k: np.array(v, dtype=np.float64) for k, v in sv.items()}
            if ep_stats:
                stats_list.append(ep_stats)

        if not stats_list:
            return {}

        # Aggregate using parallel/weighted algorithm (Chan's algorithm)
        agg = aggregate_stats(stats_list)

        # Convert to torch tensors and add q01/q99 aliases used by normalization
        result = {}
        for key, sv in agg.items():
            result[key] = {k: torch.tensor(v, dtype=torch.float32) for k, v in sv.items()}
            if "min" in result[key] and "max" in result[key]:
                result[key]["q01"] = result[key]["min"]
                result[key]["q99"] = result[key]["max"]
        return result

    def _load_episodes(self) -> List[Dict]:
        """Parse meta/episodes.jsonl."""
        ep_file = self.root / "meta" / "episodes.jsonl"
        episodes = []
        with open(ep_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    episodes.append(json.loads(line))
        return episodes

    def _load_tasks(self) -> Dict[int, str]:
        """Parse meta/tasks.jsonl → {task_index: task_text}."""
        task_file = self.root / "meta" / "tasks.jsonl"
        tasks = {}
        if task_file.exists():
            with open(task_file) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        tasks[obj["task_index"]] = obj["task"]
        return tasks

    def _get_episode_data(self, episode_index: int) -> pd.DataFrame:
        """Load parquet for a single episode (with caching)."""
        if self._cached_ep_idx == episode_index:
            return self._cached_ep_data

        chunk = episode_index // self.chunks_size
        parquet_path = self.root / "data" / f"chunk-{chunk:03d}" / f"episode_{episode_index:06d}.parquet"
        if not parquet_path.exists():
            parquet_path = self.root / "data" / f"{chunk:06d}" / f"episode_{episode_index:06d}.parquet"

        self._cached_ep_data = pd.read_parquet(parquet_path)
        self._cached_ep_idx = episode_index
        return self._cached_ep_data

    def _decode_video_frame(self, video_key: str, episode_index: int, frame_index: int) -> torch.Tensor:
        """Decode a single video frame. Returns tensor [C, H, W] float32 in [0, 1]."""
        episode_chunk = episode_index // self.chunks_size
        video_path = self.root / self._video_path_tpl.format(
            episode_chunk=episode_chunk, video_key=video_key, episode_index=episode_index,
        )

        timestamp = frame_index / self.fps

        from loongforge.data.embodied.video_backends import decode_video_frame
        frame = decode_video_frame(str(video_path), timestamp, backend=self.video_backend)
        return torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0

    def _decode_video_frames(self, video_key: str, episode_index: int, frame_indices: List[int]) -> torch.Tensor:
        """Decode multiple video frames. Returns tensor [T, C, H, W] float32 in [0, 1].

        Decodes all requested frames in a single container open via the batched
        backend API (one seek + one sequential pass), instead of re-opening the
        container once per frame.
        """
        episode_chunk = episode_index // self.chunks_size
        video_path = self.root / self._video_path_tpl.format(
            episode_chunk=episode_chunk, video_key=video_key, episode_index=episode_index,
        )

        from loongforge.data.embodied.video_backends import decode_video_frames_by_timestamps
        frames = decode_video_frames_by_timestamps(  # [T, H, W, C] uint8
            str(video_path), [fi / self.fps for fi in frame_indices], backend=self.video_backend,
        )
        return torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0  # -> [T, C, H, W]

    def __len__(self) -> int:
        return len(self._step_index)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        episode_index, step_idx = self._step_index[index]
        ep_data = self._get_episode_data(episode_index)

        sample = {}

        # Video frames
        ep_len = len(ep_data)
        queried_indices = None
        if self._observation_query_fn is not None:
            queried_indices, image_is_pad = self._observation_query_fn(self, episode_index, step_idx, ep_len)
            sample["image_is_pad"] = torch.as_tensor(image_is_pad, dtype=torch.bool)
        for vkey in self._video_keys:
            out_key = vkey if vkey.startswith("observation.images.") else f"observation.images.{vkey}"
            if queried_indices is not None:
                sample[out_key] = self._decode_video_frames(vkey, episode_index, queried_indices)
            elif self._observation_delta_indices:
                # Multi-frame: clamp indices within episode bounds, returns [T, C, H, W]
                frame_indices = [min(step_idx + d, ep_len - 1) for d in self._observation_delta_indices]
                sample[out_key] = self._decode_video_frames(vkey, episode_index, frame_indices)
            elif vkey in ep_data.columns:
                img_data = ep_data.iloc[step_idx][vkey]
                if isinstance(img_data, (list, np.ndarray)):
                    arr = np.array(img_data, dtype=np.uint8)
                    if arr.ndim == 3:  # (H, W, C)
                        sample[out_key] = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
                    else:
                        sample[out_key] = self._decode_video_frame(vkey, episode_index, step_idx)
                else:
                    sample[out_key] = self._decode_video_frame(vkey, episode_index, step_idx)
            else:
                sample[out_key] = self._decode_video_frame(vkey, episode_index, step_idx)

        # Image padding mask: mark observation frames whose requested index fell
        # outside the episode. In the multi-frame branch above such indices are
        # clamped to the last valid frame (i.e. duplicated), so they must be
        # excluded from the video loss.
        if queried_indices is None and self._observation_delta_indices:
            sample["image_is_pad"] = torch.tensor(
                [(step_idx + d) < 0 or (step_idx + d) > (ep_len - 1)
                 for d in self._observation_delta_indices],
                dtype=torch.bool,
            )

        if self._state_action_query_fn is not None:
            sample.update(self._state_action_query_fn(ep_data, step_idx, self.action_horizon))
        else:
            # State
            row = ep_data.iloc[step_idx]
            for key in self._state_keys:
                if key in ep_data.columns:
                    sample[key] = torch.tensor(np.array(row[key], dtype=np.float32))

            # Action chunk
            actions = []
            action_is_pad = []
            for t in range(self.action_horizon):
                future_idx = step_idx + t
                if future_idx < ep_len and "action" in ep_data.columns:
                    act = np.array(ep_data.iloc[future_idx]["action"], dtype=np.float32)
                    actions.append(act)
                    action_is_pad.append(False)
                else:
                    actions.append(actions[-1] if actions else np.zeros(7, dtype=np.float32))
                    action_is_pad.append(True)

            sample["action"] = torch.tensor(np.stack(actions))
            sample["action_is_pad"] = torch.tensor(action_is_pad)

        # Task
        task_idx_col = "task_index" if "task_index" in ep_data.columns else None
        if task_idx_col:
            task_index = int(ep_data.iloc[step_idx][task_idx_col])
            sample["task"] = self._tasks.get(task_index, "")
            sample["task_index"] = torch.tensor(task_index, dtype=torch.int64)
        else:
            sample["task"] = self._tasks.get(0, "")
            sample["task_index"] = torch.tensor(0, dtype=torch.int64)

        # Metadata
        sample["episode_index"] = torch.tensor(episode_index, dtype=torch.int64)
        sample["frame_index"] = torch.tensor(step_idx, dtype=torch.int64)
        sample["index"] = torch.tensor(index, dtype=torch.int64)
        sample["timestamp"] = torch.tensor(step_idx / self.fps, dtype=torch.float32)

        if self._transform is not None:
            sample = self._transform(sample)

        return sample


class MultiLeRobotV2Dataset(Dataset):
    """Concatenation of multiple :class:`LeRobotV2Dataset` (v2.0/v2.1) datasets.

    Each underlying dataset keeps its own ``task_index`` -> task text mapping, so
    task text resolves correctly per sub-dataset after concatenation (same
    semantics as the FastWAM standalone ``MultiLeRobotDataset``). ``__len__`` is
    the total frame count across all sub-datasets, so a uniform sampler yields
    frame-count-weighted sampling across suites.
    """

    _dataset_cls: type[LeRobotV2Dataset] = LeRobotV2Dataset

    def __init__(
        self,
        roots: List[str | Path],
        action_horizon: int = 50,
        episodes: Optional[List[int]] = None,
        video_backend: str = "torchcodec",
        transform: Optional[Callable] = None,
        observation_delta_indices: Optional[List[int]] = None,
        observation_query_fn: Callable | None = None,
        state_action_query_fn: Callable | None = None,
        state_keys: tuple[str, ...] = ("observation.state",),
        apply_transform_at_root: bool = False,
    ):
        if not roots:
            # An empty list would build a zero-length dataset: the sampler yields
            # nothing and training silently does no work. Fail loudly here so every
            # caller is protected, rather than relying on each one to validate.
            raise ValueError(
                "MultiLeRobotV2Dataset requires at least one dataset root "
                "(got an empty list)."
            )
        self._apply_transform_at_root = bool(apply_transform_at_root)
        self._root_transform = transform if self._apply_transform_at_root else None
        child_transform = None if self._apply_transform_at_root else transform
        self._datasets = [
            self._dataset_cls(
                root=root,
                action_horizon=action_horizon,
                episodes=episodes,
                video_backend=video_backend,
                transform=child_transform,
                observation_delta_indices=observation_delta_indices,
                observation_query_fn=observation_query_fn,
                state_action_query_fn=state_action_query_fn,
                state_keys=state_keys,
            )
            for root in roots
        ]
        self._offsets: List[int] = []
        total = 0
        for ds in self._datasets:
            self._offsets.append(total)
            total += len(ds)
        self._total = total
        self._stats: Optional[Dict] = None
        self._video_keys = self._datasets[0]._video_keys if self._datasets else []

    def __len__(self) -> int:
        return self._total

    def _locate_index(self, index: int) -> tuple[int, int]:
        # Locate the sub-dataset containing ``index`` by bisecting on the offsets.
        lo, hi = 0, len(self._datasets)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if self._offsets[mid] <= index:
                lo = mid
            else:
                hi = mid
        return lo, index - self._offsets[lo]

    def __getitem__(self, index: int) -> Dict[str, Any]:
        dataset_index, local_index = self._locate_index(index)
        sample = self._datasets[dataset_index][local_index]
        if self._apply_transform_at_root:
            sample["dataset_index"] = torch.tensor(dataset_index, dtype=torch.int64)
            sample["index"] = torch.tensor(index, dtype=torch.int64)
            if self._root_transform is not None:
                sample = self._root_transform(sample)
        return sample

    @property
    def _transform(self):
        if self._apply_transform_at_root:
            return self._root_transform
        return self._datasets[0]._transform if self._datasets else None

    @_transform.setter
    def _transform(self, transform: Optional[Callable]):
        if self._apply_transform_at_root:
            self._root_transform = transform
            return
        # dataloader.py sets dataset._transform; propagate to every sub-dataset.
        for ds in self._datasets:
            ds._transform = transform

    @property
    def meta(self):
        """Compatibility shim for stats access (matches LeRobotV2Dataset)."""
        class _Meta:
            pass
        m = _Meta()
        m.stats = self.stats
        m.camera_keys = self._video_keys
        return m

    @property
    def stats(self) -> Dict:
        """Aggregate per-suite stats (weighted by frame count) across sub-datasets."""
        if self._stats is None:
            per_suite = []
            for ds in self._datasets:
                raw = ds.stats
                per_suite.append(
                    {k: {sk: sv.numpy() if torch.is_tensor(sv) else sv for sk, sv in v.items()}
                     for k, v in raw.items()}
                )
            agg = aggregate_stats(per_suite)
            self._stats = {
                k: {sk: torch.as_tensor(sv) for sk, sv in v.items()}
                for k, v in agg.items()
            }
        return self._stats


class StreamingLeRobotV3Dataset(StreamingLeRobotDataset):
    """Decoupled VLA dataset built on top of StreamingLeRobotDataset (Iterable).

    Same decoupled interface as LeRobotV3Dataset but for streaming mode.
    Useful for large datasets that don't fit in memory.

    Args:
        repo_id: HuggingFace repo_id or local dataset identifier
        root: Path to local LeRobot v3.0 dataset root directory
        action_horizon: Number of future action steps (maps to chunk_size in PI05Config)
        episodes: Specific episode indices to load (None = all)
        image_transforms: Transform applied to visual modalities
        revision: Git revision (branch/tag/commit hash)
        tolerance_s: Timestamp tolerance for sync checks
        max_num_shards: Number of shards for streaming parallelism
        buffer_size: Shuffle buffer size for streaming
        seed: Random seed for reproducibility
        shuffle: Whether to shuffle data across exhaustions
    """

    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        action_horizon: int = 50,
        episodes: list[int] | None = None,
        image_transforms: Callable | None = None,
        revision: str | None = None,
        tolerance_s: float = 1e-4,
        max_num_shards: int = 16,
        buffer_size: int = 1000,
        seed: int = 42,
        shuffle: bool = True,
        transform: Callable | None = None,
    ):
        self._action_horizon = action_horizon
        self._transform = transform

        # Resolve root for reading info.json before parent __init__
        dataset_root = Path(root) if root is not None else None
        if dataset_root is not None and dataset_root.exists():
            info = _read_dataset_info(dataset_root)
        else:
            info = {}
        fps = info.get("fps", 10)

        # Build delta_timestamps: mirrors resolve_delta_timestamps for pi05
        delta_timestamps = _build_delta_timestamps(action_horizon, fps)

        # Call parent StreamingLeRobotDataset.__init__ with aligned parameters
        super().__init__(
            repo_id=repo_id,
            root=root,
            episodes=episodes,
            image_transforms=image_transforms,
            delta_timestamps=delta_timestamps,
            tolerance_s=tolerance_s,
            revision=revision,
            max_num_shards=max_num_shards,
            buffer_size=buffer_size,
            seed=seed,
            shuffle=shuffle,
        )

        logger.info(
            f"StreamingLeRobotV3Dataset: repo_id={repo_id}, "
            f"action_horizon={action_horizon}, fps={fps}, "
            f"max_num_shards={max_num_shards}"
        )

    def __iter__(self):
        for data in super().__iter__():
            if self._transform is not None:
                data = self._transform(data)
            yield data


def _build_lerobot_dataset(
    repo_id: str,
    root: str | Path | None = None,
    action_horizon: int = 50,
    streaming: bool = False,
    episodes: list[int] | None = None,
    image_transforms: Callable | None = None,
    revision: str | None = None,
    video_backend: str = "torchcodec",
    tolerance_s: float = 1e-4,
    buffer_size: int = 1000,
    seed: int = 42,
    shuffle: bool = True,
    lerobotdataset_version: str = "v3.0",
    observation_delta_indices: Optional[List[int]] = None,
    delta_timestamps_fn: Callable | None = None,
    **strategy_kwargs,
) -> Dataset:
    """Factory function to create VLA dataset with version dispatch.

    Args:
        lerobotdataset_version: Dataset format version ("v2.0", "v2.1", "v3.0").
            v2.0/v2.1 use JSONL metadata + one-parquet-per-episode (no lerobot lib needed).
            v3.0 uses lerobot official LeRobotDataset API.
        observation_delta_indices: Multi-frame observation offsets. For v2.0/v2.1
            these drive :class:`LeRobotV2Dataset`'s manual multi-frame decode; for
            v3.0 the multi-frame geometry is instead injected via a
            ``delta_timestamps_fn`` hook (see ``../fastwam/fastwam_dataset.py``).
        delta_timestamps_fn: Optional ``delta_timestamps_fn`` hook forwarded to the
            v3.0 map-style dataset (``**strategy_kwargs`` are forwarded alongside).
        (other training_args: see individual dataset classes)

    Returns:
        Dataset instance matching the requested version/streaming mode.
    """
    if lerobotdataset_version in ("v2.0", "v2.1"):
        dataset = LeRobotV2Dataset(
            root=root,
            action_horizon=action_horizon,
            episodes=episodes,
            video_backend=video_backend,
            observation_delta_indices=observation_delta_indices,
            observation_query_fn=strategy_kwargs.get("observation_query_fn"),
            state_action_query_fn=strategy_kwargs.get("state_action_query_fn"),
            state_keys=strategy_kwargs.get("state_keys", ("observation.state",)),
        )
    elif lerobotdataset_version == "v3.0":
        if strategy_kwargs.get("state_action_query_fn") is not None:
            raise ValueError(
                "LeRobotV3Dataset does not support state_action_query_fn; "
                "use delta_timestamps_fn or a v2 reader instead."
            )
        if streaming:
            dataset = StreamingLeRobotV3Dataset(
                repo_id=repo_id,
                root=root,
                action_horizon=action_horizon,
                episodes=episodes,
                image_transforms=image_transforms,
                revision=revision,
                tolerance_s=tolerance_s,
                buffer_size=buffer_size,
                seed=seed,
                shuffle=shuffle,
            )
        else:
            dataset = LeRobotV3Dataset(
                repo_id=repo_id,
                root=root,
                action_horizon=action_horizon,
                episodes=episodes,
                image_transforms=image_transforms,
                revision=revision,
                video_backend=video_backend,
                tolerance_s=tolerance_s,
                delta_timestamps_fn=delta_timestamps_fn,
                observation_delta_indices=observation_delta_indices,
                **strategy_kwargs,
            )
    else:
        raise ValueError(
            f"Unsupported lerobotdataset_version: '{lerobotdataset_version}'. "
            f"Supported: v2.0, v2.1, v3.0"
        )

    return dataset


def build_default_lerobot_dataset(model_cfg, data_cfg, training_args):
    """Default lerobot dataset build strategy (stock loongforge behaviour).

    This is the strategy selected by ``training_args.dataset_strategy == "default"``
    under ``--dataset-format lerobot_datasets``. It derives ``repo_id`` from
    ``--dataset-path`` and dispatches to the version-aware factory (``v2.0`` /
    ``v2.1`` / ``v3.0``, streaming or map-style).
    """
    dataset_path = training_args.dataset_path
    if not dataset_path:
        raise ValueError("Must specify --dataset-path")

    dataset_path = Path(dataset_path)
    repo_id = dataset_path.name

    return _build_lerobot_dataset(
        repo_id=repo_id,
        root=str(dataset_path),
        action_horizon=model_cfg.action_horizon,
        streaming=training_args.streaming,
        episodes=None,
        video_backend=training_args.video_backend,
        tolerance_s=1e-4,
        lerobotdataset_version=training_args.lerobotdataset_version,
    )

