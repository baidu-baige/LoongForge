# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic and indexed x2robot datasets for WALL-WM VAP training."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from ..x2robot_dataset import X2RobotIndexedDataset, load_x2robot_config
from .actions import load_action_stats, validate_action_keys

__all__ = ["build_vap_dataset"]


class SyntheticVapDataset(Dataset):
    """Generate deterministic paired windows without external checkpoints or text files."""

    sampler = None

    def __init__(self, model, size, seed):
        self.model, self.size, self.seed = model, size, seed

    def __len__(self):
        return self.size

    def __getitem__(self, key):
        epoch, index = key if isinstance(key, tuple) else (0, key)
        gen = torch.Generator().manual_seed(self.seed + epoch * self.size + index)
        grid = self.model.input_geometry
        shape = (grid.frame_height, grid.frame_width)
        length = self.model.text_capacity
        video = torch.randint(256, (self.model.camera_count, 3, grid.num_frames, *shape),
                              generator=gen, dtype=torch.uint8)
        action = torch.rand((grid.action_horizon, grid.action_dim), generator=gen) * 2 - 1
        sample = dict(sample_id=f"{epoch}:{index}", video=video, prompt=f"task {index}",
                      video_camera_ids=torch.tensor([1, 0, 2]), action=action,
                      action_dof_mask=torch.ones_like(action, dtype=torch.bool),
                      text_hidden=torch.randn(length, self.model.text_feature_hidden_dim, generator=gen),
                      text_valid=torch.ones(length, dtype=torch.bool))
        if self.model.memory_slots:
            offsets = self.model.history_offsets
            valid = torch.tensor([True, *(index > d for d in reversed(offsets))])
            ages = torch.tensor([index, *reversed(offsets)]).masked_fill(~valid, 0)
            memory = torch.randint(256, (1, 3, self.model.memory_slots, *shape), generator=gen, dtype=torch.uint8)
            memory[:, :, ~valid] = 0
            if index == 0:
                memory[:, :, 0] = video[:1, :, 0]
            sample.update(memory_video=memory, memory_valid=valid, memory_age_steps=ages)
        return sample


class VapX2RobotDataset(X2RobotIndexedDataset):
    """Bind camera geometry, optional history and action statistics to an indexed dataset."""

    def __init__(self, path, model, data, stats, batch_size, *, seed=42, is_train=True, split="train"):
        config = _prepare_manifest(path, model, data, batch_size, seed, is_train)
        super().__init__(config, split=split, is_train=is_train)
        self.geometry, self.stats = model.input_geometry, stats
        self.camera_count = model.camera_count
        grid = self.geometry
        for source in self.source.sources:
            action = self.resolve_processor(source, "action", required=True)
            if action.action_horizon != grid.action_horizon:
                raise ValueError(f"Expected action horizon {grid.action_horizon} in source {source.name!r}")
            validate_action_keys(dict(obs_action_keys=action.obs_action_keys,
                                      predict_action_keys=action.predict_action_keys))
            vision = self.resolve_processor(source, "vision", required=True)
            if (vision.resize_mode == "fixed" and not vision.fixed_size_by_camera
                    and (vision.fixed_height, vision.fixed_width) != (grid.frame_height, grid.frame_width)):
                raise ValueError(f"Unexpected x2robot video size for source {source.name!r}")

        if model.memory_slots:
            from wall_x.data.backends.x2robot_v2.first_frame_memory import attach_episode_first_observation_processor

            attach_episode_first_observation_processor(self.source, model.history_offsets)

    def validate_episode(self, source, vision, ep) -> None:
        """Validate the required physical cameras and per-domain statistics."""
        from x2robot_utils.constants.camera import PHYSICAL_VIEW_IDS

        if not ep.cam_mapping or len(ep.cam_mapping) != self.camera_count:
            raise ValueError(f"Expected three x2robot cameras in {ep.path}")
        for view in ep.cam_mapping.values():
            if view not in PHYSICAL_VIEW_IDS:
                raise ValueError(f"Unknown physical camera {view!r} in {source.name!r}: {ep.path}")
            if vision.resize_mode == "fixed":
                size = vision.fixed_size_by_camera.get(view, (vision.fixed_height, vision.fixed_width))
                if size != (self.geometry.frame_height, self.geometry.frame_width):
                    raise ValueError(f"Unexpected camera size {size} for {view!r} in {ep.path}")
        if ep.episode_type not in self.stats:
            raise ValueError(f"No action statistics for {ep.episode_type!r} in source {source.name!r}")


def _prepare_manifest(path, model, data, batch_size, seed, is_train):
    """Validate sample-relative EE20 commands on the default and every local processor."""
    config = load_x2robot_config(path, batch_size=batch_size, seed=seed, augment=data.augment and is_train)
    dataset = config["dataset"]
    for name in ("vision", "action", "epilogue"):
        if not isinstance(dataset["processors"].get(name), dict):
            raise ValueError(f"Missing x2robot dataset.processors.{name}")
    for section in (dataset, *dataset["sources"]):
        action = section["processors"].get("action")
        if action is None:
            continue
        params = action["params"]
        offset = params.pop("prediction_start_offset", 1)
        chunk = params.pop("relative_action_chunk_size", None)
        if type(offset) is not int or offset != 1 or chunk is not None:
            raise ValueError("VAP requires sample-relative actions starting at the next frame")
    sampling = config.pop("vap_critical_window_sampling", None)
    if sampling is not None and (not isinstance(sampling, dict) or sampling.get("enabled", False) is not False):
        raise ValueError("VAP sample-relative actions do not support critical window sampling")
    grid, window = model.input_geometry, dataset["window"]
    if (window["action_horizon"], window["future_length"], window["future_interval"]) != (
            grid.action_horizon, data.future_length, grid.action_horizon // data.future_length):
        raise ValueError("x2robot window must match the paired VAP geometry")
    params = dataset["processors"]["action"]["params"]
    if not all(params.get(key) for key in ("predict_action_keys", "obs_action_keys")):
        raise ValueError("Expected prediction and observation keys in dataset.processors.action.params")
    validate_action_keys(params)
    _configure_vga(dataset["processors"]["epilogue"])
    return config


def _configure_vga(epilogue):
    """Keep physical targets for rebasing and retain all fields the batch adapter reads."""
    if epilogue["type"] != "vga":
        raise ValueError("VAP requires the VGA epilogue")
    options = epilogue["params"]
    options["keep_unnorm"] = True
    keys = options.get("output_keys")
    if keys is not None:
        # The unpacked VGA default whitelist is empty. The memory processor
        # adds its own fields after the dataset has been constructed.
        if keys == "default":
            keys = []
        if not isinstance(keys, (list, tuple)) or not all(isinstance(key, str) for key in keys):
            raise ValueError("VGA output_keys must be a sequence of keys, 'default' or null")
        required = ("obs", "next_obs", "instruction", "camera_names", "dof_mask", "action_valid_mask",
                    "unnorm_action")
        options["output_keys"] = list(dict.fromkeys((*keys, *required)))


def _action_stats(data_cfg, training_args):
    stats_path = data_cfg.norm_stats_path
    if not stats_path and training_args.pretrained_checkpoint:
        ckpt = Path(training_args.pretrained_checkpoint).expanduser()
        stats_path = (ckpt if ckpt.is_dir() else ckpt.parent) / "normalizer_action.pth"
    if not stats_path:
        raise ValueError("Set data.norm_stats_path to the VAP action statistics")
    return load_action_stats(Path(stats_path).expanduser())


def build_vap_dataset(model_cfg, data_cfg, training_args, *, is_train=True, split="train"):
    """Choose processing mode separately from the x2robot split for curated manifests."""
    if data_cfg.backend == "synthetic_wall_wm_2_0_vap":
        return SyntheticVapDataset(model_cfg, data_cfg.synthetic_size, training_args.seed)
    if not training_args.dataset_path:
        raise ValueError("VAP requires --dataset-path to an x2robot manifest or training recipe")
    root = Path(training_args.dataset_path).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Missing VAP dataset: {root}")
    if not root.is_file():
        raise ValueError(f"Expected an x2robot YAML file: {root}")
    stats = _action_stats(data_cfg, training_args)
    return VapX2RobotDataset(root, model_cfg, data_cfg, stats, training_args.per_device_batch_size,
                             seed=training_args.seed, is_train=is_train, split=split)
