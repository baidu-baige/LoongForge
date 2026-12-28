# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Indexed x2robot manifests, worker requests and CPU preflight."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
import yaml
from torch.utils.data import Dataset

__all__ = ["X2RobotIndexedDataset", "load_x2robot_config"]


def _load_config(path):
    from x2robot_dataset_v2.common.yaml_env import expand_environment, load_dataset_yaml, resolve_dataset_path

    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError(f"Expected an x2robot manifest or training recipe in {path}")
    if "dataset" not in config:
        # A training recipe can contain unrelated deployment variables for checkpoints and logs.
        data = config.get("data")
        manifest = data.get("dataset_config_path") if isinstance(data, dict) else None
        if not isinstance(manifest, str) or not manifest:
            raise ValueError("Expected an x2robot dataset YAML or data.dataset_config_path")
        path = Path(resolve_dataset_path(expand_environment(manifest, where=str(path)), str(path.parent)))
    config = load_dataset_yaml(path)
    if not isinstance(config, dict) or not isinstance(config.get("dataset"), dict):
        raise ValueError(f"Expected an x2robot dataset mapping in {path}")
    # Expand includes relative to their manifest before validating source overrides.
    if config["dataset"].get("sources_include"):
        from x2robot_dataset_v2.datasets.x2robot_dataset import _resolve_sources_include

        dataset = _resolve_sources_include(config["dataset"], str(path.parent))
        dataset.pop("sources_include")
        config["dataset"] = dataset
    return config


def _static_prompt(processor, episode):
    """Only resolve unconditional, frame-independent VG captions during CPU preflight."""
    from x2robot_dataset_v2.common.caption_utils import normalize_caption_text
    from x2robot_dataset_v2.processors.text.unified import TextProcessor
    from x2robot_dataset_v2.processors.text.vg_text_processor import VGTextProcessor

    if isinstance(processor, TextProcessor):
        processor = processor._strategy
    if (type(processor) is not VGTextProcessor or processor.enable_cfg or processor.instruction_key_prob is not None
            or episode.event_caption_source not in (None, "instruction") or episode.event_bounds is not None):
        return None
    caption = processor._resolve_event_caption(episode, Path(episode.path).name, 0, is_train=False)
    return normalize_caption_text(caption) if isinstance(caption, str) else None


def _check_indexed_dataset(dataset):
    """Indexed workers cannot refill batches or synchronize skips with other ranks."""
    if dataset.get("dataset_type") == "streaming":
        raise ValueError("Expected an indexed x2robot dataset")
    tolerance = dataset.get("bad_sample_tolerance") or {}
    if not isinstance(tolerance, dict):
        raise ValueError("dataset.bad_sample_tolerance must be a mapping")
    if tolerance.get("enabled"):
        if str(tolerance.get("all_bad_batch_policy", "raise")).strip().lower() == "synchronized_skip":
            raise ValueError("Indexed workers cannot synchronize skips. Set all_bad_batch_policy=raise")
        if tolerance.get("partial_batch_policy") == "refill":
            raise ValueError("Indexed workers do not support partial_batch_policy=refill. Use substitute")


def load_x2robot_config(path: Path, *, batch_size: int, seed: int, augment: bool) -> dict:
    """Resolve includes before updating source-local settings and the live sampler."""
    config = _load_config(path)
    dataset = config["dataset"]
    sampler = dataset.setdefault("sampler", {})
    sampler_seed = sampler.setdefault("seed", seed)
    if type(sampler_seed) is not int or sampler_seed < 0:
        raise ValueError("Use a nonnegative integer for dataset.sampler.seed or omit it")
    # A saved manifest can contain the writer's rank. Let the live process group shard the data.
    sampler.pop("rank", None)
    sampler.pop("num_replicas", None)
    sampler["batch_size"] = batch_size
    for section in (dataset, *dataset["sources"]):
        if section.get("processors") is None:
            section["processors"] = {}
        for name, processor in section["processors"].items():
            if not isinstance(processor, dict):
                continue
            if processor.get("params") is None:
                processor["params"] = {}
            if name != "vision" or augment:
                continue
            params = processor["params"]
            if params.get("use_globals"):
                params["use_globals"] = {k: v for k, v in params["use_globals"].items()
                                         if k != "cam_augmentation_args"}
            params["cam_augmentation_args"] = {}
    return config


class X2RobotIndexedDataset(Dataset):
    """Wrap an indexed source. Subclasses may check additional episode metadata."""

    def __init__(self, config: dict, *, split: str, is_train: bool):
        _check_indexed_dataset(config["dataset"])
        from x2robot_dataset_v2 import X2RobotDataset

        self.source, self.sampler = X2RobotDataset.from_config(config, split=split, is_train=is_train)
        for source in self.source.sources:
            if not source.total_frames:
                raise ValueError(f"No frames for x2robot source {source.name!r} in split {split!r}")

    def resolve_processor(self, source, name: str, *, required: bool = False):
        """Honor source overrides, including an explicit None that disables the default."""
        processor = source.resolve_processor(name, self.source._processors.get(name))
        if required and processor is None:
            raise ValueError(f"Missing {name} processor in source {source.name!r}")
        return processor

    def validate_episode(self, source, vision, ep) -> None:
        """Override to check source-specific metadata before probing camera files."""

    def validate_sources(self, *, check_prompt: Callable[[str], object] | None = None) -> None:
        """Check the selected episodes without decoding video or advancing the sampler."""
        from x2robot_dataset_v2.common.cam_video import resolve_cam_mp4, usable_mp4

        if not len(self.source):
            raise ValueError("No episodes in the selected x2robot split")
        for source in self.source.sources:
            vision = self.resolve_processor(source, "vision")
            text = self.resolve_processor(source, "text") if check_prompt is not None else None
            for ep in source.frame_index.iter_episodes():
                self.validate_episode(source, vision, ep)
                for camera in ep.cam_mapping or ():
                    path = resolve_cam_mp4(ep, camera)
                    if not usable_mp4(path):
                        raise FileNotFoundError(f"Missing or empty camera file: {path}")
                if check_prompt is not None and text is not None:
                    prompt = _static_prompt(text, ep)
                    if prompt is not None:
                        check_prompt(prompt)

    def __len__(self):
        return len(self.source)

    def __getitem__(self, key):
        epoch, index = key if isinstance(key, tuple) else (0, key)
        with _preserve_training_rng():
            self.source.set_epoch(epoch)
            return self.source[index]

    def collate(self, examples):
        """Run the upstream batch epilogue once and reject incomplete delivery."""
        with _preserve_training_rng():
            batch = self.source.collate_fn(examples)
        if batch.get("_x2robot_all_bad_batch"):
            raise RuntimeError("x2robot returned a synchronized skip for an all-bad batch")
        if len(batch["uid"]) != len(examples):
            raise ValueError("x2robot exhausted retries and returned fewer samples than requested")
        return batch


def _preserve_training_rng():
    """Upstream image transforms and batch generators can reseed the trainer with zero workers."""
    devices = [torch.cuda.current_device()] if torch.cuda.is_initialized() else []
    return torch.random.fork_rng(devices=devices)
