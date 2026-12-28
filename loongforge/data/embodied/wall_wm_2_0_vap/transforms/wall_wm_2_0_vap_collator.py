# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Collate complete paired VAP windows without changing their sample identity."""

from dataclasses import dataclass, fields
from typing import ClassVar

import torch
from torch import Tensor
from torch.utils.data import default_collate

from ...transforms.collator import BasePreprocessor, PreparedBatch, register_preprocessor
from ..actions import prepare_actions

__all__ = ["WallWm20VapPreparedBatch", "WallWm20VapPreprocessor"]


@dataclass
class WallWm20VapPreparedBatch(PreparedBatch):
    """Raw video, action labels and optional history or synthetic text features."""

    # The shell selects valid VAE slots on the host and transfers the mask for attention.
    cpu_only_fields: ClassVar[frozenset[str]] = frozenset({"memory_valid"})

    sample_id: list[str]
    video: Tensor
    video_camera_ids: Tensor
    action: Tensor
    action_dof_mask: Tensor
    prompt: list[str]
    memory_video: Tensor | None = None
    memory_valid: Tensor | None = None
    memory_age_steps: Tensor | None = None
    text_hidden: Tensor | None = None
    text_valid: Tensor | None = None

    def to_sample(self) -> dict:
        return {f.name: value for f in fields(self) if (value := getattr(self, f.name)) is not None}


@register_preprocessor("wall_wm_2_0_vap")
class WallWm20VapPreprocessor(BasePreprocessor):
    """Collate synthetic windows or delegate to the indexed batch adapter."""

    @classmethod
    def from_config(cls, model_cfg, data_cfg, training_args=None, dataset_stats=None, dataset=None):
        if data_cfg.backend == "x2robot_v2":
            return _X2RobotPreprocessor(model_cfg, dataset)
        return cls()

    def __call__(self, examples):
        if not examples or any(example.keys() != examples[0].keys() for example in examples):
            raise ValueError("Expected a nonempty batch of VAP samples with the same fields")
        return WallWm20VapPreparedBatch(**default_collate(examples))


class _X2RobotPreprocessor(BasePreprocessor):
    """Map a collated VGA batch to paired VAP windows."""

    def __init__(self, model, dataset):
        self.collate = dataset.collate
        self.geometry = model.input_geometry
        self.camera_count = model.camera_count
        self.memory_slots = model.memory_slots
        self.stats = dataset.stats

    def _actions(self, batch):
        if "unnorm_action" not in batch:
            raise ValueError("x2robot must return physical unnorm_action before VAP normalization")
        actions = batch["unnorm_action"]
        grid = self.geometry
        if actions.shape != (len(batch["uid"]), grid.action_horizon, grid.action_dim):
            raise ValueError("Expected the configured action horizon with 20 dimensions")
        dof_mask = batch["dof_mask"]
        if dof_mask.shape != actions.shape or not ((dof_mask == 0) | (dof_mask == 1)).all():
            raise ValueError("Invalid x2robot dof_mask")
        dof_mask = dof_mask.bool()
        # Mixed batches can have distinct normalization domains. Retain finite time padding as input.
        names = batch["dataset_name"]
        actions = torch.stack([
            prepare_actions(action, valid, self.stats, name)
            for action, valid, name in zip(actions, dof_mask, names, strict=True)
        ])
        action_valid_mask = batch.get("action_valid_mask")
        if action_valid_mask is None:
            return actions, dof_mask
        if action_valid_mask.shape == actions.shape[:2]:
            action_valid_mask = action_valid_mask.unsqueeze(-1).expand_as(actions)
        if (action_valid_mask.shape != actions.shape
                or not ((action_valid_mask == 0) | (action_valid_mask == 1)).all()):
            raise ValueError("Invalid x2robot action_valid_mask")
        return actions, dof_mask & action_valid_mask.bool()

    def __call__(self, examples):
        from x2robot_utils.constants.camera import PHYSICAL_VIEW_IDS

        if not examples:
            raise ValueError("Expected a nonempty VAP batch")
        batch = self.collate(examples)
        ids = [f"{uid}:{frame}" for uid, frame in zip(batch["uid"], batch["frame"], strict=True)]
        cameras = torch.tensor([[PHYSICAL_VIEW_IDS[name] for name in names] for names in batch["camera_names"]])
        if cameras.shape != (len(ids), self.camera_count):
            raise ValueError("Expected three x2robot cameras per sample")
        video = []
        for idx in range(self.camera_count):
            key = f"view{idx + 1}"
            frames = torch.cat((batch["obs"][key][:, -1:], batch["next_obs"][key]), dim=1)
            if frames.shape[:2] != (len(ids), self.geometry.num_frames):
                raise ValueError("Expected one current frame and two future video chunks")
            video.append(frames.permute(0, 4, 1, 2, 3))
        action, effective_dof_mask = self._actions(batch)
        result = WallWm20VapPreparedBatch(
            sample_id=ids, prompt=batch["instruction"], video=torch.stack(video, dim=1),
            video_camera_ids=cameras, action=action, action_dof_mask=effective_dof_mask)
        if self.memory_slots:
            result.memory_video = batch["episode_first_obs"]["view1"].permute(0, 4, 1, 2, 3).unsqueeze(1).contiguous()
            if self.memory_slots == 1:
                ages = torch.as_tensor(batch["episode_first_memory_age_steps"], dtype=torch.long)
                result.memory_age_steps = ages.reshape(len(ids), 1)
                result.memory_valid = torch.ones_like(result.memory_age_steps, dtype=torch.bool)
            else:
                result.memory_age_steps = batch["memory_age_steps"]
                result.memory_valid = batch["memory_valid"]
        return result
