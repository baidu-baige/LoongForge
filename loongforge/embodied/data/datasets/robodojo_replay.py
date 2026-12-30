# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Executed-only RoboDojo joint14 replay, one sample per complete VLA RPC."""

import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from torch.utils.data import Dataset

CAMERAS = ("head", "left_wrist", "right_wrist")
HORIZON = 10
JOINT_DIM = 14
MANIFEST_FORMAT = "robodojo-abs-joint14-v1"


def complete_rows(executed, path):
    if (
        executed.ndim != 1
        or not np.issubdtype(executed.dtype, np.integer)
        or np.any((executed < 1) | (executed > HORIZON))
    ):
        raise ValueError(f"Invalid executed lengths: {path}")
    return np.flatnonzero(executed == HORIZON)


def read_joint_columns(archive, path, n):
    state, actions = archive["state"], archive["actions"]
    if (
        state.shape != (n, JOINT_DIM)
        or actions.shape != (n, HORIZON, JOINT_DIM)
        or not np.issubdtype(state.dtype, np.floating)
        or not np.issubdtype(actions.dtype, np.floating)
        or not np.isfinite(state).all()
        or not np.isfinite(actions).all()
    ):
        raise ValueError(f"Invalid state/action columns: {path}")
    return state, actions


class RoboDojoReplayDataset(Dataset):
    def __init__(self, manifest_path, split):
        manifest_path = Path(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("format") != MANIFEST_FORMAT or split not in ("train", "val"):
            raise ValueError("Expected a RoboDojo joint14 manifest and train/val split")
        stats = {}
        for key in ("observation.state", "action"):
            lo, hi = (np.asarray(manifest["stats"][key][q], dtype=np.float32) for q in ("q01", "q99"))
            if (
                lo.shape != (JOINT_DIM,) or hi.shape != (JOINT_DIM,)
                or not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo > hi)
            ):
                raise ValueError(f"Invalid quantile statistics for {key}: {manifest_path}")
            stats[key] = {"q01": lo, "q99": hi}
        self.meta = SimpleNamespace(stats=stats)
        self.rows = []
        seen = set()
        for entry in manifest["episodes"]:
            shard = (manifest_path.parent / entry["path"]).resolve()
            if shard in seen or entry["split"] not in ("train", "val"):
                raise ValueError(f"Duplicate episode or invalid split: {shard}")
            seen.add(shard)
            if entry["split"] != split:
                continue
            with np.load(shard, allow_pickle=False) as archive:
                self.rows.extend((shard, int(i)) for i in complete_rows(archive["executed"], shard))
        if not self.rows:
            raise ValueError(f"No complete RPC chunks in {split}")

    def __len__(self):
        return len(self.rows)

    @staticmethod
    @lru_cache(maxsize=2)
    def _load(path):
        keys = ("prompt", *(f"{cam}_image" for cam in CAMERAS))
        with np.load(path, allow_pickle=False) as archive:
            n = len(archive["executed"])
            state, actions = read_joint_columns(archive, path, n)
            data = {k: archive[k] for k in keys}
        data.update(state=state, actions=actions)
        if data["prompt"].shape != (n,) or data["prompt"].dtype.kind != "U":
            raise ValueError(f"Invalid prompt column: {path}")
        for cam in CAMERAS:
            image = data[f"{cam}_image"]
            if image.dtype != np.uint8 or image.ndim != 4 or image.shape[0] != n or image.shape[-1] != 3:
                raise ValueError(f"Invalid camera column {cam}: {path}")
        return data

    def __getitem__(self, i):
        path, row = self.rows[i]
        data = self._load(path)
        return {
            "observation.state": data["state"][row].copy(),
            "action": data["actions"][row].copy(),
            "task": str(data["prompt"][row]),
            **{f"observation.images.{cam}": data[f"{cam}_image"][row].copy() for cam in CAMERAS},
        }


def build_robodojo_replay(model_cfg, data_cfg, training_args):
    if (
        model_cfg.model_type != "pi05"
        or model_cfg.action_horizon != HORIZON
        or model_cfg.state_dim != JOINT_DIM
        or model_cfg.action_dim != JOINT_DIM
        or model_cfg.max_action_dim < JOINT_DIM
        or data_cfg.num_images != len(CAMERAS)
        or data_cfg.use_aloha_pi_delta_actions
        or data_cfg.normalization_mode != "q99"
        or data_cfg.image_normalize_mode != "identity"
        or not data_cfg.action_use_statistics
        or not data_cfg.use_image_transform
        or not data_cfg.use_action_transform
        or data_cfg.action_transform_horizon not in (None, HORIZON)
        or data_cfg.action_transform_max_action_dim not in (None, model_cfg.max_action_dim)
    ):
        raise ValueError("RoboDojo replay requires the absolute joint14, 10-step pi05 recipe")
    return RoboDojoReplayDataset(training_args.dataset_path, training_args.split)
