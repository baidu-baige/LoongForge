# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the MolmoSpaces adapter and planner."""

from __future__ import annotations

import numpy as np
import pytest

from loongforge.evaluation.embodied.adapters.molmospaces import (
    MOLMOSPACES_ACTION_DIM,
    MOLMOSPACES_GRIPPER_CLOSED_QPOS,
    MolmoSpacesAdapter,
)
from loongforge.evaluation.embodied.orchestrator.planning import benchmark_family, plan_shards
from loongforge.evaluation.embodied.payload_builders.cosmos3 import compose_cosmos3_image


def _obs(gripper_qpos: float = 0.0) -> list:
    """MolmoSpaces passes a one-element list of per-camera frames plus qpos groups."""
    return [
        {
            "wrist_camera": np.full((368, 640, 3), 5, dtype=np.uint8),
            "exo_camera_1": np.full((368, 640, 3), 50, dtype=np.uint8),
            "qpos": {
                "arm": np.arange(7, dtype=np.float64) * 0.1,
                "gripper": np.asarray([gripper_qpos, gripper_qpos]),
                "base": np.zeros(0),
            },
        }
    ]


def test_obs_to_canonical_views_and_state() -> None:
    """Wrist + one exterior view; the exterior fills primary/left/right; DROID 8D state."""
    adapter = MolmoSpacesAdapter(task_name="ms_pick_v1")
    canonical = adapter.obs_to_canonical(
        _obs(gripper_qpos=MOLMOSPACES_GRIPPER_CLOSED_QPOS / 2), {"instruction": "Pick up a white bowl"}
    )

    images = canonical["images"]
    assert int(images["wrist"][0, 0, 0]) == 5
    assert images["primary"] is images["left"] is images["right"]
    assert int(images["left"][0, 0, 0]) == 50
    joint = canonical["state_raw"]["joint"]
    assert joint.shape == (MOLMOSPACES_ACTION_DIM,)
    assert joint.dtype == np.float32
    assert joint[:7].tolist() == pytest.approx((np.arange(7) * 0.1).tolist())
    assert joint[7] == pytest.approx(0.5)
    assert canonical["instruction"] == "Pick up a white bowl"
    assert canonical["meta"]["benchmark"] == "molmospaces"
    assert canonical["meta"]["control_hz"] == 15


def test_gripper_state_is_clipped() -> None:
    """Finger qpos past the closed limit still maps into [0, 1]."""
    adapter = MolmoSpacesAdapter()
    canonical = adapter.obs_to_canonical(_obs(gripper_qpos=1.0), {})
    assert canonical["state_raw"]["joint"][7] == pytest.approx(1.0)


def test_obs_to_canonical_requires_cameras_and_qpos() -> None:
    """Missing views must fail loudly instead of silently scoring 0."""
    adapter = MolmoSpacesAdapter()
    obs = _obs()[0]
    del obs["exo_camera_1"]
    with pytest.raises(KeyError):
        adapter.obs_to_canonical(obs, {})


def test_action_from_canonical_binary_gripper() -> None:
    """Absolute joints pass through; gripper uses the official 0.5 -> {0, 255} rule."""
    adapter = MolmoSpacesAdapter()
    action = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0], dtype=np.float32)
    env_action = adapter.action_from_canonical({"actions": action})
    assert env_action["arm"].tolist() == pytest.approx(action[:7].tolist())
    assert env_action["gripper"].tolist() == [255.0]
    action[7] = 0.2
    assert adapter.action_from_canonical({"actions": action})["gripper"].tolist() == [0.0]
    with pytest.raises(ValueError):
        adapter.action_from_canonical({"actions": np.zeros(7)})


def test_cosmos3_mosaic_from_molmospaces_views() -> None:
    """Cosmos3 packs wrist over (exterior | exterior) into a 540 x 640 frame."""
    canonical = MolmoSpacesAdapter().obs_to_canonical(_obs(), {})
    image = compose_cosmos3_image(canonical["images"])
    assert image.shape == (540, 640, 3)


def test_planner_one_shard_per_episode() -> None:
    """Each shard plays one global benchmark index; offsets are honoured."""
    config = {
        "benchmark": {
            "name": "molmospaces",
            "task_name": "ms_pick_v1",
            "episodes_per_task": 3,
            "episode_offset": 2,
        }
    }
    assert benchmark_family(config) == "molmospaces"
    shards = plan_shards(config, 4)
    assert [shard["overrides"]["benchmark"]["episode_idx"] for shard in shards] == [2, 3, 4]
    assert sum(shard["expected"] for shard in shards) == 3
    assert shards[0]["id"] == "ms_pick_v1/episode=2"
