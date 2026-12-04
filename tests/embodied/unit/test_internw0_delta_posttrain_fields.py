# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Native EBench conversion preserves canonical masks and delta padding."""

import json

import numpy as np
import pandas as pd
import torch

from loongforge.embodied.data.datasets.internw0_delta.transforms.posttrain_fields import InternW0PosttrainFields


def test_ebench_joint_ee_aperture_pose_and_delta_padding(tmp_path):
    def stats(width):
        return {
            "global_mean": [0.0] * width,
            "global_std": [1.0] * width,
            "global_min": [-1.0] * width,
            "global_max": [1.0] * width,
        }

    payload = {
        kind: {"joints": stats(12), "gripper": stats(2), "base": stats(3), "ee": stats(12 if kind == "action" else 18)}
        for kind in ("action", "state")
    }
    path = tmp_path / "norm_stats.json"
    path.write_text(json.dumps(payload))
    joint = np.arange(12, dtype=np.float32) / 10
    finger = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    base = np.array([0.2, 0.3, 0.4], dtype=np.float32)
    pose = np.tile(np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32), 2)
    table = pd.DataFrame(
        {
            "action.joints": [joint],
            "state.joints": [joint],
            "action.gripper": [finger],
            "state.gripper": [finger],
            "action.base_delta": [base],
            "state.base": [base],
            "action.ee_pose_delta": [pose],
            "state.ee_pose": [pose],
        }
    )
    result = InternW0PosttrainFields("ebench_joint_ee", str(path))(table, 0, 2)
    assert result["action_is_pad"].tolist() == [False, True]
    torch.testing.assert_close(result["action"][:, 16], torch.tensor([0.3, 0.3]))
    torch.testing.assert_close(result["action"][:, 56], torch.tensor([0.7, 0.7]))
    torch.testing.assert_close(result["action"][0, 77:80], torch.from_numpy(base))
    assert result["action"][1, 77:80].count_nonzero() == 0
    assert result["action"][1, 7:13].count_nonzero() == 0
    assert torch.equal(result["proprio"][0, 10:16], torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
    assert (~result["action_dim_is_pad"]).sum() == 29
    assert (~result["proprio_dim_is_pad"]).sum() == 35
