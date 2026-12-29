# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
PACK_PATH = REPO_ROOT / "loongforge/data/dp_balance/rebalance/pack.py"


def _load_pack():
    # Load only the VLM pack helpers so the test does not need Megatron.
    tree = ast.parse(PACK_PATH.read_text(encoding="utf-8"), filename=str(PACK_PATH))
    names = {"VLMDataSample", "pack_data_for_vlm"}
    body = [node for node in tree.body if getattr(node, "name", None) in names]
    namespace = {
        "torch": torch,
        "get_args": lambda: SimpleNamespace(sequence_parallel=False),
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(PACK_PATH), "exec"), namespace)
    return namespace


class PackDataForVlmTest(unittest.TestCase):
    def test_visual_grids_keep_sample_dim(self):
        pack = _load_pack()
        ids = torch.zeros(1, 6, dtype=torch.int64)

        for count in (1, 2):
            samples = [
                pack["VLMDataSample"](
                    ids, ids, ids.bool(),
                    pixel_values_images=torch.zeros(4, 8),
                    image_thw=torch.tensor([[1, 2, 2]]),
                    pixel_values_videos=torch.zeros(4, 8),
                    vid_thw=torch.tensor([[1, 2, 2]]),
                )
                for _ in range(count)
            ]
            batch = pack["pack_data_for_vlm"](samples)
            self.assertEqual(tuple(batch["image_grid_thw"].shape), (count, 3))
            self.assertEqual(tuple(batch["video_grid_thw"].shape), (count, 3))


if __name__ == "__main__":
    unittest.main()
