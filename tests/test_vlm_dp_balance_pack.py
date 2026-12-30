# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_pack_module():
    # pack.py only needs get_args from the Megatron engine.
    megatron = SimpleNamespace(
        get_args=lambda: SimpleNamespace(sequence_parallel=False),
        get_tokenizer=None,
    )
    stubs = {
        "loongforge": SimpleNamespace(),
        "loongforge.engines": SimpleNamespace(),
        "loongforge.engines.megatron": megatron,
    }
    with mock.patch.dict(sys.modules, stubs):
        return runpy.run_path(
            str(REPO_ROOT / "loongforge/data/dp_balance/rebalance/pack.py")
        )


class VlmDpBalancePackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pack = _load_pack_module()

    def _sample(self, kind, grid=(1, 2, 2), length=6):
        tokens = torch.zeros(1, length, dtype=torch.int64)
        thw = torch.tensor(grid)
        pixels = torch.zeros(int(thw.prod()), 8)
        fields = {
            "image": {"pixel_values_images": pixels, "image_thw": thw},
            "video": {"pixel_values_videos": pixels, "vid_thw": thw},
        }[kind]
        return self.pack["VLMDataSample"](
            tokens=tokens, labels=tokens, attn_mask=tokens.bool(), **fields
        )

    def test_grid_keeps_the_sample_dimension(self):
        grids = [(1, 2, 2), (1, 4, 2)]
        for kind in ("image", "video"):
            for count in (1, 2):
                with self.subTest(kind=kind, count=count):
                    samples = [self._sample(kind, grid) for grid in grids[:count]]
                    data = self.pack["pack_data_for_vlm"](samples)
                    self.assertEqual(
                        data[f"{kind}_grid_thw"].tolist(),
                        [list(grid) for grid in grids[:count]],
                    )


if __name__ == "__main__":
    unittest.main()
