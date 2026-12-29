# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _build_on_tp_rank(rank, tmp_path):
    from loongforge.data.llm.blended_hf_dataset_builder import BlendedHuggingFaceDatasetBuilder
    from loongforge.data.llm.sft_dataset import SFTDataset

    config = SimpleNamespace(
        mock=False,
        blend=(["sample"], None),
        blend_per_split=None,
        dataset=["sample"],
        split_matrix=[(0.0, 1.0), None, None],
        dataset_config_file=tmp_path / "formats.yaml",
        path_to_cache=str(tmp_path / "cache"),
        is_tokenized=False,
    )

    class InMemorySFTDataset(SFTDataset):
        def _build_low_level_dataset(self, path_to_cache):
            assert rank == 0
            assert path_to_cache == config.path_to_cache
            cache_barrier.assert_not_called()
            self.sft_dataset = ["sample"]
            self.num_samples = len(self.sft_dataset)

    dist.init_process_group(
        "gloo",
        init_method=(tmp_path / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=15),
    )
    try:
        with (
            patch.object(dist, "barrier", wraps=dist.barrier) as cache_barrier,
            patch.object(InMemorySFTDataset, "_log_one_example"),
        ):
            splits = BlendedHuggingFaceDatasetBuilder(
                InMemorySFTDataset, [1, 0, 0], lambda: rank == 0, config
            ).build()

        # Megatron broadcasts its training flags after the dataset provider returns.
        flag = torch.tensor([int(splits[0] is not None)])
        dist.broadcast(flag, src=0)
        assert flag.item() == 1
        assert splits == ([["sample"], None, None] if rank == 0 else [None] * 3)
        cache_barrier.assert_called_once()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the Gloo backend")
def test_cached_raw_sft_synchronizes_skipped_tp_rank(tmp_path):
    (tmp_path / "formats.yaml").write_text("sample: {format: alpaca}\n", encoding="utf-8")
    mp.spawn(_build_on_tp_rank, args=(tmp_path,), nprocs=2)
