# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Check token and image packing independently of any model weights."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("side", ["left", "right"])
def test_sft_chunk_padding_and_bridge(side: str) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from loongforge.data.llm.sft_data_collator import DataCollatorForSupervisedDataset

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<pad>": 0})), pad_token="<pad>", padding_side=side,
    )
    collate = DataCollatorForSupervisedDataset(
        tokenizer=tokenizer, padding=True, pad_to_multiple_of=4, chunkpipe_base_length=3, chunkpipe_mtp_num_layers=1,
    )
    samples = [
        dict(input_ids=[1, 2, 3, 4], labels=[2, 3, 4, 5], attention_mask=[1] * 4,
             loss_mask=[0, 1, 1, 1], chunk_group_size=2, group_total_tokens=6),
        dict(input_ids=[5, 6, 7, 8], labels=[6, 7, 8, 9], attention_mask=[1] * 4,
             loss_mask=[1, 1, 1, 0], chunk_group_size=1, group_total_tokens=3),
    ]
    batch = collate(samples)
    assert batch["chunk_group_size"].tolist() == [2, 1]
    assert batch["group_total_tokens"].tolist() == [6, 3]
    assert batch["input_ids"][:, -1].tolist() == [4, 8]
    assert batch["labels"][:, -1].tolist() == [5, 9]
    assert batch["loss_mask"][:, -1].tolist() == [1, 0]
    pad = 0 if side == "left" else 3
    for key in ("input_ids", "attention_mask", "loss_mask"):
        assert batch[key][:, pad].count_nonzero() == 0
    assert (batch["labels"][:, pad] == -100).all()


def test_sequential_packing_obeys_token_and_image_limits() -> None:
    pytest.importorskip("megatron.energon", exc_type=ImportError)
    from loongforge.data.vlm.encoder.base.packer import Packer

    samples = [
        SimpleNamespace(tokens=torch.arange(length), imgs=[0] * images, index=i)
        for i, (length, images) in enumerate([(2, 1), (2, 1), (3, 0), (3, 0)])
    ]
    packs = Packer(SimpleNamespace(energon_pack_algo="sequential")).pack(samples, buffer_capacity=5, img_limit=1)
    assert [[x.index for x in group] for group in packs] == [[0], [1, 2], [3]]
