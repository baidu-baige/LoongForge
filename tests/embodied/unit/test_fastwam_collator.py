# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""The FastWAM collator must hand back tensors a DataLoader worker can send.

``text_embeds/*.pt`` stores the text encoder's output with ``requires_grad``
still set, so stacking those leaves used to produce a non-leaf tensor carrying
a graph. ``reduce_tensor`` refuses to serialise such a tensor, which stopped
every run with ``num_workers > 0`` before the first step, and with no workers
it only cost a backward pass nobody reads.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch

from loongforge.embodied.data.datasets.fastwam.transforms.fastwam_collator import (
    FastWAMPreprocessor)

CONTEXT_LEN = 4
TEXT_DIM = 8
PROMPT = "turn on the stove"


def _write_cache(cache_dir: Path, model_id: str) -> torch.Tensor:
    """Write one cache entry whose context still requires grad, as the real ones do."""
    enc_id = "".join(c for c in model_id.split("/")[-1].lower() if c.isalnum())
    digest = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
    context = torch.randn(CONTEXT_LEN, TEXT_DIM, requires_grad=True)
    mask = torch.tensor([True, True, False, False])
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"context": context, "mask": mask},
               cache_dir / f"{digest}.t5_len{CONTEXT_LEN}.{enc_id}.pt")
    return context


def _preprocessor(cache_dir: Path, model_id: str) -> FastWAMPreprocessor:
    model_cfg = SimpleNamespace(
        tokenizer_max_len=CONTEXT_LEN,
        video_dit_config={"text_dim": TEXT_DIM},
        model_id=model_id,
        action_horizon=3,
    )
    data_cfg = SimpleNamespace(
        num_video_frames=2,
        text_embedding_cache_dir=str(cache_dir),
    )
    return FastWAMPreprocessor(model_cfg, data_cfg)


def _example() -> dict:
    return {
        "video": torch.zeros(3, 2, 8, 8),
        "action": torch.zeros(3, 7),
        "prompt": PROMPT,
    }


def test_a_cached_context_leaves_the_collator_without_a_graph(tmp_path):
    """No field of the collated batch may carry autograd state."""
    model_id = "Wan-AI/Wan2.2-TI2V-5B"
    _write_cache(tmp_path, model_id)
    batch = _preprocessor(tmp_path, model_id)([_example(), _example()])

    for field in batch.__dataclass_fields__:
        value = getattr(batch, field)
        if isinstance(value, torch.Tensor):
            assert not value.requires_grad, field
            assert value.grad_fn is None, field


def test_detaching_the_context_keeps_the_masked_positions_zero(tmp_path):
    """``detach()`` changes ownership of the graph, never the values."""
    model_id = "Wan-AI/Wan2.2-TI2V-5B"
    context = _write_cache(tmp_path, model_id)
    batch = _preprocessor(tmp_path, model_id)([_example()])

    assert batch.context.shape == (1, CONTEXT_LEN, TEXT_DIM)
    assert torch.equal(batch.context[0, :2], context[:2].float())
    assert torch.count_nonzero(batch.context[0, 2:]) == 0
