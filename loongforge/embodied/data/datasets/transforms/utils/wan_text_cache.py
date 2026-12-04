# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared Wan T5 encoder and text-cache naming utilities."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import torch


def model_id_to_enc_id(model_id: str) -> str:
    """Convert a HuggingFace model ID to a filesystem-safe encoder identifier."""
    base = str(model_id).split("/")[-1]
    enc_id = re.sub(r"[^a-z0-9]+", "", base.lower())
    return enc_id or "textenc"


def resolve_dtype(dtype: str):
    """Map a dtype string (bf16/fp16/fp32 and aliases) to a torch.dtype."""
    normalized = dtype.lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype}")


def load_text_encoder(
    *,
    model_id: str,
    tokenizer_model_id: str,
    context_len: int,
    device: str,
    dtype: torch.dtype,
):
    """Load the Wan T5 text encoder and tokenizer from the configured model paths."""
    from loongforge.embodied.model.fastwam.wan.loader import _load_registered_model, _resolve_configs
    from loongforge.embodied.model.fastwam.wan.text_encoder import HuggingfaceTokenizer

    _, text_config, _, tokenizer_config = _resolve_configs(
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        redirect_common_files=True,
    )
    text_config.download_if_necessary()
    tokenizer_config.download_if_necessary()

    text_encoder = _load_registered_model(
        text_config.path,
        "wan_video_text_encoder",
        torch_dtype=dtype,
        device=device,
    ).eval()
    tokenizer = HuggingfaceTokenizer(
        name=tokenizer_config.path,
        seq_len=context_len,
        clean="whitespace",
    )
    return text_encoder, tokenizer


def encode_batch(text_encoder, tokenizer, prompts: list[str], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a batch of prompts and zero-pad positions beyond each sequence's true length."""
    ids, mask = tokenizer(prompts, return_mask=True, add_special_tokens=True)
    ids = ids.to(device)
    mask = mask.to(device, dtype=torch.bool)
    context = text_encoder(ids, mask)
    seq_lens = mask.gt(0).sum(dim=1).long()
    for index, seq_len in enumerate(seq_lens):
        context[index, seq_len:] = 0
    return context.cpu(), mask.cpu()


def cache_path(cache_dir: Path, prompt: str, context_len: int, enc_id: str) -> Path:
    """Return the cache file path for a given prompt, context length, and encoder id."""
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.t5_len{context_len}.{enc_id}.pt"
