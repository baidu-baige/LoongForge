# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared Wan T5 encoder and text-cache naming utilities."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

DEFAULT_ROBOT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def format_robot_prompt(task: str, template: str = DEFAULT_ROBOT_PROMPT) -> str:
    """Apply the shared robot prompt template unless the prompt is already formatted."""
    text = str(task)
    if text.startswith("A video recorded"):
        return text
    return template.format(task=text)


def extract_cached_text_payload(
    payload: Mapping[str, Any],
    *,
    expected_width: int | None = None,
    dtype: torch.dtype | None = None,
    require_mask: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Extract and detach ``(context, mask)`` tensors from a cached text payload."""
    context = None
    for key in ("context", "prompt_emb", "embedding"):
        if payload.get(key) is not None:
            context = payload[key]
            break
    if context is None:
        raise KeyError("Cached text payload is missing context/prompt_emb/embedding")

    mask = None
    for key in ("context_mask", "mask", "attention_mask"):
        if payload.get(key) is not None:
            mask = payload[key]
            break
    if require_mask and mask is None:
        raise KeyError("Cached text payload is missing context_mask/mask/attention_mask")

    context_tensor = torch.as_tensor(context).detach()
    if dtype is not None:
        context_tensor = context_tensor.to(dtype=dtype)
    if expected_width is not None and (context_tensor.ndim < 1 or context_tensor.shape[-1] != expected_width):
        raise ValueError(
            f"Cached text context must have trailing width {expected_width}, got shape {tuple(context_tensor.shape)}"
        )

    mask_tensor = torch.as_tensor(mask, dtype=torch.bool).detach() if mask is not None else None
    return context_tensor, mask_tensor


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
    from loongforge.embodied.model.fastwam.wan.loader import load_wan_text_encoder

    return load_wan_text_encoder(
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        context_len=context_len,
        device=device,
        dtype=dtype,
    )


def encode_batch(text_encoder, tokenizer, prompts: list[str], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a batch of prompts and zero-pad positions beyond each sequence's true length.

    Runs the encoder under ``torch.inference_mode()`` and clones the CPU outputs
    outside inference mode so callers receive normal tensors safe for autograd
    or in-place mutation as well as ``torch.save``.
    """
    with torch.inference_mode():
        ids, mask = tokenizer(prompts, return_mask=True, add_special_tokens=True)
        ids = ids.to(device)
        mask = mask.to(device, dtype=torch.bool)
        context = text_encoder(ids, mask)
        seq_lens = mask.gt(0).sum(dim=1).long()
        for index, seq_len in enumerate(seq_lens):
            context[index, seq_len:] = 0
        context_cpu = context.detach().cpu()
        mask_cpu = mask.cpu()
    return context_cpu.clone(), mask_cpu.clone()


def cache_path(cache_dir: Path, prompt: str, context_len: int, enc_id: str) -> Path:
    """Return the cache file path for a given prompt, context length, and encoder id."""
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.t5_len{context_len}.{enc_id}.pt"
