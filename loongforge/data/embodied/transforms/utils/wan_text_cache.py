# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared Wan T5 prompt formatting and text cache format."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from string import Formatter
from typing import Any

import torch

# FastWAM, VPP2 and InternW0-Delta share DEFAULT_PROMPT in datasets/lerobot/robot_video_dataset.py.
# The rendered UTF-8 bytes also identify precomputed T5 cache entries.
DEFAULT_ROBOT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


@lru_cache(maxsize=64)
def _prompt_parts(template: str) -> tuple[str, str]:
    """Parse one plain task slot, preserving literal braces and whitespace."""
    prefix = suffix = ""
    found = False
    for literal, name, spec, conversion in Formatter().parse(template):
        if found:
            suffix += literal
        else:
            prefix += literal
        if name is not None:
            if found or name != "task" or spec or conversion is not None:
                raise ValueError("expected exactly one plain {task} field")
            found = True
    if not found:
        raise ValueError("missing {task} field")
    return prefix, suffix


def validate_prompt_template(template: str, *, field: str) -> None:
    """Reject malformed templates before reading data or loading an encoder."""
    if not isinstance(template, str):
        raise ValueError(f"{field} must be a string")
    try:
        _prompt_parts(template)
    except ValueError as error:
        raise ValueError(f"{field}: {error}") from error


def format_robot_prompt(task: str, template: str = DEFAULT_ROBOT_PROMPT) -> str:
    """Accept raw tasks and already rendered prompts from legacy mixed inputs."""
    text = str(task)
    prefix, suffix = _prompt_parts(template)
    if len(text) >= len(prefix) + len(suffix) and text.startswith(prefix) and text.endswith(suffix):
        return text
    return prefix + text + suffix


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


def cache_path(cache_dir: Path, prompt: str, context_len: int, enc_id: str) -> Path:
    """Return the cache file path for a given prompt, context length, and encoder id."""
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.t5_len{context_len}.{enc_id}.pt"


def text_cache_payload(
    context: torch.Tensor, mask: torch.Tensor, *,
    prompt: str, model_id: str, tokenizer_model_id: str, context_len: int,
) -> dict[str, Any]:
    """Build one Wan T5 cache entry, including its encoder metadata."""
    return {
        "context": context.float(),
        "mask": mask.bool(),
        "prompt": prompt,
        "model_id": model_id,
        "tokenizer_model_id": tokenizer_model_id,
        "context_len": context_len,
    }
