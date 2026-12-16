# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared Hugging Face checkpoint helpers without training dependencies."""

import os
import sys
from pathlib import Path


def ensure_bridge_path():
    """Prefer this checkout's bridge, even when another project also exports tools."""
    root = Path(__file__).resolve().parent.parent
    paths = [str(root / "tools"), str(root)]
    if sys.path[:2] != paths:
        sys.path[:] = paths + [p for p in sys.path if p not in paths]


def is_hf_checkpoint(load_path):
    """Return whether the load directory contains HF weights or a shard index."""
    if load_path is None:
        return False
    names = (
        "model.safetensors.index.json",
        "model.safetensors",
        "pytorch_model.bin.index.json",
        "pytorch_model.bin",
    )
    return any(os.path.exists(os.path.join(load_path, name)) for name in names)


def resolve_convert_pp_layout(model_config):
    """VLMs keep pipeline layout on the foundation config, LLMs at the root."""
    layout = getattr(model_config, "pipeline_model_parallel_layout", None)
    if layout is None:
        foundation = getattr(model_config, "foundation", None)
        layout = getattr(foundation, "pipeline_model_parallel_layout", None)
    return layout if getattr(layout, "layout", None) is not None else None
