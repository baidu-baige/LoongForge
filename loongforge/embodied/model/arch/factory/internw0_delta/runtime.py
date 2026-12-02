# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Frozen VLM services owned by one training rank, outside the model tree."""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import sys

import torch

from .config import InternW0VlmEncoderConfig
from .vlm import _get, materialize_vlm_batch

COMMUNITY_COMMIT = "813b1d227908220804401e6b20ea577cd1eacd06"
QWEN_SOURCE_SHA256 = "a7ead25c6e2146ecc11f53c49aa75a321d3027a38d8cef1709308a02fa631dc3"


def resolve_community_qwen_source(source_root: str | None) -> Path:
    """Resolve and verify the pinned encoder file before it is imported."""
    source = source_root or os.environ.get("INTERNW0_DELTA_SOURCE_ROOT")
    if not source:
        raise ValueError("Set model.action_vlm_encoder.source_root or INTERNW0_DELTA_SOURCE_ROOT")
    root = Path(source).expanduser().resolve()
    relative = Path("wam/model/modules/understanding/qwen_vl_encoder.py")
    path = root / relative
    if not path.is_file():
        path = root / "src" / relative
    if not path.is_file():
        raise FileNotFoundError(f"InternW0 community Qwen encoder was not found under {root}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != QWEN_SOURCE_SHA256:
        raise ValueError(f"InternW0 Qwen source must match fixed community {COMMUNITY_COMMIT}: {path}")
    return path


def load_community_qwen_class(source_root: str | None):
    """Load just the pinned standalone encoder, without importing wam globals."""
    path = resolve_community_qwen_source(source_root)
    name = "_loongforge_internw0_qwen_" + QWEN_SOURCE_SHA256[:16]
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load InternW0 Qwen source: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return module.QwenVLUnderstandingEncoder


def build_frozen_vlm(config: InternW0VlmEncoderConfig, *, device: torch.device, dtype: torch.dtype):
    encoder_cls = load_community_qwen_class(config.source_root)
    return encoder_cls(
        vlm_model_path=config.model_path,
        device=device,
        dtype=dtype,
        prompt=config.prompt,
        trust_remote_code=config.trust_remote_code,
        train_vlm=False,
        vlm_gradient_checkpointing=False,
        save_vlm_weights=False,
        vlm_batch_size=config.vlm_batch_size,
        max_pixels=config.max_pixels,
        prompt_cache_size=config.prompt_cache_size,
        precompute_metadata=config.precompute_metadata,
    )


class InternW0TrainRuntime:
    """Lazy frozen encoder lifecycle owned by FinetuneTrainer, never workers."""

    def __init__(self, config: InternW0VlmEncoderConfig, *, width: int, device: torch.device, dtype: torch.dtype):
        self.config = config
        self.width = width
        self.device = torch.device(device)
        self.dtype = dtype
        self.encoder = None
        self.closed = False

    def _ensure_encoder(self):
        if self.closed:
            raise RuntimeError("InternW0 train runtime is closed")
        if self.encoder is None:
            # Lazy model initialization must not consume the training step RNG.
            devices = (
                [self.device.index if self.device.index is not None else torch.cuda.current_device()]
                if self.device.type == "cuda"
                else []
            )
            with torch.random.fork_rng(devices=devices):
                encoder = build_frozen_vlm(self.config, device=self.device, dtype=self.dtype)
            if int(encoder.context_dim) != self.width:
                raise ValueError(
                    f"InternW0 VLM hidden width {encoder.context_dim} does not match action width {self.width}"
                )
            encoder.requires_grad_(False)
            encoder.eval()
            self.encoder = encoder
        return self.encoder

    def on_after_train_batch_fetch(self, *, batch, completed_steps: int, micro_step: int) -> None:
        del completed_steps, micro_step
        if _get(batch, "vlm_miss_indices") is None:
            return
        materialize_vlm_batch(
            batch, encoder=self._ensure_encoder(), width=self.width, device=self.device, dtype=self.dtype
        )

    def close(self) -> None:
        self.encoder = None
        self.closed = True
