# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

# Original source licensed under MIT.
# Copyright (c) 2026 InternW0-Delta team
# Adapted from InternW0-Delta 813b1d2, src/wam/model/modules/understanding/qwen_vl_encoder.py.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Frozen online VLM tower using a Transformers Qwen-VL backbone."""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
from torch import Tensor
from torch.nn import functional as F

from ..encoders import FrozenEncoder

logger = logging.getLogger(__name__)

__all__ = ["QwenVLEncoder", "QwenVLEncoderConfig"]


@dataclass
class QwenVLEncoderConfig:
    """Serializable options for a rank-local frozen online VLM tower.

    Kept mutable because OmegaConf marks nested frozen dataclasses read-only
    during dotlist merge.
    """

    model_path: Optional[str] = None
    trust_remote_code: bool = False
    prompt: Optional[str] = None
    vlm_batch_size: int = 0
    max_pixels: int = 65536
    prompt_cache_size: int = 256
    precompute_metadata: bool = False

    def __post_init__(self) -> None:
        self.model_path = (self.model_path or "").strip() or None
        if self.vlm_batch_size < 0 or self.prompt_cache_size < 0 or self.max_pixels <= 0:
            raise ValueError("VLM batch/cache sizes must be non-negative and max_pixels positive")

    @property
    def is_configured(self) -> bool:
        """Whether this tower config specifies a model weight path."""
        return bool(self.model_path)


_DEFAULT_PROMPT = (
    "Given the current multi-camera observation and task instruction, "
    "represent the task-relevant visual state needed to choose the next action."
)


def _model_location(path: str) -> str:
    """Accept a model directory, HF cache root, or Hub model ID."""
    root = Path(path).expanduser()
    snapshots = root / "snapshots"
    if snapshots.is_dir():
        main_ref = root / "refs" / "main"
        if main_ref.is_file():
            snapshot = snapshots / main_ref.read_text(encoding="utf-8").strip()
            if snapshot.is_dir():
                return str(snapshot)
        available = sorted(snapshot for snapshot in snapshots.iterdir() if snapshot.is_dir())
        if available:
            return str(available[-1])
    return str(root)


def _camera_label(name: str) -> str:
    name = name.strip()
    key = name.lower().replace("-", "_").rsplit("/", 1)[-1].rsplit(".", 1)[-1]
    for side in ("left", "right"):
        if side in key and ("wrist" in key or "hand" in key):
            return f"{side} wrist camera"
    if "wrist" in key or key in {"hand", "hand_rgb"}:
        return "wrist camera"
    if any(part in key for part in ("head", "high", "base")):
        return "head/front camera"
    if key in {"image", "rgb", "main"}:
        return "main camera"
    return key.replace("_", " ") or name


def _vision_metadata_helpers():
    try:
        from transformers.vision_utils import (
            get_vision_bilinear_indices_and_weights, get_vision_cu_seqlens, get_vision_position_ids,
        )
    except ImportError:
        logger.warning("VLM vision metadata precompute is unavailable in this Transformers version")
        return None
    return get_vision_bilinear_indices_and_weights, get_vision_cu_seqlens, get_vision_position_ids


class QwenVLEncoder(FrozenEncoder):
    """Encode current camera views and task text into frozen conditioning context."""

    def __init__(
        self,
        *,
        spec: Any = None,
        config: QwenVLEncoderConfig,
        device: torch.device,
        dtype: torch.dtype,
        prompt_formatter: Callable[[str, int, str], str] | None = None,
    ) -> None:
        super().__init__()
        del spec
        from transformers import AutoModelForImageTextToText, AutoProcessor

        model_path = (config.model_path or "").strip()
        if not model_path:
            raise ValueError("Online VLM tower requires a non-empty config.model_path")
        path = _model_location(model_path)
        self.processor = AutoProcessor.from_pretrained(
            path, trust_remote_code=config.trust_remote_code, max_pixels=config.max_pixels,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, dtype=dtype, device_map=None, trust_remote_code=config.trust_remote_code,
        ).to(device=device, dtype=dtype)
        if not hasattr(self.model, "model"):
            raise TypeError("QwenVLEncoder requires a backbone that returns last_hidden_state")
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False
        text_config = getattr(self.model.config, "text_config", self.model.config)
        self.context_dim = int(text_config.hidden_size)
        first_param = next(self.model.parameters(), None)
        first_float = next((p for p in self.model.parameters() if p.is_floating_point()), None)
        if first_param is not None:
            resolved_device = first_param.device
        else:
            resolved_device = torch.device(device)
            if resolved_device.type == "cuda" and resolved_device.index is None:
                resolved_device = torch.device("cuda", torch.cuda.current_device())
        self.device = resolved_device
        self.dtype = first_float.dtype if first_float is not None else dtype
        self.prompt = config.prompt or _DEFAULT_PROMPT
        self.vlm_batch_size = config.vlm_batch_size
        self.prompt_cache_size = config.prompt_cache_size
        self._prompt_formatter = prompt_formatter
        self._vision_helpers = _vision_metadata_helpers() if config.precompute_metadata else None
        self._prompt_cache: OrderedDict[tuple[str, int, str], str] = OrderedDict()
        self._vision_cache: OrderedDict[tuple[int, ...], dict[str, Tensor]] = OrderedDict()
        self._freeze()

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if not recurse:
            return self
        first_param = next(self.model.parameters(), None)
        if first_param is not None and first_param.device != self.device:
            self.device = first_param.device
            self._vision_cache.clear()
            inner = getattr(self.model, "model", None)
            if inner is not None and hasattr(inner, "rope_deltas"):
                inner.rope_deltas = None
        first_float = next((p for p in self.model.parameters() if p.is_floating_point()), None)
        if first_float is not None:
            self.dtype = first_float.dtype
        return self

    def _format_prompt(self, prompt: str, image_count: int, view_names: str) -> str:
        if self._prompt_formatter is not None:
            return self._prompt_formatter(prompt, image_count, view_names)
        key = (prompt, image_count, view_names)
        if key in self._prompt_cache:
            self._prompt_cache.move_to_end(key)
            return self._prompt_cache[key]

        prompt = prompt.strip()
        marker = "executing the following instruction:"
        start = prompt.lower().find(marker)
        if start >= 0:
            prompt = prompt[start + len(marker):].strip().rstrip(".")
        names = view_names.split("|") if view_names else []
        views = [
            _camera_label(names[index]) if index < len(names) and names[index] else f"camera view {index + 1}"
            for index in range(image_count)
        ]
        instruction = (
            f"Task: {prompt}\n"
            "Observations:\n"
            f"- Frame 1: Current observation; views={', '.join(views)}.\n"
            f"Input Images: {image_count}; ordered by temporal frame, then camera view.\n"
            f"Output: {self.prompt}"
        )
        text = instruction
        if hasattr(self.processor, "apply_chat_template"):
            content = [{"type": "image"} for _ in range(image_count)]
            content.append({"type": "text", "text": instruction})
            text = self.processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
            )
        if self.prompt_cache_size:
            self._prompt_cache[key] = text
            if len(self._prompt_cache) > self.prompt_cache_size:
                self._prompt_cache.popitem(last=False)
        return text

    def _vision_metadata(self, grid: Tensor) -> dict[str, Tensor]:
        key = tuple(grid.flatten().tolist())
        if key in self._vision_cache:
            self._vision_cache.move_to_end(key)
            return self._vision_cache[key]

        bilinear_indices_and_weights, vision_cu_seqlens, vision_position_ids = self._vision_helpers
        visual = self.model.model.visual
        merge = visual.config.spatial_merge_size
        device_grid = grid.to(device=self.device)
        indices, weights = bilinear_indices_and_weights(
            device_grid, num_grid_per_side=visual.num_grid_per_side, spatial_merge_size=merge,
        )
        cu_seqlens = vision_cu_seqlens(grid)
        attention_backend = getattr(visual.config, "_attn_implementation", None) or ""
        if attention_backend.startswith("flash_attention"):
            cu_seqlens = cu_seqlens.to(device=self.device)
        metadata = {
            "image_bilinear_indices": indices,
            "image_bilinear_weights": weights,
            "image_position_ids": vision_position_ids(device_grid, spatial_merge_size=merge),
            "image_cu_seqlens": cu_seqlens,
        }
        self._vision_cache[key] = metadata
        if len(self._vision_cache) > 16:
            self._vision_cache.popitem(last=False)
        return metadata

    def _prepare_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        required = ("input_ids", "mm_token_type_ids", "image_grid_thw")
        if self._vision_helpers is not None and all(key in inputs for key in required):
            input_ids, token_types, grid = (inputs[key].cpu() for key in required)
            mask = inputs.get("attention_mask")
            positions, deltas = self.model.model.get_rope_index(
                input_ids=input_ids, mm_token_type_ids=token_types, image_grid_thw=grid,
                attention_mask=None if mask is None else mask.cpu(),
            )
            inputs.update(self._vision_metadata(grid))
            inputs.update(position_ids=positions, image_grid_thw=grid)
            self.model.model.rope_deltas = deltas.to(device=self.device)
            keep_original = {"image_grid_thw", "image_cu_seqlens", "image_bilinear_weights"}
        else:
            keep_original = set()
        return {
            key: value.to(device=self.device, dtype=self.dtype if value.is_floating_point() else value.dtype)
            if isinstance(value, Tensor) and key not in keep_original else value
            for key, value in inputs.items()
        }

    def _encode(self, texts: list[str], views: list[list[Tensor]]) -> tuple[Tensor, Tensor]:
        inputs = self.processor(
            text=texts, images=[image for images in views for image in images], return_tensors="pt", padding=True,
            images_kwargs={"do_rescale": False, "input_data_format": "channels_first", "device": self.device},
        )
        inputs = self._prepare_inputs(dict(inputs))
        hidden = self.model.model(**inputs, return_dict=True, use_cache=False).last_hidden_state.to(dtype=self.dtype)
        if hidden.ndim == 2 and len(texts) == 1:
            hidden = hidden.unsqueeze(0)
        if hidden.ndim != 3 or hidden.shape[0] != len(texts):
            raise ValueError(f"VLM hidden states must have shape [B,L,D], got {tuple(hidden.shape)}")
        mask = inputs.get("attention_mask")
        if mask is None:
            mask = torch.ones(hidden.shape[:2], dtype=torch.bool, device=self.device)
        else:
            mask = mask.to(device=self.device, dtype=torch.bool)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0)
            if mask.shape != hidden.shape[:2]:
                raise ValueError("VLM attention mask must match the first two hidden-state axes")
        return hidden, mask

    @torch.no_grad()
    def forward(self, *, frames: Tensor, prompts: Sequence[str], view_names: Sequence[str] | None = None,
                view_valid_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if frames.ndim != 6 or frames.shape[1] != 1:
            raise ValueError("VLM frames must contain one observation per sample in [B,1,V,C,H,W] format")
        batch_size = frames.shape[0]
        if not batch_size or len(prompts) != batch_size or (view_names is not None and len(view_names) != batch_size):
            raise ValueError("VLM prompts and camera names must correspond to a nonempty image batch")
        if view_valid_mask is None:
            view_valid_mask = torch.ones(frames.shape[:3], dtype=torch.bool)
        elif view_valid_mask.shape != frames.shape[:3]:
            raise ValueError("VLM camera mask must match the [B,1,V] image axes")
        valid = view_valid_mask.to(device="cpu", dtype=torch.bool)[:, 0].tolist()
        frames = frames[:, 0].detach().to(device=self.device, dtype=torch.float32).div(255.0)
        names = view_names if view_names is not None else [""] * batch_size
        views = [[image for image, enabled in zip(sample.unbind(0), row, strict=True) if enabled]
                 for sample, row in zip(frames.unbind(0), valid, strict=True)]
        if any(not row for row in views):
            raise ValueError("Each VLM input must contain at least one valid camera view")
        texts = []
        for prompt, images, name, camera_validity in zip(prompts, views, names, valid, strict=True):
            camera_names = name.split("|") if name else []
            visible_names = [
                camera_names[index] if index < len(camera_names) else ""
                for index, enabled in enumerate(camera_validity)
                if enabled
            ]
            texts.append(self._format_prompt(prompt, len(images), "|".join(visible_names)))
        microbatch = self.vlm_batch_size or batch_size
        if microbatch >= batch_size:
            return self._encode(texts, views)
        chunks = [self._encode(texts[start:start + microbatch], views[start:start + microbatch])
                  for start in range(0, batch_size, microbatch)]
        length = max(hidden.shape[1] for hidden, _ in chunks)
        return (
            torch.cat([F.pad(hidden, (0, 0, 0, length - hidden.shape[1])) for hidden, _ in chunks]),
            torch.cat([F.pad(mask, (0, length - mask.shape[1])) for _, mask in chunks]),
        )
