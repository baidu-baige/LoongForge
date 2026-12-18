# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Batch collator for the native InternW0-Delta sample contract."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, ClassVar

import torch

from loongforge.embodied.input_masks import fold_causal_frame_padding
from loongforge.embodied.data.datasets.transforms.collator import (
    BasePreprocessor,
    PreparedBatch,
    register_preprocessor,
)

from ..precomputed_cache import RAW_VIDEO_KEYS, VAE_LATENT_KEYS
from .data_configuration_internw0_delta import DEFAULT_ACTION_LOSS_POOL

ACTION_POOL_KEYS = ("action_loss_weighted_valid_cells", "action_loss_weighted_valid_cells_pool")
ACTION_WEIGHT_KEYS = ("action_dim_loss_weight", "action_loss_weight")

VLM_MISS_FIELDS = frozenset(
    {
        "vlm_miss_indices",
        "vlm_miss_images",
        "vlm_miss_view_valid_mask",
        "vlm_miss_prompts",
        "vlm_miss_view_names",
    }
)


@dataclass
class InternW0PreparedBatch(PreparedBatch):
    """CPU tensors consumed by ``InternW0DeltaArchModel.encode_batch``."""

    video: torch.Tensor | None = None
    memory_video_anchor: torch.Tensor | None = None
    memory_video_recent: torch.Tensor | None = None
    video_latents: torch.Tensor | None = None
    memory_video_anchor_latents: torch.Tensor | None = None
    memory_video_recent_latents: torch.Tensor | None = None
    action: torch.Tensor | None = None
    proprio: torch.Tensor | None = None
    context: torch.Tensor | None = None
    context_mask: torch.Tensor | None = None
    vlm_context_cache: torch.Tensor | None = None
    vlm_mask_cache: torch.Tensor | None = None
    vlm_cache_hit_mask: torch.Tensor | None = None
    vlm_miss_indices: torch.Tensor | None = None
    vlm_miss_images: list[torch.Tensor] | None = None
    vlm_miss_view_valid_mask: list[torch.Tensor] | None = None
    vlm_miss_prompts: list[str] | None = None
    vlm_miss_view_names: list[str] | None = None
    image_is_pad: torch.Tensor | None = None
    memory_video_anchor_is_pad: torch.Tensor | None = None
    memory_video_recent_is_pad: torch.Tensor | None = None
    video_spatial_valid_mask: torch.Tensor | None = None
    action_mask: torch.Tensor | None = None
    action_is_pad: torch.Tensor | None = None
    action_dim_is_pad: torch.Tensor | None = None
    proprio_dim_is_pad: torch.Tensor | None = None
    action_dim_loss_weight: torch.Tensor | None = None
    action_loss_weight: torch.Tensor | None = None
    action_loss_weighted_valid_cells: torch.Tensor | None = None
    action_loss_weighted_valid_cells_pool: torch.Tensor | None = None
    action_loss_pool_order: tuple[str, ...] | None = None
    action_loss_pool_count: int | None = None
    attention_keys_valid: bool | None = None

    cpu_only_fields: ClassVar[frozenset[str]] = VLM_MISS_FIELDS

    def to_sample(self) -> dict[str, Any]:
        return {
            field.name: getattr(self, field.name) for field in fields(self) if getattr(self, field.name) is not None
        }


def _attention_keys_valid(
    values: dict[str, Any], temporal_stride: int | None, window_frames: int | None,
) -> bool | None:
    """Resolve whether any attention keys are padded before the device transfer."""
    for name in ("memory_video_anchor_is_pad", "memory_video_recent_is_pad", "action_is_pad"):
        padded = values.get(name)
        if padded is not None and padded.any():
            return False
    canvas = values.get("video_spatial_valid_mask")
    if canvas is not None and not canvas.all():
        return False
    cells = values.get("action_mask")
    if cells is not None:
        dim_pad = values.get("action_dim_is_pad")
        if dim_pad is not None:
            cells = cells.bool() & ~dim_pad.bool().unsqueeze(1)
        if not cells.any(dim=-1).all():
            return False
    frames = values.get("image_is_pad")
    if frames is not None and frames.any():
        if temporal_stride is None or window_frames is None:
            return None
        pad = fold_causal_frame_padding(
            frames, frames, key="image_is_pad", stream="video",
            latent_frames=window_frames, temporal_stride=temporal_stride,
        )
        return not bool(pad.any())
    return True


def _stack_optional(examples: list[dict[str, Any]], key: str) -> torch.Tensor | None:
    values = [example.get(key) for example in examples]
    first = next((value for value in values if value is not None), None)
    if first is None:
        return None
    if any(value is None for value in values):
        if key not in ACTION_WEIGHT_KEYS:
            raise ValueError(f"InternW0 batch has a partial {key} field")
        default = torch.ones_like(torch.as_tensor(first))
        values = [default if value is None else value for value in values]
    return torch.stack([torch.as_tensor(value) for value in values])


def _stack_action_loss_pools(
    examples: list[dict[str, Any]],
    columns: dict[str, int],
) -> dict[str, torch.Tensor]:
    """Materialize every row using the same ordered pool columns as other ranks."""
    policy_key, pool_key = ACTION_POOL_KEYS
    default_pool_only = tuple(columns) == (DEFAULT_ACTION_LOSS_POOL,)
    if default_pool_only and not any(example.get(key) is not None for example in examples for key in ACTION_POOL_KEYS):
        return {}
    pools = torch.zeros((len(examples), len(columns)), dtype=torch.bool)
    for index, example in enumerate(examples):
        policy = example.get(policy_key)
        if policy is not None:
            policy = torch.as_tensor(policy, dtype=torch.bool)
            if policy.numel() != 1:
                raise ValueError(f"{policy_key} must be a scalar per sample")
            policy = bool(policy.item())
        membership = example.get(pool_key)
        family = example.get("sampling_family")
        if membership is not None:
            membership = torch.atleast_1d(torch.as_tensor(membership, dtype=torch.bool))
            if membership.shape != (len(columns),):
                raise ValueError(f"{pool_key} must have {len(columns)} columns per sample")
            pools[index] = membership
        elif policy:
            column = columns.get(family or DEFAULT_ACTION_LOSS_POOL)
            if default_pool_only or (column is None and not family and len(columns) == 1):
                column = 0
            if column is None:
                raise ValueError(f"InternW0 weighted sample has no configured action-loss pool for family {family!r}")
            pools[index, column] = True

        active = int(pools[index].sum())
        if active > 1:
            raise ValueError("Each InternW0 action sample may belong to at most one family pool")
        if policy is not None and policy != bool(active):
            raise ValueError("InternW0 action-loss policy disagrees with its pool membership")
        if active and family and not default_pool_only and (family not in columns or not pools[index, columns[family]]):
            raise ValueError(f"InternW0 action-loss pool membership disagrees with family {family!r}")
    return {policy_key: pools.any(dim=1), pool_key: pools}


def _stack_video_inputs(examples: list[dict[str, Any]], *, require_vae_cache: bool) -> dict[str, torch.Tensor]:
    """Select the full latent triple or the full RGB triple for the whole batch."""
    has_raw = all(example.get(key) is not None for example in examples for key in RAW_VIDEO_KEYS)
    has_latents = all(example.get(key) is not None for example in examples for key in VAE_LATENT_KEYS)
    if has_latents:
        keys = VAE_LATENT_KEYS + (RAW_VIDEO_KEYS if has_raw else ())
    elif require_vae_cache:
        raise ValueError("InternW0 requires complete VAE cache inputs for every sample in the batch")
    elif has_raw:
        keys = RAW_VIDEO_KEYS
    elif any(example.get(key) is not None for example in examples for key in RAW_VIDEO_KEYS + VAE_LATENT_KEYS):
        raise ValueError("InternW0 VAE cache fallback requires complete RGB inputs for every sample in the batch")
    else:
        return {}
    return {key: torch.stack([torch.as_tensor(example[key]) for example in examples]) for key in keys}


def _stack_vlm_cache(
    examples: list[dict[str, Any]],
    width: int | None = None,
) -> dict[str, Any]:
    """Pad materialized rows and collect deferred misses in original order."""
    rows = []
    indices, images, views, prompts, hits, names = [], [], [], [], [], []
    for index, example in enumerate(examples):
        context = example.get("vlm_context_cache")
        mask = example.get("vlm_mask_cache")
        if (context is None) != (mask is None):
            raise ValueError("InternW0 VLM rows must provide both context and mask")
        if context is not None:
            context, mask = torch.as_tensor(context), torch.as_tensor(mask, dtype=torch.bool)
            if context.ndim != 2 or mask.ndim != 1 or context.shape[0] != mask.shape[0]:
                raise ValueError("InternW0 VLM rows require context [L,D] and matching mask [L]")
            if width is None:
                width = context.shape[-1]
            if context.shape[-1] != width:
                raise ValueError("InternW0 VLM cache context widths must match")
            rows.append((index, context, mask))
            # A false hit flag may mean an already materialized online row.
            hits.append(bool(example.get("vlm_cache_hit_mask", True)))
            continue
        raw = example.get("vlm_current_images")
        if raw is None:
            if example.get("vlm_current_view_valid_mask") is not None or example.get("vlm_prompt") is not None:
                raise ValueError("InternW0 deferred VLM row is missing current images")
            hits.append(False)
            continue
        valid, prompt = example.get("vlm_current_view_valid_mask"), example.get("vlm_prompt")
        if valid is None or not isinstance(prompt, str):
            raise ValueError("InternW0 deferred VLM rows require a view mask and prompt")
        raw, valid = torch.as_tensor(raw), torch.as_tensor(valid, dtype=torch.bool)
        if raw.ndim != 4 or raw.shape[0] < 1 or raw.shape[1] != 3:
            raise ValueError("InternW0 deferred VLM images must have shape [V,3,H,W]")
        if valid.shape != (raw.shape[0],):
            raise ValueError("InternW0 deferred VLM view mask must have shape [V]")
        if bool(example.get("vlm_cache_hit_mask", False)):
            raise ValueError("InternW0 VLM cache hit is missing its context/mask")
        indices.append(index)
        images.append(raw.detach().cpu())
        views.append(valid.cpu())
        prompts.append(prompt)
        view_names = example.get("vlm_current_view_names", "")
        if not isinstance(view_names, str):
            raise ValueError("InternW0 deferred VLM view names must be a string")
        names.append(view_names)
        hits.append(False)

    if not rows and not indices:
        if any(example.get("vlm_cache_hit_mask") is not None for example in examples):
            raise ValueError("InternW0 VLM hit flags require materialized or deferred inputs")
        return {}
    if len(rows) + len(indices) != len(examples):
        raise ValueError("InternW0 VLM batch has a row without cache or deferred inputs")
    if width is None:
        raise ValueError("InternW0 all-miss VLM batches require action_vlm_context_width")
    length = max((value.shape[0] for _, value, _ in rows), default=0)
    context = (
        rows[0][1].new_zeros((len(examples), length, width)) if rows else torch.zeros(len(examples), length, width)
    )
    mask = torch.zeros(len(examples), length, dtype=torch.bool)
    for index, value, valid in rows:
        context[index, : value.shape[0]] = value
        mask[index, : value.shape[0]] = valid
    context.masked_fill_(~mask.unsqueeze(-1), 0.0)
    result = dict(
        vlm_context_cache=context, vlm_mask_cache=mask, vlm_cache_hit_mask=torch.tensor(hits, dtype=torch.bool)
    )
    if indices:
        result.update(
            vlm_miss_indices=torch.tensor(indices, dtype=torch.long),
            vlm_miss_images=images,
            vlm_miss_view_valid_mask=views,
            vlm_miss_prompts=prompts,
            vlm_miss_view_names=names,
        )
    return result


@register_preprocessor("internw0_delta")
class InternW0DeltaPreprocessor(BasePreprocessor):
    """Stack transformed InternW0 samples while preserving cache optionality."""

    @classmethod
    def from_config(
        cls,
        model_cfg,
        data_cfg,
        training_args=None,
        dataset_stats=None,
        dataset=None,
    ) -> "InternW0DeltaPreprocessor":
        del training_args, dataset_stats, dataset
        if model_cfg is None:
            return cls(model_cfg, data_cfg)
        geometry = model_cfg.input_geometry
        return cls(model_cfg, data_cfg, temporal_stride=geometry.vae_temporal_stride,
                   window_frames=geometry.window_latent_frames)

    def __init__(self, model_cfg: Any, data_cfg: Any, *, temporal_stride: int | None = None,
                 window_frames: int | None = None) -> None:
        self.model_cfg = model_cfg
        self.data_cfg = data_cfg
        self.temporal_stride = temporal_stride
        self.window_frames = window_frames
        self.vlm_width = model_cfg.action_vlm_context_width if model_cfg is not None else None
        self._action_pool_columns = (
            {family: column for column, family in enumerate(data_cfg.action_loss_pool_order)}
            if data_cfg is not None
            else None
        )

    def __call__(self, examples: list[dict[str, Any]]) -> InternW0PreparedBatch:
        if not examples:
            raise ValueError("InternW0 collator received an empty batch")
        handled_keys = (*RAW_VIDEO_KEYS, *VAE_LATENT_KEYS, "action_loss_pool_order", "action_loss_pool_count",
                        "attention_keys_valid")
        if self._action_pool_columns is not None:
            handled_keys += ACTION_POOL_KEYS
        values: dict[str, Any] = {
            field.name: _stack_optional(examples, field.name)
            for field in fields(InternW0PreparedBatch)
            if not field.name.startswith("vlm_") and field.name not in handled_keys
        }
        if self._action_pool_columns is not None:
            values.update(_stack_action_loss_pools(examples, self._action_pool_columns))
            values["action_loss_pool_order"] = tuple(self._action_pool_columns)
            # Every rank reports the configured width, including ranks without pooled rows.
            values["action_loss_pool_count"] = len(self._action_pool_columns)
        weights = values.get("action_loss_weight")
        if weights is not None and not (torch.isfinite(weights) & (weights > 0)).all():
            raise ValueError("action_loss_weight must be finite and positive")
        values["attention_keys_valid"] = _attention_keys_valid(values, self.temporal_stride, self.window_frames)
        require_vae_cache = self.data_cfg is not None and self.data_cfg.require_vae_cache
        values.update(_stack_video_inputs(examples, require_vae_cache=require_vae_cache))
        values.update(_stack_vlm_cache(examples, self.vlm_width))
        return InternW0PreparedBatch(**values)
