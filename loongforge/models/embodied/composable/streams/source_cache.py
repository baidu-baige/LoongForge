# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Cached condition sources whose cache misses a frozen shell tower encodes.

The collator gives every row a cache entry, zeros on a miss, and packs the
raw inputs of the missed rows into compact CPU lists. Before encoding the
batch, the shell validates the cache, encodes the misses with the condition's
rank-local ``source_encoder`` and scatters the results into the full rows.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from .conditions import ConditionSpec

__all__ = ["CachedSourceRows", "SourceCache"]


def _require(sample: Mapping[str, Any], key: str) -> Any:
    value = sample.get(key)
    if value is None:
        raise KeyError(
            f"composable batch needs {key!r}, but the sample only has "
            f"{sorted(k for k, v in sample.items() if v is not None)}")
    return value


class SourceCache:
    """Resolve a condition and its validity mask together before the source reads them."""

    def bind(self, config: Any) -> SourceCache:
        """Bind optional local resources once per shell. Stateless caches reuse the declaration."""
        return self

    def fill(self, sample: Mapping[str, Any], *, condition: ConditionSpec, encoder: nn.Module | None,
             batch_size: int, device: torch.device, dtype: torch.dtype) -> Mapping[str, Any]:
        raise NotImplementedError(type(self).__name__)


@dataclass(frozen=True)
class CachedSourceRows(SourceCache):
    """Row cache of one condition's ``[B, L, width]`` source with encoded misses.

    The cache itself lives at the condition's ``source_key`` and ``mask_key``.
    The fields below name the compact miss inputs: int64 row indices
    ``[N]``, ``N`` RGB tensors ``[V, 3, H, W]`` with ``[V]`` view masks,
    ``N`` prompts and optional ``N`` camera-name strings. ``hit_key`` holds an
    optional ``[B]`` cache-hit flag that is only validated.

    The encoder is called once per RGB shape as ``encoder(frames=[n, 1, V, 3,
    H, W], prompts, view_valid_mask=[n, 1, V], view_names)``, with the view
    mask kept on the host, and returns ``(context [n, L', width], mask [n, L'])``.

    Attributes:
        indices_key: Batch key of the missed row indices.
        images_key: Batch key of the missed rows' images.
        view_mask_key: Batch key of the missed rows' view validity masks.
        prompts_key: Batch key of the missed rows' prompts.
        view_names_key: Batch key of the missed rows' camera names.
        hit_key: Batch key of the full-batch cache-hit flag.
        encoder_hint: Appended to the error raised when misses arrive but no
            encoder was built, naming the config field that enables it.
    """

    indices_key: str
    images_key: str
    view_mask_key: str
    prompts_key: str
    view_names_key: str
    hit_key: str
    encoder_hint: str = ""

    @property
    def miss_keys(self) -> tuple[str, ...]:
        """Compact miss inputs, dropped from the sample once encoded."""
        return (self.indices_key, self.images_key, self.view_mask_key, self.prompts_key, self.view_names_key)

    def fill(
        self,
        sample: Mapping[str, Any],
        *,
        condition: ConditionSpec,
        encoder: nn.Module | None,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Mapping[str, Any]:
        """Validate the cache and return the sample with every miss encoded.

        A sample with misses is copied before it is changed. One without
        misses is returned unchanged.
        """
        misses = sample.get(self.indices_key) is not None
        if misses:
            sample = dict(sample)
        self.validate(sample, condition, batch_size)
        if misses:
            with torch.autocast(device_type=device.type, enabled=False):
                self.materialize(sample, encoder=encoder, condition=condition, device=device, dtype=dtype)
        return sample

    def validate(self, sample: Mapping[str, Any], condition: ConditionSpec, batch_size: int) -> None:
        """Check cached rows and miss placeholders before either is encoded."""
        context = _require(sample, condition.source_key)
        mask = _require(sample, condition.mask_key)
        if (not isinstance(context, Tensor) or context.ndim != 3
                or context.shape[0] != batch_size or context.shape[2] != condition.width):
            raise ValueError(
                f"{condition.source_key} must have shape [B,L,D] with B={batch_size} and D={condition.width}"
            )
        if not isinstance(mask, Tensor) or mask.shape != context.shape[:2]:
            raise ValueError(f"{condition.mask_key} must have shape [B,L] matching {condition.source_key}")
        hits = sample.get(self.hit_key)
        if hits is not None and (not isinstance(hits, Tensor) or hits.shape != (batch_size,)):
            raise ValueError(f"{self.hit_key} must have shape [B] for the full batch")

    @torch.no_grad()
    def materialize(
        self,
        batch: dict[str, Any],
        *,
        encoder: nn.Module | None,
        condition: ConditionSpec,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """Encode compact CPU misses by RGB shape, then scatter them into full rows.

        Already encoded rows are complete, regardless of their cache-hit flag.
        The batch is changed only after every group has encoded successfully.
        """
        indices = batch.get(self.indices_key)
        if indices is None:
            return
        width = condition.width
        if encoder is None:
            raise RuntimeError(f"Condition {condition.name!r} cache misses require a source encoder{self.encoder_hint}")
        if not isinstance(indices, Tensor) or indices.ndim != 1 or indices.dtype != torch.long:
            raise ValueError(f"{self.indices_key} must be a 1D int64 tensor")
        images, views, prompts = (batch.get(key) for key in (self.images_key, self.view_mask_key, self.prompts_key))
        count = indices.numel()
        names = batch.get(self.view_names_key)
        if names is None:
            names = [""] * count
        if len(names) != count or any(not isinstance(name, str) for name in names):
            raise ValueError(f"{self.view_names_key} must match the compact miss row count")
        if count == 0 or any(value is None or len(value) != count for value in (images, views, prompts)):
            raise ValueError(f"{condition.name!r} miss indices/images/masks/prompts must have matching nonzero lengths")
        context, mask = batch[condition.source_key], batch[condition.mask_key]
        original_indices = indices.tolist()
        if len(set(original_indices)) != count or any(i < 0 or i >= context.shape[0] for i in original_indices):
            raise ValueError(f"{condition.name!r} miss indices must be unique and inside the batch")

        groups = defaultdict(list)
        for compact_index, (image, valid, prompt) in enumerate(zip(images, views, prompts, strict=True)):
            if not isinstance(image, Tensor) or image.ndim != 4 or image.shape[0] < 1 or image.shape[1] != 3:
                raise ValueError(f"{self.images_key} entries must have shape [V,3,H,W]")
            if not isinstance(valid, Tensor) or valid.shape != image.shape[:1] or not isinstance(prompt, str):
                raise ValueError(f"{self.view_mask_key} and {self.prompts_key} entries must match their images")
            groups[tuple(image.shape[1:])].append(compact_index)

        encoded_rows = []
        max_length = context.shape[1]
        for shape, members in groups.items():
            max_views = max(images[i].shape[0] for i in members)
            frames = torch.zeros((len(members), 1, max_views, *shape), dtype=torch.float32)
            view_mask = torch.zeros((len(members), 1, max_views), dtype=torch.bool)
            for row, i in enumerate(members):
                nviews = images[i].shape[0]
                frames[row, 0, :nviews] = images[i].detach().cpu()
                view_mask[row, 0, :nviews] = views[i].detach().cpu()
            value, valid = encoder(
                frames=frames.to(device=device, non_blocking=True),
                prompts=[prompts[i] for i in members],
                # Camera selection and prompt formatting read these flags on the host.
                view_valid_mask=view_mask,
                view_names=[names[i] for i in members],
            )
            value, valid = value.detach().to(device=device, dtype=dtype), valid.to(device=device)
            max_length = max(max_length, value.shape[1])
            encoded_rows.append((members, value, valid))

        combined = torch.zeros((context.shape[0], max_length, width), device=device, dtype=dtype)
        combined_mask = torch.zeros(context.shape[0], max_length, device=device, dtype=torch.bool)
        combined[:, : context.shape[1]] = context.detach().to(device=device, dtype=dtype)
        combined_mask[:, : mask.shape[1]] = mask.to(device=device, dtype=torch.bool)
        for members, value, valid in encoded_rows:
            for row, i in enumerate(members):
                original = original_indices[i]
                combined[original].zero_()
                combined_mask[original].zero_()
                combined[original, : value.shape[1]] = value[row]
                combined_mask[original, : valid.shape[1]] = valid[row]
        combined.masked_fill_(~combined_mask.unsqueeze(-1), 0.0)
        batch[condition.source_key] = combined
        batch[condition.mask_key] = combined_mask
        for key in self.miss_keys:
            batch.pop(key, None)
