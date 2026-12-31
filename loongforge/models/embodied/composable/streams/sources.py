# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Batch sources: how the shell reads each stream and condition from a sample.

A provider puts one ``BatchSource`` on ``StreamSpec.source`` or
``ConditionSpec.source``; the family shell calls it once per batch with a
``SourceContext`` and stores the result under the entry's batch key. Sources
are frozen dataclasses rather than modules: they own no parameters, and the
frozen tower they may run belongs to the shell, which hands it over as
``SourceContext.encode``.

``None`` on either field selects the plain readers below
(``SampleTensor`` for a stream, ``SampleCondition`` for a condition), so an
entry whose batch already holds its input declares nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import torch
from torch import Tensor

from ..geometry.spec import GeometrySpec
from ..spec.batch_inputs import BatchInputs, DeclaresBatchInputs

if TYPE_CHECKING:
    from .conditions import ConditionSpec

__all__ = [
    "ActionChunk", "BatchSource", "ConditionedChunk", "FirstFrame", "FrameSelector", "ImageFeatures", "LatentClips",
    "SampleCondition", "SampleTensor", "SourceContext", "VideoLatents", "encode_latents",
]


@dataclass(frozen=True)
class SourceContext:
    """What a source may read for one spec entry of one batch.

    Attributes:
        sample: The collated batch, after any source cache was filled.
        geometry: The spec's geometry.
        dtype: The model's compute dtype.
        key: The entry's batch key (``StreamSpec.batch_key`` or
            ``ConditionSpec.source_key``).
        label: ``"stream 'video'"`` style name for error messages.
        resolve_device: Returns the model device; called only when no stream
            tensor exists yet, so a pixel-only shell never needs core
            parameters.
        condition: The condition being read, ``None`` for a stream.
        anchor: The first stream's tensor once it exists. It fixes the batch
            device and batch size for every later entry.
        encode: The entry's frozen tower, or ``None`` when no tower is bound.
            It runs without autograd, casts its input to the model dtype (and
            on to a pinned tower dtype) and returns the model dtype.
        declares_tower: The spec declares a frozen encoder for this entry,
            whether or not one was built.
        pixel_cache: Shared by every context of one batch, so each pixel
            tensor is cast and checked once.
    """

    sample: Mapping[str, Any]
    geometry: GeometrySpec
    dtype: torch.dtype
    key: str
    label: str
    resolve_device: Callable[[], torch.device]
    condition: ConditionSpec | None = None
    anchor: Tensor | None = None
    encode: Callable[..., Tensor] | None = None
    declares_tower: bool = False
    pixel_cache: dict[str, Tensor] = field(default_factory=dict)

    @property
    def device(self) -> torch.device:
        """The batch device: the first stream's, else the model's."""
        return self.resolve_device() if self.anchor is None else self.anchor.device

    @property
    def batch_size(self) -> int | None:
        """The first stream's batch size, or ``None`` before it exists."""
        return None if self.anchor is None else self.anchor.shape[0]

    def require(self, key: str | None = None) -> Tensor:
        """Fetch ``key`` (default: the entry's key), naming the available keys when it is absent."""
        key = self.key if key is None else key
        value = self.sample.get(key)
        if value is None:
            raise KeyError(
                f"composable batch needs {key!r}, but the sample only has "
                f"{sorted(k for k, v in self.sample.items() if v is not None)}")
        return value

    def pixels(self, key: str = "video") -> Tensor:
        """``[B, 3, T, H, W]`` pixels at ``key`` in the model dtype, left on their device."""
        if key not in self.pixel_cache:
            video = self.require(key).to(dtype=self.dtype)
            if video.ndim != 5 or video.shape[1] != 3 or video.shape[2] <= 0:
                raise ValueError(f"{key} must be [B,3,T,H,W] with at least one frame")
            self.pixel_cache[key] = video
        return self.pixel_cache[key]

    def run_tower(self, pixels: Tensor, **kwargs: Any) -> Tensor:
        """Run the entry's frozen tower on ``pixels``."""
        if self.encode is None:
            raise RuntimeError(f"{self.label} binds no frozen tower to run")
        return self.encode(pixels, **kwargs)


class BatchSource:
    """Produces one entry's batch tensor from a ``SourceContext``."""

    __slots__ = ()

    @property
    def requires_tower(self) -> bool:
        """The source cannot run without its entry's frozen tower.

        ``build_towers`` then requires the entry to declare a source encoder
        instead of building nothing and failing at the first batch.
        """
        return False

    def __call__(self, ctx: SourceContext) -> Tensor:
        raise NotImplementedError(type(self).__name__)


class FrameSelector(Protocol):
    """Picks the pixel clips a tower-encoded condition reads."""

    def __call__(self, ctx: SourceContext) -> Tensor | tuple[Tensor, ...]: ...


def encode_latents(ctx: SourceContext, pixels: Tensor, *, tiled: bool = False) -> Tensor:
    """VAE-encode ``pixels`` with the entry's tower and check the latent block against the geometry."""
    geometry = ctx.geometry
    latents = ctx.run_tower(pixels, tiled=tiled)
    expected = (geometry.latent_channels, geometry.latent_frames_for(pixels.shape[2]), *geometry.latent_grid[1:])
    if tuple(latents.shape[1:]) != expected:
        raise ValueError(
            f"VAE produced a {tuple(latents.shape[1:])} latent block while the geometry says {expected}. "
            "Check num_frames / frame_height / frame_width / num_views against the dataset, not the VAE")
    return latents


@dataclass(frozen=True)
class SampleTensor(BatchSource):
    """Read a tensor from the sample and move it to the batch device.

    Attributes:
        key: Sample key; ``None`` reads the entry's own batch key.
        cast: Cast to the model dtype. ``False`` keeps the dataset dtype, for
            a stream that is noised in the precision the data arrives in.
    """

    key: str | None = None
    cast: bool = True

    def __call__(self, ctx: SourceContext) -> Tensor:
        return ctx.require(self.key).to(device=ctx.device, dtype=ctx.dtype if self.cast else None)


@dataclass(frozen=True)
class ActionChunk(SampleTensor):
    """An action chunk ``[B, action_horizon, action_dim]`` checked against the geometry."""

    def __call__(self, ctx: SourceContext) -> Tensor:
        action = super().__call__(ctx)
        geometry = ctx.geometry
        if action.shape != (ctx.batch_size or action.shape[0], geometry.action_horizon, geometry.action_dim):
            raise ValueError("action must match geometry [B,action_horizon,action_dim]")
        return action


@dataclass(frozen=True)
class ConditionedChunk(ActionChunk, DeclaresBatchInputs):
    """Action source with state and category inputs for the stream and its decoder."""

    state_key: str = "state"
    category_key: str = "embodiment_id"
    image_key: str = "image_mask"

    @property
    def batch_inputs(self) -> BatchInputs:
        return ((self.state_key, None), (self.category_key, torch.long))


@dataclass(frozen=True)
class VideoLatents(BatchSource):
    """VAE-encode the full pixel video into the stream's latent grid.

    Attributes:
        key: Sample key of the ``[B, 3, T, H, W]`` video in ``[-1, 1]``.
        tiled: Forwarded to the VAE.
    """

    key: str = "video"
    tiled: bool = False

    @property
    def requires_tower(self) -> bool:
        return True

    def __call__(self, ctx: SourceContext) -> Tensor:
        if ctx.geometry.prefix_latent_frames:
            raise ValueError(
                f"{ctx.label}: VideoLatents cannot supply a latent prefix; declare a source that joins the segments")
        latents = encode_latents(ctx, ctx.pixels(self.key), tiled=self.tiled)
        if tuple(latents.shape[2:]) != ctx.geometry.latent_grid:
            raise ValueError(
                f"VAE produced a {tuple(latents.shape[2:])} latent grid while geometry says "
                f"{ctx.geometry.latent_grid}. Check num_frames / frame_height / frame_width / num_views "
                "against the dataset, not the VAE")
        return latents


@dataclass(frozen=True)
class SampleCondition(BatchSource):
    """A batch-supplied condition input, cast to the model dtype on the batch device.

    The condition's ``value_mask`` zeroes invalid elements first. A condition
    with a trainable ``encoder`` takes ``[B, source_width]``; the collator
    repeats proprioception over the action horizon, so a 3-D input keeps its
    first step, as the community implementations do.
    """

    def __call__(self, ctx: SourceContext) -> Tensor:
        cond = ctx.condition
        if cond is None:
            raise TypeError(f"{ctx.label}: SampleCondition reads a condition, not a stream")
        raw = ctx.require().to(device=ctx.device, dtype=ctx.dtype)
        if cond.value_mask is not None:
            valid = cond.value_mask(ctx.sample, raw)
            if valid is not None:
                # Mask the full sequence before selecting a step: the encoder
                # then reads a strided view, as the community implementations do.
                raw = raw.masked_fill(~valid, 0.0)
        if cond.encoder is not None and raw.ndim == 3:
            raw = raw[:, 0, :]
        return raw


@dataclass(frozen=True)
class FirstFrame:
    """The first pixel frame ``[B, 3, 1, H, W]`` of ``key``."""

    key: str = "video"

    def __call__(self, ctx: SourceContext) -> Tensor:
        return ctx.pixels(self.key)[:, :, :1]


@dataclass(frozen=True)
class LatentClips(BatchSource):
    """VAE latents of the selected clips, joined along the frame axis.

    Attributes:
        frames: Picks one clip or a tuple of clips; each is encoded alone.
        tiled: Forwarded to the VAE.
    """

    frames: FrameSelector = FirstFrame()
    tiled: bool = False

    @property
    def requires_tower(self) -> bool:
        return True

    def __call__(self, ctx: SourceContext) -> Tensor:
        selected = self.frames(ctx)
        clips = (selected,) if isinstance(selected, Tensor) else tuple(selected)
        parts = [encode_latents(ctx, clip, tiled=self.tiled) for clip in clips]
        value = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)
        return value.to(device=ctx.device)


@dataclass(frozen=True)
class ImageFeatures(BatchSource):
    """Image-encoder features of the first selected frame.

    The encoder iterates its argument and interpolates each element, so it is
    handed ``[B, 1, 3, H, W]``, one image per sample. Precomputed features
    already in the sample are read as a ``SampleCondition`` instead.

    Attributes:
        frames: Picks the clip whose first frame is encoded.
    """

    frames: FrameSelector = FirstFrame()

    @property
    def requires_tower(self) -> bool:
        return True

    def __call__(self, ctx: SourceContext) -> Tensor:
        if ctx.sample.get(ctx.key) is not None:
            return SampleCondition()(ctx)
        clip = self.frames(ctx)
        return ctx.run_tower(clip[:, :, :1].transpose(1, 2)).to(device=ctx.device)
