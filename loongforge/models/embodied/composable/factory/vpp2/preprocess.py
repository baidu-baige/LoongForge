# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VPP2's batch sources and invariant checks.

The sources are referenced from ``spec.py`` and the checks from a
``Vpp2ArchModel`` class attribute, so the model class stays a declaration.

VPP2 differs from the ``video_stream`` family defaults on three points:

========================  ==============================  =============================
point                     family default                  VPP2
========================  ==============================  =============================
target ``video_latents``  VAE-encode the whole video      all-zero under the fast path
i2v condition frames      first pixel frame               ``condition_video`` (+ obs.)
CLIP input                first pixel frame               the same condition pixels
========================  ==============================  =============================

The target is zeroed because Stage 3 freezes the video stream at
``sigma = 1.0``: the frames are overwritten by noise, so their VAE encoding is
discarded.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ...diffusion.timesteps import UniformShift
from ...spec.batch_inputs import BatchInputs, DeclaresBatchInputs
from ...spec.pairs import value_of
from ...streams.sources import BatchSource, SourceContext, VideoLatents

__all__ = ["ACTION_LOSS_IS_PAD", "BATCH_CHECK_MASK_KEYS", "REQUIRE_CONTEXT_MASK", "Vpp2ConditionFrames",
           "Vpp2VideoLatents", "validate_vpp2_action_spec"]

_ACTION_LOSS_PAD_KEY = "action_loss_is_pad"
BATCH_CHECK_MASK_KEYS = ("action_is_pad", _ACTION_LOSS_PAD_KEY, "action_terminal_mask", "context_mask")


def _logical_frames(ctx: SourceContext) -> None:
    """``video_num_frames`` must be batch-uniform and equal the geometry."""
    geo = ctx.geometry
    logical = ctx.sample.get("video_num_frames", geo.num_frames)
    if isinstance(logical, torch.Tensor):
        values = logical.detach().reshape(-1).tolist()
        if not values or any(v != values[0] for v in values):
            raise ValueError("video_num_frames must be identical across batch")
        logical = values[0]
    if logical != geo.num_frames:
        raise ValueError("video_num_frames must match geometry pixel frames")


@dataclass(frozen=True)
class Vpp2VideoLatents(BatchSource):
    """The video stream's latents: zeros under the fast path, else the full VAE encoding.

    Attributes:
        fast_path: Train the action stream from the first frame only; the
            target video may then be shortened.
    """

    fast_path: bool = True

    @property
    def requires_tower(self) -> bool:
        return not self.fast_path

    def __call__(self, ctx: SourceContext) -> Tensor:
        geo = ctx.geometry
        video = ctx.pixels()
        _logical_frames(ctx)
        if not self.fast_path:
            if video.shape[2] != geo.num_frames:
                raise ValueError("shortened video requires action-only first-frame fast path")
            return VideoLatents()(ctx)
        return video.new_zeros((video.shape[0], geo.latent_channels, *geo.latent_grid))


@dataclass(frozen=True)
class Vpp2ConditionFrames:
    """Pixels for VPP2's two tower-encoded conditions.

    ``condition_pixels`` is the target's first frame unless the dataset
    carries an independent history clip (``condition_video``); a single-frame
    ``condition_observation_video`` extends the i2v condition by one latent
    frame. Both conditions validate the whole selection, so either one rejects
    an inconsistent sample.

    Attributes:
        observation: Return ``(history, observation)`` clips for the i2v
            latents; ``False`` returns the history clip alone, for CLIP.
    """

    observation: bool = True

    def __call__(self, ctx: SourceContext) -> Tensor | tuple[Tensor, ...]:
        video = ctx.pixels()
        history = ctx.sample.get("condition_video")
        observation = ctx.sample.get("condition_observation_video")
        if history is None and observation is not None:
            raise ValueError("condition_observation_video requires condition_video")
        condition_pixels = video[:, :, :1] if history is None else history
        if (condition_pixels.ndim != 5
                or condition_pixels.shape[:2] != video.shape[:2]
                or condition_pixels.shape[-2:] != video.shape[-2:]):
            raise ValueError("condition and target video batch/spatial dimensions must match")
        if not self.observation:
            return condition_pixels
        if observation is None:
            return (condition_pixels,)
        if (observation.ndim != 5 or observation.shape[:2] != video.shape[:2]
                or observation.shape[2] != 1
                or observation.shape[-2:] != video.shape[-2:]):
            raise ValueError("condition observation must be [B,3,1,H,W]")
        return (condition_pixels, observation)


def validate_vpp2_action_spec(spec):
    """Check VPP2's action-stage invariants before training starts."""
    for key in BATCH_CHECK_MASK_KEYS:
        if value_of(spec.batch_inputs, key, torch.bool) != torch.bool:
            raise ValueError(f"VPP2 batch input {key!r} requires torch.bool on the latent device")
    sampler = spec.diffusion.sampler_for("action")
    if not isinstance(sampler.distribution, UniformShift):
        raise ValueError("VPP2 action requires shifted-uniform sampling")
    if not sampler.broadcast.is_per_sample:
        raise ValueError("VPP2 action requires per-sample timesteps")
    action_heads = tuple(h for h in spec.heads if h.source_stream == "action")
    if len(action_heads) != 1:
        raise ValueError("VPP2 action requires exactly one action head")
    if action_heads[0].weight != 1.0:
        raise ValueError("VPP2 weights belong to LossSpec, not HeadSpec")
    losses = tuple(t for t in spec.losses if t.head == action_heads[0].name)
    if len(losses) != 1:
        raise ValueError("VPP2 action requires exactly one action loss")


@dataclass(frozen=True)
class _RequireContextMask(DeclaresBatchInputs):
    """VPP2's text slot is always key-padded.

    Declares every mask key the checks read, so the shell forwards them even
    when the spec drops its default masks.
    """

    @property
    def batch_inputs(self) -> BatchInputs:
        return tuple((key, torch.bool) for key in BATCH_CHECK_MASK_KEYS)

    def __call__(self, batch):
        if batch.get("context_mask") is None:
            raise ValueError("VPP2 action requires context_mask")


REQUIRE_CONTEXT_MASK = _RequireContextMask()


@dataclass(frozen=True)
class _ActionLossIsPad(DeclaresBatchInputs):
    """Restore supervision only on explicit terminal padding, as in master.

    Declares ``action_loss_is_pad`` so the shell forwards it for this check.
    """

    @property
    def batch_inputs(self) -> BatchInputs:
        return ((_ACTION_LOSS_PAD_KEY, torch.bool),)

    def __call__(self, batch):
        action_is_pad = batch.get("action_is_pad")
        loss_is_pad = action_is_pad
        terminal = batch.get("action_terminal_mask")
        if terminal is not None:
            if action_is_pad is None or terminal.shape != action_is_pad.shape:
                raise ValueError("action_terminal_mask must match action_is_pad [B,T]")
            terminal = terminal.to(device=action_is_pad.device, dtype=torch.bool)
            if bool((terminal & ~action_is_pad.bool()).any()):
                raise ValueError("action_terminal_mask must be a subset of action_is_pad")
            loss_is_pad = action_is_pad.bool() & ~terminal
        explicit = batch.get(_ACTION_LOSS_PAD_KEY)
        if explicit is not None:
            if (loss_is_pad is None or explicit.shape != loss_is_pad.shape
                    or not torch.equal(explicit.bool(), loss_is_pad.bool())):
                raise ValueError("action_loss_is_pad conflicts with terminal derivation")
        return loss_is_pad


ACTION_LOSS_IS_PAD = _ActionLossIsPad()
