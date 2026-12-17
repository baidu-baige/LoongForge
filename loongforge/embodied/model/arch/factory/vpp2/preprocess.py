# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VPP2's declarative preprocessing: pixel selection and invariant checks.

Every function here is referenced by a ``Vpp2ArchModel`` class attribute
rather than called from a method, so the model class stays a declaration.

VPP2 differs from the ``dual_stream_wan`` family defaults on three points:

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

import torch

from ...pairs import value_of
from ...diffusion.timesteps import UniformShift

__all__ = ["BATCH_CHECK_MASK_KEYS", "action_loss_is_pad", "require_context_mask",
           "validate_vpp2_action_spec", "vpp2_condition_clips",
           "vpp2_target_latents"]

_ACTION_LOSS_PAD_KEY = "action_loss_is_pad"
BATCH_CHECK_MASK_KEYS = ("action_is_pad", _ACTION_LOSS_PAD_KEY, "action_terminal_mask", "context_mask")


def _logical_frames(model, sample) -> None:
    """``video_num_frames`` must be batch-uniform and equal the geometry."""
    geo = model.spec.geometry
    logical = sample.get("video_num_frames", geo.num_frames)
    if isinstance(logical, torch.Tensor):
        values = logical.detach().reshape(-1).tolist()
        if not values or any(v != values[0] for v in values):
            raise ValueError("video_num_frames must be identical across batch")
        logical = values[0]
    if logical != geo.num_frames:
        raise ValueError("video_num_frames must match geometry pixel frames")


def vpp2_target_latents(model, sample, video):
    """The video stream's latents: zeros under the fast path, else full VAE.

    Args:
        model: The ``Vpp2ArchModel`` instance.
        sample: Collated pixel batch.
        video: ``[B, 3, T, H, W]`` pixel video in the model dtype.

    Returns:
        ``[B, latent_channels, *latent_grid]``.

    Raises:
        ValueError: ``video_num_frames`` disagrees with the geometry, or a
            shortened video arrives without the fast path.
    """
    geo = model.spec.geometry
    _logical_frames(model, sample)
    if not model.config.action_only_first_frame_fast_path:
        if video.shape[2] != geo.num_frames:
            raise ValueError(
                "shortened video requires action-only first-frame fast path")
        return model.encode_video(video)
    return video.new_zeros(
        (video.shape[0], geo.latent_channels, *geo.latent_grid))


def vpp2_condition_clips(model, sample, video):
    """Pixels for the two tower-encoded conditions.

    ``condition_pixels`` is the target's first frame unless the dataset
    carries an independent history clip (``condition_video``); a single-frame
    ``condition_observation_video`` extends the i2v condition by one latent
    frame. CLIP reads the first frame of ``condition_pixels``.

    Args:
        model: The ``Vpp2ArchModel`` instance.
        sample: Collated pixel batch.
        video: ``[B, 3, T, H, W]`` pixel video in the model dtype.

    Returns:
        ``{source_key: pixels}``; the i2v value is a tuple of clips encoded
        separately and joined along the frame axis.

    Raises:
        ValueError: A history or observation clip has the wrong shape, or an
            observation arrives without history.
    """
    history = sample.get("condition_video")
    observation = sample.get("condition_observation_video")
    if history is None and observation is not None:
        raise ValueError("condition_observation_video requires condition_video")
    condition_pixels = video[:, :, :1] if history is None else history
    if (condition_pixels.ndim != 5
            or condition_pixels.shape[:2] != video.shape[:2]
            or condition_pixels.shape[-2:] != video.shape[-2:]):
        raise ValueError(
            "condition and target video batch/spatial dimensions must match")
    clips = [condition_pixels]
    if observation is not None:
        if (observation.ndim != 5 or observation.shape[:2] != video.shape[:2]
                or observation.shape[2] != 1
                or observation.shape[-2:] != video.shape[-2:]):
            raise ValueError("condition observation must be [B,3,1,H,W]")
        clips.append(observation)
    spec = model.spec
    return {spec.condition("cond_latent").source_key: tuple(clips),
            spec.condition("clip_image").source_key: condition_pixels}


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


def require_context_mask(batch):
    """VPP2's text slot is always key-padded."""
    if batch.get("context_mask") is None:
        raise ValueError("VPP2 action requires context_mask")


def action_loss_is_pad(batch):
    """Restore supervision only on explicit terminal padding, as in master."""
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
