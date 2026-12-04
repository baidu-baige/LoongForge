# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Trainer-facing VPP2 action-stage training on the dual-stream Wan shell.

The current policy freezes the video stream and video head while training the
complete action stream, action head, and action-conditioning projections.
Future extensions can customize freezing or apply parameter-efficient methods
such as LoRA.
Frozen-stream execution lives in ``streams/engine.py``; the Wan tower dtype
and conditioning contracts live in the family shell. This module configures the
shared ``WorldModel`` core directly and keeps VPP2's padding and spec
validation. Parameter freezing uses the trainer's existing module paths or
default hook.
"""

from __future__ import annotations

import logging

import torch

from loongforge.embodied.model.registry import register_model

from ..families import DualStreamWanBase
from ...diffusion.timesteps import UniformShift
from ...streams.blocks.wan_clip import bind_wan_clip_contract
from ...streams.conditions import InjectionKind
from .config import Vpp2Config
from .transfer import (VPP2_PROJECTION_MODULE_PATHS, vpp2_split_to_arch,
                       vpp2_to_arch)

__all__ = ["Vpp2ArchModel"]
logger = logging.getLogger(__name__)


def _action_loss_is_pad(batch):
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
    explicit = batch.get("action_loss_is_pad")
    if explicit is not None:
        if (loss_is_pad is None or explicit.shape != loss_is_pad.shape
                or not torch.equal(explicit.bool(), loss_is_pad.bool())):
            raise ValueError("action_loss_is_pad conflicts with terminal derivation")
    return loss_is_pad


def _validate_vpp2_action_spec(spec):
    """Check VPP2's action-stage invariants before parameters are allocated."""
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


@register_model("vpp2")
class Vpp2ArchModel(DualStreamWanBase):
    """Trainer-facing VPP2 entry: build, freeze, initialize.

    Uses the shared ``WorldModel`` directly via ``frozen_streams`` and
    ``active_streams``; no model-specific ``WorldModel`` subclass is needed.
    """

    config_cls = Vpp2Config
    transfer = staticmethod(vpp2_to_arch)
    frozen_streams = ("video",)
    active_streams = ("action",)
    tower_dtypes = {"vae": torch.float32, "image_encoder": torch.float16}
    passthrough_keys = ("action_is_pad", "action_loss_is_pad",
                        "action_terminal_mask", "context_mask")

    bind_image_encoder = staticmethod(bind_wan_clip_contract)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _validate_vpp2_action_spec(self.spec)
        if getattr(self.config, "gradient_checkpointing", False):
            raise NotImplementedError("VPP2 action gradient checkpointing is unsupported")
        self.freeze_modules()

    @torch.no_grad()
    def _video_latents(self, sample, video):
        """Encode VPP2 conditioning frames and optional zeroed target latents.

        VPP2 differs from ``DualStreamWanBase.encode_batch`` on three points:

        ========================  ==============================  ==============================
        point                     family default                   VPP2
        ========================  ==============================  ==============================
        target ``video_latents``  VAE-encode the whole video      all-zero under the fast path
        i2v condition frames      ``latents[:, :, :cond_frames]``  encoded from ``condition_pixels``
        CLIP input                ``video[:, :, :1]``              ``condition_pixels``
        ========================  ==============================  ==============================

        The target is zeroed because Stage 3 freezes the video stream at
        ``sigma = 1.0``: the frames are overwritten by noise, so their VAE
        encoding is discarded. Slicing the condition frames off that zero
        tensor would return zeros and silently drop the visual conditioning.

        ``condition_pixels`` is the target's first frame, unless the dataset
        carries an independent history clip (``condition_video``); a single
        frame ``condition_observation_video`` may extend it to two frames.

        Returns ``(video_latents, condition_latents, condition_pixels)``.
        """
        geo = self.spec.geometry
        logical = sample.get("video_num_frames", geo.num_frames)
        if isinstance(logical, torch.Tensor):
            values = logical.detach().reshape(-1).tolist()
            if not values or any(v != values[0] for v in values):
                raise ValueError("video_num_frames must be identical across batch")
            logical = values[0]
        if logical != geo.num_frames:
            raise ValueError("video_num_frames must match geometry pixel frames")
        fast = getattr(self.config, "action_only_first_frame_fast_path", False)
        if not fast and video.shape[2] != geo.num_frames:
            raise ValueError(
                "shortened video requires action-only first-frame fast path")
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
        if fast:
            condition_latents = self._encode_pixels(condition_pixels)
            video_latents = condition_latents.new_zeros(
                (video.shape[0], geo.latent_channels, *geo.latent_grid))
        else:
            video_latents = self._encode_pixels(video)
            condition_latents = (video_latents[:, :, :1] if history is None
                                 else self._encode_pixels(history))
        if observation is not None:
            if (observation.ndim != 5 or observation.shape[:2] != video.shape[:2]
                    or observation.shape[2] != 1
                    or observation.shape[-2:] != video.shape[-2:]):
                raise ValueError("condition observation must be [B,3,1,H,W]")
            condition_latents = torch.cat(
                [condition_latents, self._encode_pixels(observation)], dim=2)
        return video_latents, condition_latents, condition_pixels

    def encode_batch(self, sample):
        video = self._require(sample, "video").to(dtype=self._dtype)
        if video.ndim != 5 or video.shape[1] != 3 or video.shape[2] <= 0:
            raise ValueError("video must be [B,3,T,H,W] with at least one frame")
        video_latents, condition_latents, condition_pixels = (
            self._video_latents(sample, video))
        self._vpp2_latents = (video_latents, condition_latents)
        try:
            encoded = super().encode_batch(
                {**sample, "video": condition_pixels})
        finally:
            self._vpp2_latents = None
        if encoded.get("context_mask") is None:
            raise ValueError("VPP2 action requires context_mask")
        _action_loss_is_pad(encoded)
        return encoded

    def encode_video(self, video):
        vpp2_latents = getattr(self, "_vpp2_latents", None)
        if vpp2_latents is not None:
            return vpp2_latents[0]
        return super().encode_video(video)

    def _condition_value(self, cond_spec, sample, video, video_latents):
        vpp2_latents = getattr(self, "_vpp2_latents", None)
        if (cond_spec.kind is InjectionKind.CHANNEL_CONCAT
                and vpp2_latents is not None):
            return self._vpp2_i2v_channels(
                cond_spec, video_latents, vpp2_latents[1])
        return super()._condition_value(
            cond_spec, sample, video, video_latents)

    @staticmethod
    def _vpp2_i2v_channels(cond_spec, video_latents, condition_latents):
        """Build VPP2's i2v block from split ``condition_latents``."""
        latent_channels = video_latents.shape[1]
        if cond_spec.width != 4 + latent_channels:
            raise ValueError(
                f"condition {cond_spec.name!r} declares width="
                f"{cond_spec.width}, but the i2v block is 4 mask channels + "
                f"{latent_channels} latent channels = {4 + latent_channels}")
        cond_frames = condition_latents.shape[2]
        if cond_frames > video_latents.shape[2]:
            raise ValueError(
                f"{cond_frames} conditioned frames exceed the "
                f"{video_latents.shape[2]} latent frames the geometry produces")
        block = video_latents.new_zeros((video_latents.shape[0],
                                         cond_spec.width,
                                         *video_latents.shape[2:]))
        block[:, :4, :cond_frames] = 1.0
        block[:, 4:, :cond_frames] = condition_latents
        return block

    def forward(self, batch, iteration=None):
        total, metrics = super().forward(batch, iteration=iteration)
        metrics.update(loss_action=total.detach(),
                       loss_video=total.detach().new_zeros(()))
        return total, metrics

    def freeze_modules(self):
        """Use FinetuneTrainer's existing default freeze hook."""
        for path in ("blocks.video", "heads.video_flow"):
            self.core.get_submodule(path).requires_grad_(False).eval()

    def materialize(self, device, dtype):
        """The family has no deferred frozen-tower loading lifecycle."""
        raise NotImplementedError(
            "VPP2 --init-on-meta training is unsupported; use eager construction.")

    @classmethod
    def from_pretrained(cls, cfg):
        model = super().from_pretrained(cfg)
        if (cfg.video_checkpoint_path or cfg.action_dit_pretrained_path
                or cfg.projection_init_checkpoint):
            model.load_pretrained()
        return model

    def load_pretrained(self, path=None, device=None):
        """Load VPP2's split video/action weights, or one full checkpoint.

        ``ArchModelBase.load_pretrained`` takes one path and runs it through
        ``transfer``. VPP2's legacy weights are two files, so one path cannot
        name the pair.

        ================  ==========================  ===========================
        ``path``          source of the other half     loads
        ================  ==========================  ===========================
        ``None``          ``config`` (both halves)     split pair
        video half        ``config.action_...``        split pair
        action half       ``config.video_...``         split pair
        full checkpoint   --                           ``transfer(payload)``
        ================  ==========================  ===========================

        The split branch also decides where the 6 projection tensors come from:

        ============================  =========================================
        ``projection_init_checkpoint``  projection weights
        ============================  =========================================
        set                            loaded from that file
        unset                          the values the constructor produced
        ============================  =========================================

        Overriding rather than extending the base signature keeps the trainer's
        ``load_pretrained(path, device)`` call unchanged.
        """
        payload = None if path is None else torch.load(
            path, map_location="cpu", mmap=True, weights_only=True)
        split = isinstance(payload, dict) and ("dit" in payload
                                               or "backbone_state_dict" in payload)
        if path is None or split:
            video_path = self.config.video_checkpoint_path
            action_path = self.config.action_dit_pretrained_path
            if split:
                if "dit" in payload:
                    video_path = path
                else:
                    action_path = path
            if not video_path or not action_path:
                raise ValueError(
                    "Split initialization requires both video and action paths")
            video = torch.load(video_path, map_location="cpu", weights_only=True)
            action = torch.load(action_path, map_location="cpu", weights_only=True)
            state = vpp2_split_to_arch(video["dit"],
                                       action["backbone_state_dict"])
            if self.config.projection_init_checkpoint:
                projection = torch.load(
                    self.config.projection_init_checkpoint,
                    map_location="cpu",
                    weights_only=True,
                )
                if isinstance(projection, dict) and "state_dict" in projection:
                    projection = projection["state_dict"]
                state.update(projection)
            else:
                state.update({
                    key: value
                    for key, value in self.core.state_dict().items()
                    if any(key.startswith(f"{prefix}.")
                           for prefix in VPP2_PROJECTION_MODULE_PATHS)
                })
            self.core.load_state_dict(state, strict=True)
            logger.info("[vpp2] loaded split initialization: video=%d action=%d",
                        len(video["dit"]), len(action["backbone_state_dict"]))
            # Source pretraining progress is not optimizer resume progress.
            step = None
        else:
            self.core.load_state_dict(self.transfer(payload), strict=True)
            step = payload.get("step") if isinstance(payload, dict) else None
        if device is not None:
            self.to(device)
        return step if type(step) is int else None
