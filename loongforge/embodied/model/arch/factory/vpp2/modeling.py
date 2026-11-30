# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Trainer-facing action-only VPP2 on the dual-stream Wan family shell.

Everything that is "an action stage on a frozen video stream" lives in the
family shell (``families/dual_stream_wan.py``): the frozen adapter, the split
attention override, the stage freeze, the pinned tower dtypes, the Wan CLIP
contract and the conditioning path. What is left here is what is VPP2 and
nothing else -- the Wan action timestep units, the terminal-padding rule its
data pipeline carries, and the three validations that pin its spec.
"""

from __future__ import annotations

import logging
from dataclasses import replace

import torch

from loongforge.embodied.model.registry import register_model

from ..families import DualStreamWanBase, StagedWorldModel
from ...diffusion.timesteps import UniformShift
from ...streams.conditions import ConditionBus, InjectionKind
from .config import Vpp2Config
from .transfer import VPP2_SPLIT_CHECKPOINT, vpp2_to_arch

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


class Vpp2ActionWorldModel(StagedWorldModel):
    """VPP2 action hooks; forward orchestration stays in shared WorldModel."""

    frozen_streams = ("video",)
    pack_frozen_context = True

    def __init__(self, spec, **kwargs):
        super().__init__(spec, **kwargs)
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
        losses = tuple(t for t in spec.losses
                       if t.head == action_heads[0].name)
        if len(losses) != 1:
            raise ValueError("VPP2 action requires exactly one action loss")
        # Keep the video head's checkpoint namespace without dispatching it.
        self.spec = replace(spec, heads=action_heads, losses=losses)
        self.captures = self.spec.captures()

    def build_conditions(self, batch):
        bus = ConditionBus()
        for cond in self.spec.conditions:
            if not cond.enabled:
                continue
            if self.training and cond.dropout_prob:
                raise NotImplementedError("VPP2 action CFG dropout is unsupported")
            value = batch[cond.source_key]
            if cond.encoder is not None:
                value = self.condition_encoders[cond.name](value)
            mask = None
            if cond.name == "text":
                mask = batch.get("context_mask")
                if mask is None:
                    raise ValueError("VPP2 action requires context_mask")
                mask = mask.to(device=value.device, dtype=torch.bool)
            elif cond.kind is InjectionKind.APPEND_TO_SLOT:
                mask = torch.ones(value.shape[:2], device=value.device,
                                  dtype=torch.bool)
            bus.add(cond.materialize(value, key_valid=mask))
        return bus

    def add_noise(self, batch, draw):
        # Retain the action stage's stricter terminal/explicit-mask validation;
        # the provider's LossMaskSpec performs the actual masked reduction.
        _action_loss_is_pad(batch)
        return super().add_noise(batch, draw)

    def compute_losses(self, output, runtime, outputs, *, step, batch=None):
        total, metrics = super().compute_losses(
            output, runtime, outputs, step=step, batch=batch)
        metrics.update(loss_action=total.detach(),
                       loss_video=total.detach().new_zeros(()))
        return total, metrics


@register_model("vpp2")
class Vpp2ArchModel(DualStreamWanBase):
    """The VPP2 world model."""

    config_cls = Vpp2Config
    transfer = staticmethod(vpp2_to_arch)
    core_cls = Vpp2ActionWorldModel
    separate_video_conditioning = True
    tower_dtypes = {"vae": torch.float32, "image_encoder": torch.float16}
    passthrough_keys = ("action_is_pad", "action_loss_is_pad",
                        "action_terminal_mask", "context_mask")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(self.config, "gradient_checkpointing", False):
            raise NotImplementedError("VPP2 action gradient checkpointing is unsupported")
        self._training_rng_initialized = False
        self.freeze_modules()

    def freeze_modules(self):
        """Use FinetuneTrainer's existing default freeze hook."""
        self.core.freeze_modules()

    def to_empty(self, *, device, recurse=True):
        """Initialize projections when explicitly allocating a meta shell."""
        was_meta = any(p.is_meta for p in self.core.parameters())
        result = super().to_empty(device=device, recurse=recurse)
        if was_meta and recurse and not any(p.is_meta for p in self.core.parameters()):
            for prefix in VPP2_SPLIT_CHECKPOINT.linear_prefixes:
                self.core.get_submodule(prefix).reset_parameters()
        return result

    def materialize(self, device, dtype):
        """The family has no deferred frozen-tower loading lifecycle."""
        raise NotImplementedError(
            "VPP2 --init-on-meta training is unsupported; use eager construction. "
            "Meta split validation is preflight only. Explicit to_empty() resets "
            "projections but requires reloading all backbone and frozen towers.")

    def ddp_bucket_order(self):
        """Declare action-stage wire order using the existing Parameter refs.

        BF16 reduction depends on wire layout. Preserve the established initial
        traversal and only prioritize the shared-conditioning rebuilt tail.
        """
        from loongforge.embodied.distributed.ddp_utils.ordered_allreduce import (
            BucketOrder,
        )

        action = self.core.blocks["action"]
        text = action.context_embedding["text"]
        proprio = self.core.condition_encoders["proprio"]
        initial = []

        def append(module):
            initial.extend(module.parameters())

        append(action.action_encoder)
        append(text)
        append(action.time_embedding)
        append(action.time_projection)
        for block in action.blocks:
            initial.append(block.modulation)
            append(block.self_attn)
            cross = block.cross_attn
            append(cross.q)
            append(cross.kv["text"].k)
            append(cross.kv["text"].v)
            append(cross.o)
            append(cross.norm_q)
            append(cross.kv["text"].norm_k)
            append(block.ffn)
        append(self.core.heads["action_flow"].head)
        append(proprio)
        rebuilt = tuple(
            p for module in (text, action.action_encoder, action.time_projection,
                             action.time_embedding, proprio)
            for p in reversed(tuple(module.parameters()))
        )
        order = BucketOrder(tuple(initial), rebuilt)
        order.validate(self.parameters())
        return order

    @classmethod
    def from_pretrained(cls, cfg):
        model = super().from_pretrained(cfg)
        if (cfg.video_checkpoint_path or cfg.action_dit_pretrained_path
                or cfg.projection_init_checkpoint):
            model._load_initializers(cfg.video_checkpoint_path,
                                     cfg.action_dit_pretrained_path)
        return model

    def _load_initializers(self, video_path, action_path):
        from .initialization import load_split_initializers

        if not video_path or not action_path:
            raise ValueError("Split initialization requires both video and action paths")
        report = load_split_initializers(
            self.core, VPP2_SPLIT_CHECKPOINT, video_path, action_path,
            projection_init_checkpoint=self.config.projection_init_checkpoint)
        logger.info(
            "[vpp2] strict split initialization: video=%d action=%d projection_init=%d "
            "validation_only=%s",
            report.video_tensors, report.action_tensors, report.random_tensors,
            report.validation_only,
        )
        return report

    def load_pretrained(self, path, device=None):
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if isinstance(payload, dict) and ("dit" in payload or
                                         "backbone_state_dict" in payload):
            is_video = "dit" in payload
            del payload
            self._load_initializers(
                path if is_video else self.config.video_checkpoint_path,
                self.config.action_dit_pretrained_path if is_video else path)
            # Source pretraining progress is not optimizer resume progress.
            step = None
        else:
            self.core.load_state_dict(self.transfer(payload), strict=True)
            step = payload.get("step") if isinstance(payload, dict) else None
        if device is not None:
            self.to(device)
        return step if type(step) is int else None

    def on_after_data_iterators_initialized(self, *, args, ctx, **kwargs):
        """Reset training RNG once after loader creation using args.seed + rank.

        Resume preserves restored RNG. Projections were initialized at model
        construction or overridden by an optional alignment bundle.
        """
        if self._training_rng_initialized:
            return
        if not getattr(args, "resume", False):
            from loongforge.embodied.train.utils.utils import set_seed

            set_seed(args.seed + ctx.rank)
        self._training_rng_initialized = True
