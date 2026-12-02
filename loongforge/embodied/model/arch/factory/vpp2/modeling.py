# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Trainer-facing VPP2 action-stage training on the dual-stream Wan shell.

The current policy freezes the video stream and video head while training the
complete action stream, action head, and action-conditioning projections.
Future extensions can customize freezing or apply parameter-efficient methods
such as LoRA.
Stream execution adapters live in ``streams/blocks/frozen.py``; the Wan tower
dtype and conditioning contracts live in the family shell. This module selects
the action-stage execution policy and keeps VPP2's padding and spec validation.
Parameter freezing uses the trainer's existing module paths or default hook.
"""

from __future__ import annotations

import logging
from dataclasses import replace

import torch

from loongforge.embodied.model.registry import register_model

from ..families import DualStreamWanBase
from ...builder import WorldModel
from ...diffusion.timesteps import UniformShift
from ...streams.blocks.frozen import FrozenStreamExecution, pack_cross_kv
from ...streams.conditions import ConditionBus, InjectionKind
from .config import Vpp2Config
from .wan_clip import bind_wan_clip_dtype_contract
from .transfer import (VPP2_PROJECTION_MODULE_PATHS, vpp2_split_to_arch,
                       vpp2_to_arch)

__all__ = ["Vpp2TrainerModel"]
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


class Vpp2Core(WorldModel):
    """VPP2 core: frozen video stream, trainable action path.

    The video stream stays frozen and supplies cross-attention K/V; only the
    action path is trained and contributes loss. This remains a core class
    because ``ArchModelBase.core_cls`` instantiates it and delegates the shared
    training loop to the core.
    """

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
        self.execution = FrozenStreamExecution(
            streams=("video",), transforms={"video": pack_cross_kv})

    def train(self, mode=True):
        super().train(mode)
        self.execution.set_eval(self.blocks)
        active = {h.name for h in self.spec.heads}
        for name, head in self.heads.items():
            if name not in active:
                head.eval()
        return self

    def run_group(self, group, inputs, conditions, runtime):
        """Select stream execution without changing the shared training loop."""
        index = self.spec.attention_groups.index(group)
        return self.engine.run(
            group, {n: inputs[n] for n in group.stream_names},
            self.execution.modules(self.blocks, group.stream_names),
            self.plans[index], self.layout, conditions=conditions,
            timesteps={n: runtime.model_timesteps.get(n)
                       for n in group.stream_names},
            captures={n: layers for n, layers in self.captures.items()
                      if n in group.stream_names},
            override=self.execution.attention_override())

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
class Vpp2TrainerModel(DualStreamWanBase):
    """Trainer-facing VPP2 entry: build, freeze, initialize.

    Construction, freezing and initialization stay here; action-stage execution
    and loss hooks stay in ``core_cls`` so the shared trainer loop is unchanged.
    """

    config_cls = Vpp2Config
    transfer = staticmethod(vpp2_to_arch)
    core_cls = Vpp2Core
    separate_video_conditioning = True
    tower_dtypes = {"vae": torch.float32, "image_encoder": torch.float16}
    passthrough_keys = ("action_is_pad", "action_loss_is_pad",
                        "action_terminal_mask", "context_mask")

    def bind_image_encoder(self, encoder):
        """Apply VPP2's legacy Wan CLIP execution contract."""
        return bind_wan_clip_dtype_contract(encoder)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(self.config, "gradient_checkpointing", False):
            raise NotImplementedError("VPP2 action gradient checkpointing is unsupported")
        self._training_rng_initialized = False
        self.freeze_modules()

    def freeze_modules(self):
        """Use FinetuneTrainer's existing default freeze hook."""
        for path in ("blocks.video", "heads.video_flow"):
            self.core.get_submodule(path).requires_grad_(False).eval()

    def to_empty(self, *, device, recurse=True):
        """Initialize projections when explicitly allocating a meta shell."""
        was_meta = any(p.is_meta for p in self.core.parameters())
        result = super().to_empty(device=device, recurse=recurse)
        if was_meta and recurse and not any(p.is_meta for p in self.core.parameters()):
            for prefix in VPP2_PROJECTION_MODULE_PATHS:
                self.core.get_submodule(prefix).reset_parameters()
        return result

    def materialize(self, device, dtype):
        """The family has no deferred frozen-tower loading lifecycle."""
        raise NotImplementedError(
            "VPP2 --init-on-meta training is unsupported; use eager construction. "
            "Explicit to_empty() resets projections but requires reloading all "
            "backbone and frozen towers.")

    @classmethod
    def from_pretrained(cls, cfg):
        model = super().from_pretrained(cfg)
        if (cfg.video_checkpoint_path or cfg.action_dit_pretrained_path
                or cfg.projection_init_checkpoint):
            model._load_initializers(cfg.video_checkpoint_path,
                                     cfg.action_dit_pretrained_path)
        return model

    def _load_initializers(self, video_path, action_path):
        if not video_path or not action_path:
            raise ValueError("Split initialization requires both video and action paths")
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
        return None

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
