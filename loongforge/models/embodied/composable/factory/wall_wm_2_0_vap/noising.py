# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Parallel teacher forcing on physical video and action chunks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import TYPE_CHECKING, Any

import torch
from einops import rearrange
from torch import Tensor
from torch.nn import functional as F  # noqa: N812

from loongforge.models.embodied.input_masks import require_all

from ...diffusion.runtime import DiffusionDraw, DiffusionRuntime, JointNoisingResult
from ...diffusion.timesteps import RngPolicy
from ...losses import BroadcastSpec, ReduceInputs, ReducerContext, WeightedSampleMaskedMean
from ...visibility.mask import ATTENTION_KEYS_VALID
from .config import CAMERA_ID_VOCAB_SIZE, VAP_VIEWS, PtfConfig

if TYPE_CHECKING:
    from ...spec.world import WorldModelSpec
    from .spec import VapLayoutTransform

__all__ = ["ACTION_REDUCER", "CHUNK_AXIS", "CHUNK_RNG", "PairedNoising", "PairedStagedLoss", "Role"]

CHUNK_AXIS = BroadcastSpec(axes=("ptf_chunk",))
CHUNK_RNG = RngPolicy(order="t_first", sigma_dtype="float32")
ACTION_REDUCER = WeightedSampleMaskedMean(dim_weight_key="action_loss_dimension_weights")


class Role(IntEnum):
    """Branch of a parallel teacher-forcing stage."""

    CONDITION = 0
    CLEAN = 1
    NOISY = 2
    ROBUST = 3


@dataclass(frozen=True)
class _VapDraw(DiffusionDraw):
    """Random quantities needed after the two sigma draws and noise tensors."""

    memory_keep: Tensor | None = None
    prefix_delta: Tensor | None = None
    prefix_selected: Tensor | None = None
    prefix_scale: Tensor | None = None


@dataclass(frozen=True)
class PairedNoising:
    """Joint draw order and deterministic input packing for two physical stages."""

    layout: VapLayoutTransform
    ptf: PtfConfig

    def validate(self, spec: WorldModelSpec, batch: Mapping[str, Any], *, training: bool) -> None:
        ptf = self.ptf
        if training and "global_step" not in batch and (
            (ptf.action_prefix_noise_probability and ptf.action_prefix_noise_warmup_steps)
            or (ptf.action_prefix_embedding_dropout_rate and ptf.action_prefix_embedding_dropout_warmup_steps)
        ):
            raise ValueError("VAP prefix warmup requires global_step from the trainer")
        grid = spec.geometry
        video, action = batch["video"], batch["action"]
        size = video.shape[0]
        if video.shape != (size, VAP_VIEWS, grid.latent_channels, *grid.latent_grid):
            raise ValueError("VAP video must be [B, views, channels, frames, height, width] latent windows")
        if action.shape != (size, grid.action_horizon, grid.action_dim):
            raise ValueError("VAP action must match the configured horizon and width")
        if not action.is_floating_point() or not video.is_floating_point() or video.device != action.device:
            raise ValueError("Video and action must be floating point on the same device")
        effective_dof_mask = batch["action_dof_mask"]
        if effective_dof_mask.dtype != torch.bool or effective_dof_mask.shape != action.shape:
            raise ValueError("action_dof_mask must be bool and match the action shape")
        cams = batch["video_camera_ids"]
        if cams.dtype != torch.long or cams.shape != (size, VAP_VIEWS):
            raise ValueError("video_camera_ids must be long [B, views]")
        require_all((cams >= 0) & (cams < CAMERA_ID_VOCAB_SIZE),
                    f"video_camera_ids must be in [0, {CAMERA_ID_VOCAB_SIZE})")
        if self.layout.memory_slots:
            slots = self.layout.memory_slots
            valid, age = batch["memory_valid"], batch["memory_age_steps"]
            if valid.dtype != torch.bool or valid.shape != (size, slots) or age.shape != valid.shape:
                raise ValueError("Memory validity and age must both be [B, slots]")
            if age.dtype != torch.long:
                raise ValueError("Memory age must contain integer control steps")
            require_all(age >= 0, "Memory age must be a non-negative number of control steps")
            if batch["memory_latents"].shape != (size, 1, grid.latent_channels, slots, *grid.latent_grid[1:]):
                raise ValueError("Expected [B, 1, C, slots, H, W] memory latents for view1")

        if batch["text_valid"].shape[0] != size:
            raise ValueError("text_valid must be a matching boolean mask")

    def draw(self, spec: WorldModelSpec, raw: Mapping[str, Tensor], sigma: dict[str, Tensor],
             times: dict[str, Tensor], *, training: bool, step: int) -> _VapDraw:
        """Sample whole contiguous noise tensors before any optional history and prefix draws."""
        noise = {name: torch.randn(x.shape, dtype=x.dtype, device=x.device) for name, x in raw.items()}
        draw = _VapDraw(noise=noise, sigma=sigma, model_timesteps=times)
        if not training:
            return draw
        return self._draw_prefix(spec, draw, raw["action"], step=step)

    def _draw_prefix(self, spec: WorldModelSpec, draw: _VapDraw, action: Tensor, *, step: int) -> _VapDraw:
        """Sample history, A0 perturbation and locked channel dropout in that order."""
        cfg = self.ptf
        batch, _, dim = action.shape
        device = action.device
        memory_keep = prefix_delta = prefix_selected = prefix_scale = None
        if cfg.memory_history_dropout_probability:
            keep = torch.rand(batch, self.layout.memory_slots, device=device)
            keep = keep >= cfg.memory_history_dropout_probability
            keep[:, 0] = True
            memory_keep = keep
        if cfg.action_prefix_noise_probability and step >= cfg.action_prefix_noise_warmup_steps:
            choose = torch.rand(batch, device=device)
            prefix_selected = choose < cfg.action_prefix_noise_probability
            choices = cfg.action_prefix_noise_std_choices
            if choices:
                index = torch.randint(len(choices), (batch,), device=device)
                std = action.new_tensor(choices)[index].view(batch, 1, 1)
            else:
                std = action.new_full((batch, 1, 1), cfg.action_prefix_noise_std)
            noise = torch.randn(batch, spec.geometry.action_video_freq_ratio, dim,
                                device=device, dtype=action.dtype)
            prefix_delta = noise * std
        rate = cfg.action_prefix_embedding_dropout_rate
        probability = cfg.action_prefix_embedding_dropout_sample_probability
        if rate and probability and step >= cfg.action_prefix_embedding_dropout_warmup_steps:
            selected = torch.rand(batch, 1, 1, device=device) < probability
            width = spec.stream("action").residual_width
            keep = torch.rand(batch, 1, width, device=device) >= rate
            prefix_scale = torch.where(selected, keep.to(action.dtype) / (1 - rate), 1.0)
        return replace(draw, memory_keep=memory_keep, prefix_selected=prefix_selected,
                       prefix_delta=prefix_delta, prefix_scale=prefix_scale)

    def _model_timesteps(self, spec: WorldModelSpec, draw: _VapDraw) -> dict[str, Tensor]:
        """Expand noisy chunks on their device. Clean copies and memory use timestep zero."""
        grid = spec.geometry
        video = draw.model_timesteps["video_text"]
        chunk_tokens = VAP_VIEWS * grid.tokens_per_frame * ((grid.window_latent_frames - 1) // grid.num_chunks)
        future = video.repeat_interleave(chunk_tokens, dim=1)
        # The video stream projects the text prefix separately at timestep zero.
        length = spec.build_layout().range_of("video_text").length - self.layout.text_capacity
        action = draw.model_timesteps["action"].repeat_interleave(grid.action_video_freq_ratio, dim=1)
        return {"video_text": F.pad(future, (length - future.shape[1], 0)),
                "action": self._pack_action(torch.zeros_like(action), action)}

    def _noise_chunks(self, spec: WorldModelSpec, clean: Tensor, noise: Tensor, sigma: Tensor, *, axis: int) -> Tensor:
        """Expose the two chunks as views on the raw action or latent time axis."""
        count = sigma.shape[1]
        scale = sigma.to(clean.dtype).reshape(clean.shape[0], *([1] * (axis - 1)), count,
                                              *([1] * (clean.ndim - axis)))
        values = spec.diffusion.schedule.add_noise(
            clean.unflatten(axis, (count, -1)), noise.unflatten(axis, (count, -1)), scale)
        return values.flatten(axis, axis + 1)

    def _pack_action(self, clean: Tensor, noisy: Tensor, robust: Tensor | None = None) -> Tensor:
        """Pack raw actions in the same block order used to recover predictions."""
        if robust is not None and not self.layout.robust_a0:
            raise ValueError("A robust prefix requires robust_a0")
        branches = {Role.CLEAN: clean.chunk(2, dim=1), Role.NOISY: noisy.chunk(2, dim=1)}
        if self.layout.robust_a0:
            branches[Role.ROBUST] = (branches[Role.CLEAN][0] if robust is None else robust,)
        return torch.cat([branches[role][chunk] for chunk, role in self.layout.action_blocks], dim=1)

    def _noise_video(self, spec: WorldModelSpec, video: Tensor, memory: Tensor | None, draw: _VapDraw) -> Tensor:
        """The observation consumes a noise draw but stays clean."""
        future = self._noise_chunks(spec, video[:, :, :, 1:], draw.noise["video_text"][:, :, :, 1:],
                                    draw.sigma["video_text"], axis=3)
        parts = [video, future]
        if memory is not None:
            parts.insert(0, memory.expand(-1, VAP_VIEWS, -1, -1, -1, -1))
        return torch.cat(parts, dim=3)

    def _noise_action(self, spec: WorldModelSpec, clean: Tensor, effective_dof_mask: Tensor, draw: _VapDraw) -> Tensor:
        """Perturb only the conditioning copy of A0, leaving the clean target intact."""
        noisy = self._noise_chunks(spec, clean, draw.noise["action"], draw.sigma["action"], axis=1)
        if draw.prefix_delta is None:
            return self._pack_action(clean, noisy)
        steps = spec.geometry.action_video_freq_ratio
        prefix = clean[:, :steps]
        enabled = torch.ones(clean.shape[-1], dtype=torch.bool, device=clean.device)
        enabled[list(self.ptf.action_prefix_noise_exclude_dims)] = False
        mask = draw.prefix_selected[:, None, None] & effective_dof_mask[:, :steps] & enabled
        prefix = torch.where(mask, (prefix + draw.prefix_delta).clamp(-1, 1), prefix)
        if self.layout.robust_a0:
            return self._pack_action(clean, noisy, prefix)
        return self._pack_action(torch.cat((prefix, clean[:, steps:]), dim=1), noisy)

    @staticmethod
    def _masked_memory(batch: Mapping[str, Any], keep: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
        """Use the same retained slots for latent values, time coordinates and attention."""
        valid = batch["memory_valid"]
        if keep is not None:
            valid = valid & keep
        age = batch["memory_age_steps"].masked_fill(~valid, 0)
        memory = batch["memory_latents"].masked_fill(~valid[:, None, None, :, None, None], 0)
        return memory, age, valid

    def pack(self, spec: WorldModelSpec, batch: Mapping[str, Any], draw: _VapDraw) -> JointNoisingResult:
        """Preserve clean targets while masking and perturbing the conditioning copies."""
        video, action = batch["video"], batch["action"]
        effective_dof_mask = batch["action_dof_mask"]
        # Finite padded commands still condition the next stage. Only replace invalid nonfinite inputs.
        action = action.masked_fill(~effective_dof_mask & ~torch.isfinite(action), 0)
        memory = age = None
        if self.layout.memory_slots:
            memory, age, valid = self._masked_memory(batch, draw.memory_keep)
            if draw.memory_keep is not None:
                batch = {**batch, "memory_valid": valid}
        clean = {"video_text": video, "action": action}
        if batch.get(ATTENTION_KEYS_VALID) and (
                draw.memory_keep is not None or batch["text_valid"].shape[1] < self.layout.text_capacity):
            batch = {**batch, ATTENTION_KEYS_VALID: None}
        schedule = spec.diffusion.schedule
        packed_video = self._noise_video(spec, video, memory, draw)
        packed_action = self._noise_action(spec, action, effective_dof_mask, draw)
        targets = {name: schedule.target(x, draw.noise[name], draw.sigma[name]) for name, x in clean.items()}
        extras = {"camera_ids": batch["video_camera_ids"]}
        if age is not None:
            extras["memory_age"] = age
        if draw.prefix_scale is not None:
            extras["prefix_scale"] = draw.prefix_scale
        runtime = DiffusionRuntime(
            timesteps=draw.sigma, noise=draw.noise, targets=targets,
            noised={"video_text": packed_video, "action": packed_action},
            model_timesteps=self._model_timesteps(spec, draw),
            loss_valid_mask={"action": effective_dof_mask}, condition_extras=extras)
        return JointNoisingResult(runtime=runtime, mask_batch=batch, clean_streams=clean)


def noisy_action(spec: WorldModelSpec, prediction: Tensor) -> Tensor:
    """Recover the action horizon from a full physical action-head output."""
    steps = spec.geometry.action_video_freq_ratio
    blocks = spec.layout_transform.action_blocks
    if prediction.ndim != 3 or prediction.shape[1:] != (len(blocks) * steps, spec.geometry.action_dim):
        raise ValueError("Expected the full [B, packed action tokens, action_dim] prediction")
    pieces = prediction.split(steps, dim=1)
    return torch.cat([p for p, (_, role) in zip(pieces, blocks) if role == Role.NOISY], dim=1)


def unpatchify_video(spec: WorldModelSpec, prediction: Tensor) -> Tensor:
    """Invert the noisy-only head output. Each patch stores channels last."""
    grid = spec.geometry
    frames = grid.window_latent_frames - 1
    expected = (VAP_VIEWS * frames * grid.tokens_per_frame, spec.head("video_flow").output_width)
    _, rows, cols = grid.patch_grid
    _, ph, pw = grid.patch_size
    channels = grid.latent_channels
    if prediction.ndim != 3 or prediction.shape[1:] != expected:
        raise ValueError("Expected [B, noisy video tokens, patch_height * patch_width * channels]")
    return rearrange(
        prediction, "b (e v f h w) (ph pw c) -> b v c (e f) (h ph) (w pw)",
        e=2, v=VAP_VIEWS, f=frames // 2, h=rows, w=cols, ph=ph, pw=pw, c=channels,
    )


@dataclass(frozen=True)
class PairedStagedLoss:
    """Reduce A0, V0, A1, V1 in order and report unweighted stage and modality losses."""

    scale: float

    def __call__(self, spec: WorldModelSpec, runtime: DiffusionRuntime, outputs: Mapping[str, Tensor],
                 context: ReducerContext, step: int) -> tuple[Tensor, dict[str, Tensor]]:
        video = unpatchify_video(spec, outputs["video_flow"]).chunk(2, dim=3)
        action = noisy_action(spec, outputs["action_flow"]).chunk(2, dim=1)
        vtarget = runtime.targets["video_text"][:, :, :, 1:].chunk(2, dim=3)
        atarget = runtime.targets["action"].chunk(2, dim=1)
        valid = runtime.loss_valid_mask["action"].chunk(2, dim=1)
        video_loss, = spec.losses_of(head="video_flow")
        action_loss, = spec.losses_of(head="action_flow")
        action_weight = action_loss.weight_at(step) if self.scale else 0.0
        video_weight = video_loss.weight_at(step) if self.scale else 0.0

        terms: list[Tensor] = []
        metrics: dict[str, Tensor] = {}
        for i in range(2):
            action_term, metrics[f"ar_stage_a{i}_loss"] = action_loss.reduce(
                ReduceInputs(action[i], atarget[i], valid_mask=valid[i], context=context), weight=action_weight)
            video_term, metrics[f"ar_stage_v{i}_loss"] = video_loss.reduce(
                ReduceInputs(video[i], vtarget[i], context=context), weight=video_weight)
            terms.extend((action_term, video_term))

        metrics["action_loss"] = torch.stack((metrics["ar_stage_a0_loss"], metrics["ar_stage_a1_loss"])).mean()
        metrics["video_loss"] = torch.stack((metrics["ar_stage_v0_loss"], metrics["ar_stage_v1_loss"])).mean()
        total = torch.stack(terms).mean()
        if self.scale:
            total = self.scale * total
        metrics["total_loss"] = metrics["loss"] = total.detach()
        return total, metrics
