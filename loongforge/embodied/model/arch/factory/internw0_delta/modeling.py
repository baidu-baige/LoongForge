# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""InternW0-Delta's four training objectives and model-specific L3/L4 core.

Math and operation order follow community commit 813b1d2, training/losses.py.
The core consumes encoded [anchor, recent, window] video and action.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from loongforge.embodied.model.registry import register_model

from ...builder import DiffusionDraw, DiffusionRuntime, WorldModel
from ...layout import TokenLayout
from ...spec.providers.internw0_delta.spec import INTERNW0_CONDITION_FRAMES, SEMANTIC_TEACHER_LAYER
from ...spec.providers.internw0_delta.video import InternW0DeltaConditions, delta_token_slice
from ...spec.world import WorldModelSpec
from ...streams.conditions import ConditionBus
from ...streams.engine import AttentionGroup, EngineOutput, StreamEngine
from ..base import resolve_dtype
from ..families import DualStreamWanBase
from .attention import InternW0DeltaJointAttentionEngine
from .config import InternW0DeltaConfig
from .transfer import internw0_delta_to_arch

__all__ = ["InternW0DeltaArchModel", "InternW0DeltaWorldModel"]


def _sum_detached(values: Tensor, group: dist.ProcessGroup | None) -> tuple[Tensor, int]:
    """SUM loss statistics on the DP group, including empty/no_sync steps."""
    result = values.detach().clone()
    if not dist.is_available() or not dist.is_initialized():
        return result, 1
    dist.all_reduce(result, op=dist.ReduceOp.SUM, group=group)
    return result, dist.get_world_size(group)


def _masked_mean(element: Tensor, valid: Tensor, *,
                 group: dist.ProcessGroup | None = None) -> Tensor:
    """Global logged mean with the local gradient scaled for DDP/FSDP averaging."""
    if element.shape != valid.shape:
        raise ValueError(f"loss mask shape {valid.shape} does not match {element.shape}")
    counted = valid.to(device=element.device, dtype=element.dtype)
    numerator = (element * counted).sum()
    statistics, size = _sum_detached(torch.stack((numerator, counted.sum())), group)
    total, count = statistics.unbind()
    count = count.clamp(min=1.0)
    backward = size * numerator / count
    return backward + (total / count - backward.detach())


def _mask(batch: Mapping[str, Any], key: str, shape: tuple[int, ...],
          like: Tensor) -> Tensor | None:
    value = batch.get(key)
    if value is None:
        return None
    if not isinstance(value, Tensor) or tuple(value.shape) != shape:
        raise ValueError(f"{key} must have shape {shape}, got {getattr(value, 'shape', None)}")
    return value.to(device=like.device, dtype=torch.bool)


def _action_valid(batch: Mapping[str, Any], action: Tensor) -> Tensor:
    if action.ndim != 3:
        raise ValueError("action must have shape [B,T,D]")
    valid = torch.ones_like(action, dtype=torch.bool)
    cell = _mask(batch, "action_mask", tuple(action.shape), action)
    time_pad = _mask(batch, "action_is_pad", tuple(action.shape[:2]), action)
    dim_pad = _mask(batch, "action_dim_is_pad",
                    (action.shape[0], action.shape[2]), action)
    if cell is not None:
        valid &= cell
    if time_pad is not None:
        valid &= ~time_pad.unsqueeze(-1)
    if dim_pad is not None:
        valid &= ~dim_pad.unsqueeze(1)
    return valid


def _action_loss(prediction: Tensor, target: Tensor, weight: Tensor, *,
                 batch: Mapping[str, Any],
                 group: dist.ProcessGroup | None = None,
                 expected_pool_count: int | None = None) -> Tensor:
    """Community legacy-sample and family-weighted-cell mixture, before lambda.

    ``weight`` is quantized-t bsmntw, ``batch`` carries canonical action masks,
    dimension/sample weights and [B,K] pool membership. All ranks supply the
    same ordered K pools, even when a pool is empty locally.
    """
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("action prediction and target must have the same [B,T,D] shape")
    raw = F.mse_loss(prediction.float(), target.float(), reduction="none")
    valid = _action_valid(batch, target).to(dtype=raw.dtype)
    dimension_weight = batch.get("action_dim_loss_weight")
    if dimension_weight is not None:
        if tuple(dimension_weight.shape) != (raw.shape[0], raw.shape[2]):
            raise ValueError("action_dim_loss_weight must have shape [B,D]")
        dimension_weight = dimension_weight.to(device=raw.device, dtype=raw.dtype)
    element = raw if dimension_weight is None else raw * dimension_weight.unsqueeze(1)
    per_sample = (element * valid).sum(dim=(1, 2)) / valid.sum(dim=(1, 2)).clamp(min=1.0)
    weight = weight.to(device=raw.device, dtype=raw.dtype).reshape(-1)
    if weight.numel() != raw.shape[0]:
        raise ValueError("action timestep weight must have shape [B]")
    policy = batch.get("action_loss_weighted_valid_cells")
    supplied_policy = policy is not None
    policy = (torch.zeros_like(per_sample, dtype=torch.bool) if policy is None
              else policy.to(device=raw.device, dtype=torch.bool).reshape(-1))
    if policy.numel() != raw.shape[0]:
        raise ValueError("action_loss_weighted_valid_cells batch mismatch")
    pools = batch.get("action_loss_weighted_valid_cells_pool")
    if pools is None:
        if expected_pool_count is not None and expected_pool_count > 1:
            if bool(policy.any()):
                raise ValueError(
                    "InternW0 weighted samples require explicit membership when multiple pools are configured"
                )
            pools = policy.new_zeros((raw.shape[0], expected_pool_count))
        else:
            pools = policy[:, None]
    else:
        pools = pools.to(device=raw.device, dtype=torch.bool)
        if pools.ndim == 1:
            pools = pools.unsqueeze(-1)
        if pools.ndim != 2 or pools.shape[0] != raw.shape[0] or pools.shape[1] <= 0:
            raise ValueError("action_loss_weighted_valid_cells_pool must have shape [B,K], K>0")
        if expected_pool_count is not None and pools.shape[1] != expected_pool_count:
            raise ValueError(f"InternW0 action-loss pool membership requires {expected_pool_count} configured columns")
        memberships = pools.sum(dim=1)
        if bool((memberships > 1).any()):
            raise ValueError("each action sample may belong to at most one family pool")
        pool_policy = memberships == 1
        if supplied_policy and not torch.equal(pool_policy, policy):
            raise ValueError("action weighted-cell policy disagrees with family pool membership")
        policy = pool_policy
    legacy = ~policy
    cell_weight = valid if dimension_weight is None else valid * dimension_weight.unsqueeze(1)
    sample_weight = batch.get("action_loss_weight")
    sample_weight = (torch.ones_like(per_sample) if sample_weight is None
                     else sample_weight.to(device=raw.device, dtype=raw.dtype).reshape(-1))
    if sample_weight.numel() != raw.shape[0]:
        raise ValueError("action_loss_weight batch mismatch")
    if not bool(torch.isfinite(sample_weight).all()) or bool((sample_weight <= 0).any()):
        raise ValueError("action_loss_weight must be finite and positive")
    # Non-unit legacy source weights replace canonical dimension weights.
    nonunit_legacy = legacy & ((sample_weight - 1.0).abs() > 1e-7)
    uniform = (raw * valid).sum(dim=(1, 2)) / valid.sum(dim=(1, 2)).clamp(min=1.0)
    per_sample = torch.where(nonunit_legacy, uniform * sample_weight, per_sample)
    legacy_sum = (per_sample[legacy] * weight[legacy]).sum()
    legacy_count = legacy.sum().to(per_sample.dtype)
    numerators, denominators, counts = [], [], []
    for index in range(pools.shape[1]):
        members = pools[:, index]
        absolute = cell_weight[members]
        relative = absolute / sample_weight[members, None, None]
        denominators.append(relative.sum())
        counts.append((relative.sum(dim=(1, 2)) > 0).sum().to(per_sample.dtype))
        numerators.append((raw[members] * absolute * weight[members, None, None]).sum())
    statistics, size = _sum_detached(torch.stack((
        legacy_sum, legacy_count, *numerators, *denominators, *counts)), group)
    pool_count = pools.shape[1]
    global_numerator = statistics[2:2 + pool_count]
    global_denominator = statistics[2 + pool_count:2 + 2 * pool_count].clamp(min=1e-12)
    global_count = statistics[2 + 2 * pool_count:2 + 3 * pool_count]
    total_count = (statistics[1] + global_count.sum()).clamp(min=1.0)
    local_pools = legacy_sum.new_zeros(())
    global_pools = statistics[0].new_zeros(())
    for index in range(pool_count):
        scale = global_count[index] / global_denominator[index]
        local_pools = local_pools + numerators[index] * scale
        global_pools = global_pools + global_numerator[index] * scale
    backward = size * (legacy_sum + local_pools) / total_count
    global_loss = (statistics[0] + global_pools) / total_count
    return backward + (global_loss - backward.detach())


@dataclass
class _InternW0DeltaRuntime(DiffusionRuntime):
    """Per-sample attention masks in joint and video-stream order."""

    key_valid: Tensor | None = None
    video_query_valid: Tensor | None = None


class InternW0DeltaWorldModel(WorldModel):
    """Window-specific L3 and four losses; no additional public spec fields.

    Args:
        spec: InternW0's base four-objective spec.
        engine: The family's stream engine.
        layout: Static token layout with the delta-query region in video.
        loss_process_group: Data-parallel group. None means WORLD, which is the
            embodied trainer's DP domain; callers with subgroups supply one.
    """

    def __init__(self, spec: WorldModelSpec, *, engine: StreamEngine, layout: TokenLayout,
                 loss_process_group: dist.ProcessGroup | None = None) -> None:
        video = spec.stream("video")
        scope = video.token_timestep
        if scope is None or scope.clean_prefix != INTERNW0_CONDITION_FRAMES:
            raise ValueError(
                f"InternW0 training requires anchor/recent/current (clean_prefix={INTERNW0_CONDITION_FRAMES})"
            )
        delta_slice = delta_token_slice(spec.geometry)
        if layout.range_of("video").length != delta_slice.stop:
            raise ValueError("InternW0 training requires the static video.delta segment")
        needs_teacher = any(loss.name == "semantic_future" for loss in spec.losses)
        if needs_teacher and video.num_layers <= SEMANTIC_TEACHER_LAYER:
            raise ValueError(f"semantic_future requires video capture layer {SEMANTIC_TEACHER_LAYER}")

        super().__init__(spec, engine=engine, layout=layout)
        self.loss_process_group = loss_process_group
        self.action_loss_pool_count: int | None = None
        self.delta_slice = delta_slice
        if needs_teacher:
            self.captures["video"] = tuple(sorted(set(self.captures.get("video", ())) | {SEMANTIC_TEACHER_LAYER}))

    def _configure_action_loss(self, pool_order: tuple[str, ...], group: dist.ProcessGroup | None) -> None:
        """Check the pool schema once on the same DP group used for loss sums."""
        if dist.is_available() and dist.is_initialized():
            size = dist.get_world_size(group)
            if size > 1:
                rank_orders = [None] * size
                dist.all_gather_object(rank_orders, pool_order, group=group)
                if any(order != pool_order for order in rank_orders):
                    raise ValueError(
                        f"InternW0 action-loss pool order differs across data-parallel ranks: {rank_orders}"
                    )
        self.loss_process_group = group
        self.action_loss_pool_count = len(pool_order)

    def build_conditions(self, batch: Mapping[str, Any]) -> ConditionBus:
        """Attach cached text and VLM padding before appending proprio tokens."""
        bus = super().build_conditions(batch)
        for name, key in (("text", "context_mask"), ("vlm", "vlm_mask_cache")):
            value = bus.conditions.get(name)
            if value is None:
                continue
            valid = _mask(batch, key, tuple(value.value.shape[:2]), value.value)
            if valid is not None:
                bus.conditions[name] = replace(value, key_valid=valid)
            elif name == "vlm":
                raise ValueError("vlm_mask_cache is required with vlm_context_cache")
        return bus

    def run_group(self, group: AttentionGroup, inputs: Mapping[str, Tensor],
                  conditions: ConditionBus, runtime: DiffusionRuntime) -> EngineOutput:
        """Apply per-step key validity and pass spatial query validity to video."""
        if not isinstance(runtime, _InternW0DeltaRuntime):
            raise TypeError("InternW0 needs the masks computed by add_noise")
        index = self.spec.attention_groups.index(group)
        plan = replace(self.plans[index], key_valid=runtime.key_valid)
        bus = InternW0DeltaConditions(conditions.conditions, runtime.video_query_valid)
        return self.engine.run(
            group, inputs, {name: self.blocks[name] for name in group.stream_names},
            plan, self.layout, conditions=bus, timesteps=runtime.model_timesteps,
            captures=self.captures)

    def _video_masks(self, batch: Mapping[str, Any], video: Tensor
                     ) -> tuple[Tensor | None, Tensor | None, Tensor]:
        """Canvas validity on latent/token grids and window future-frame validity."""
        pixel = batch.get("video_spatial_valid_mask")
        spatial, tokens = None, None
        if pixel is not None:
            if pixel.ndim != 3 or pixel.shape[0] != video.shape[0]:
                raise ValueError("video_spatial_valid_mask must have shape [B,H,W]")
            fraction = F.adaptive_avg_pool2d(
                pixel.to(device=video.device, dtype=torch.float32).unsqueeze(1),
                video.shape[-2:]).squeeze(1)
            spatial = fraction >= 1.0 - 1e-6
            patch = self.spec.geometry.patch_size[1:]
            tokens = (F.avg_pool2d(spatial.float().unsqueeze(1),
                                  kernel_size=patch, stride=patch).squeeze(1)
                      >= 1.0 - 1e-6).flatten(1)
        future_frames = video.shape[2] - 3
        stride = self.spec.geometry.vae_temporal_stride
        padded = _mask(batch, "image_is_pad",
                       (video.shape[0], 1 + future_frames * stride), video)
        valid = (torch.ones((video.shape[0], future_frames), dtype=torch.bool,
                            device=video.device) if padded is None else
                 ~padded[:, 1:].reshape(video.shape[0], future_frames, stride).all(dim=2))
        return spatial, tokens, valid

    def _attention_masks(self, batch: Mapping[str, Any], video: Tensor,
                         token_valid: Tensor | None, future_valid: Tensor,
                         action_valid: Tensor) -> tuple[Tensor | None, Tensor | None]:
        """Frame/step padding masks keys, spatial padding also masks queries."""
        if token_valid is None and all(batch.get(name) is None for name in (
                "image_is_pad", "memory_video_anchor_is_pad", "memory_video_recent_is_pad",
                "action_mask", "action_is_pad")):
            return None, None
        size = video.shape[0]
        valid = torch.ones((size, 1), device=video.device, dtype=torch.bool)
        memory_valid = []
        for name in ("memory_video_anchor_is_pad", "memory_video_recent_is_pad"):
            pad = batch.get(name)
            if isinstance(pad, Tensor) and pad.shape == (size,):
                pad = pad.unsqueeze(1)
            if pad is not None and (not isinstance(pad, Tensor) or pad.shape != (size, 1)):
                raise ValueError(f"{name} must have shape [B] or [B,1]")
            memory_valid.append(valid if pad is None else ~pad.to(valid))
        image_pad = batch.get("image_is_pad")
        current = valid if image_pad is None else ~image_pad[:, :1].to(valid)
        geometry = self.spec.geometry
        count = geometry.tokens_per_frame
        align = geometry.padded_seq_len - geometry.video_seq_len
        frames = torch.cat((*memory_valid, current, future_valid), dim=1)
        video_keys = torch.cat((
            F.pad(frames.repeat_interleave(count, dim=1), (0, align), value=False),
            valid.expand(-1, count),
        ), dim=1)
        video_queries = None
        if token_valid is not None:
            video_queries = torch.cat((
                F.pad(token_valid.repeat(1, frames.shape[1]), (0, align), value=False),
                token_valid,
            ), dim=1)
            video_keys = video_keys & video_queries
        if batch.get("action_mask") is not None:
            action_keys = action_valid.any(dim=-1)
        else:
            step_pad = batch.get("action_is_pad")
            action_keys = (valid.expand(-1, action_valid.shape[1]) if step_pad is None
                           else ~step_pad.to(valid))
        return torch.cat((video_keys, action_keys), dim=1), video_queries

    def draw(self, batch: Mapping[str, Any]) -> DiffusionDraw:
        """Window video epsilon -> video t -> action epsilon -> action t."""
        diffusion = self.spec.diffusion
        video = self._raw_tensor(batch, self.spec.stream("video"))
        self._clean_prefix("video", video)
        action = self._raw_tensor(batch, self.spec.stream("action"))
        spatial, _, _ = self._video_masks(batch, video)
        noise, sigma, timesteps = {}, {}, {}
        for name, raw in (("video", video), ("action", action)):
            sampler = diffusion.timesteps[name]
            if not sampler.broadcast.is_per_sample or sampler.rng.order != "noise_first":
                raise ValueError("InternW0 requires per-sample, noise-first RNG")
            if name == "video":
                window_noise = torch.randn_like(raw[:, :, 2:].contiguous())
                if spatial is not None:
                    window_noise = window_noise.masked_fill(~spatial[:, None, None], 0.0)
                noise[name] = torch.cat((torch.zeros_like(raw[:, :, :2]), window_noise), dim=2)
            else:
                valid = _action_valid(batch, raw)
                noise[name] = torch.randn_like(raw.masked_fill(~valid, 0.0)).masked_fill(~valid, 0.0)
            sampled = sampler.sample(raw.shape[0], device=raw.device, dtype=torch.float32)
            sigma[name], timesteps[name] = sampler.rng.quantize(
                sampled, num_train_timesteps=diffusion.schedule.num_train_timesteps,
                sample_dtype=raw.dtype)
        return DiffusionDraw(noise=noise, sigma=sigma, model_timesteps=timesteps)

    def add_noise(self, batch: Mapping[str, Any], draw: DiffusionDraw) -> _InternW0DeltaRuntime:
        """No random draws; mask inputs, keep memory/current clean and build delta targets."""
        video = self._raw_tensor(batch, self.spec.stream("video"))
        self._clean_prefix("video", video)
        spatial, token_valid, future_valid = self._video_masks(batch, video)
        if spatial is not None:
            video = video.masked_fill(~spatial[:, None, None], 0.0)
        schedule = self.spec.diffusion.schedule
        window = video[:, :, 2:]
        sigma = draw.sigma["video"].to(video.dtype).reshape(-1, 1, 1, 1, 1)
        epsilon = draw.noise["video"][:, :, 2:]
        if spatial is not None:
            epsilon = epsilon.masked_fill(~spatial[:, None, None], 0.0)
        noised_window = schedule.add_noise(window, epsilon, sigma)
        target_window = schedule.target(window, epsilon, sigma)
        if spatial is not None:
            noised_window = noised_window.masked_fill(~spatial[:, None, None], 0.0)
            target_window = target_window.masked_fill(~spatial[:, None, None], 0.0)
        noised_window = torch.cat((window[:, :, :1], noised_window[:, :, 1:]), dim=2)
        video_valid = future_valid[:, None, :, None, None].expand(
            -1, video.shape[1], -1, video.shape[3], video.shape[4])
        if spatial is not None:
            video_valid = video_valid & spatial[:, None, None]
        action = self._raw_tensor(batch, self.spec.stream("action"))
        action_valid = _action_valid(batch, action)
        action = action.masked_fill(~action_valid, 0.0)
        action_noise = draw.noise["action"].masked_fill(~action_valid, 0.0)
        action_sigma = draw.sigma["action"].to(action.dtype).reshape(-1, 1, 1)
        noised_action = schedule.add_noise(action, action_noise, action_sigma).masked_fill(
            ~action_valid, 0.0)
        target_action = schedule.target(action, action_noise, action_sigma).masked_fill(
            ~action_valid, 0.0)
        delta = window[:, :, 1:] - window[:, :, :-1]
        batch_size, channels, frames, height, width = delta.shape
        patch = self.spec.geometry.patch_size[1:]
        target_delta = F.unfold(
            delta.permute(0, 2, 1, 3, 4).reshape(batch_size * frames, channels, height, width),
            kernel_size=patch, stride=patch).transpose(1, 2).reshape(
                batch_size, frames * self.spec.geometry.tokens_per_frame,
                channels * patch[0] * patch[1]).contiguous()
        delta_valid = future_valid[:, :, None].expand(
            -1, -1, self.spec.geometry.tokens_per_frame)
        if token_valid is not None:
            delta_valid = delta_valid & token_valid[:, None]
        key_valid, video_query_valid = self._attention_masks(
            batch, video, token_valid, future_valid, action_valid)
        return _InternW0DeltaRuntime(
            timesteps=dict(draw.sigma),
            noised={"video": torch.cat((video[:, :, :2], noised_window), dim=2),
                    "action": noised_action},
            noise={"video": draw.noise["video"], "action": action_noise},
            targets={"video": torch.cat((torch.zeros_like(video[:, :, :2]), target_window), dim=2),
                     "action": target_action, "future_delta": target_delta},
            model_timesteps=dict(draw.model_timesteps),
            loss_valid={"video": video_valid, "action": action_valid,
                        "future_delta": delta_valid.flatten(1)},
            key_valid=key_valid, video_query_valid=video_query_valid)

    def compute_losses(self, output: EngineOutput, runtime: DiffusionRuntime,
                       outputs: Mapping[str, Tensor], *, step: int,
                       batch: Mapping[str, Any] | None = None) -> tuple[Tensor, dict[str, Any]]:
        """Compute community four-term math; metrics are unweighted detached scalars."""
        batch = batch if batch is not None else {}
        group = self.loss_process_group
        terms, metrics = [], {}
        for loss in self.spec.losses:
            prediction = outputs[str(loss.head)]
            if loss.name in ("video_flow", "action_flow"):
                stream = self.spec.head(str(loss.head)).source_stream
                weight = loss.weight_of(
                    runtime.model_timesteps[stream],
                    sampler=self.spec.diffusion.sampler_for(stream),
                    num_train_timesteps=self.spec.diffusion.schedule.num_train_timesteps)
                if weight is None:
                    weight = torch.ones_like(runtime.model_timesteps[stream])
                if loss.name == "video_flow":
                    target = runtime.targets["video"][:, :, 3:]
                    prediction = prediction[:, :, 3:]
                    if prediction.shape != target.shape:
                        raise ValueError("video flow prediction and target shapes differ")
                    element = F.mse_loss(prediction.float(), target.float(), reduction="none")
                    value = _masked_mean(element * weight.reshape(-1, 1, 1, 1, 1),
                                         runtime.loss_valid["video"], group=group)
                else:
                    value = _action_loss(prediction, runtime.targets["action"], weight,
                                         batch=batch, group=group,
                                         expected_pool_count=self.action_loss_pool_count)
            elif loss.name == "future_delta":
                target = runtime.targets["future_delta"]
                if prediction.shape != target.shape:
                    raise ValueError("future_delta prediction and target shapes differ")
                element = F.mse_loss(prediction.float(), target.float(), reduction="none").mean(dim=2)
                value = _masked_mean(element, runtime.loss_valid["future_delta"], group=group)
            elif loss.name == "semantic_future":
                real = self.spec.geometry.video_seq_len
                count = self.spec.geometry.tokens_per_frame
                teacher = output.captured[("video", SEMANTIC_TEACHER_LAYER)]
                if prediction.shape[1] != self.delta_slice.stop or teacher.shape != prediction.shape:
                    raise ValueError("semantic_future requires the static video.delta segment in captures")
                student = prediction[:, self.delta_slice]
                teacher = teacher[:, real - count:real].detach()
                _, spatial_tokens, future = self._video_masks(batch, runtime.noised["video"])
                active = runtime.model_timesteps["video"].float() <= (
                    0.5 * self.spec.diffusion.schedule.num_train_timesteps)
                valid = (active & future[:, -1])[:, None].expand(-1, count)
                if spatial_tokens is not None:
                    valid = valid & spatial_tokens
                element = loss.objective.unreduced(student, teacher)
                value = _masked_mean(element, valid, group=group)
                metrics["loss_semantic_future_active"] = active.float().mean().detach()
            else:
                raise ValueError(f"unsupported InternW0 base loss {loss.name!r}")
            weighted = loss.weight_at(step)
            terms.append(weighted * value)
            metrics[f"loss_{loss.name}"] = value.detach()
            metrics[f"{loss.name}/weight"] = weighted
        # Preserve the community left-to-right four-term accumulation order.
        total = terms[0]
        for term in terms[1:]:
            total = total + term
        metrics["loss"] = total.detach()
        return total, metrics


@register_model("internw0_delta")
class InternW0DeltaArchModel(DualStreamWanBase):
    """The InternW0-Delta world model."""

    config_cls = InternW0DeltaConfig
    engine_cls = InternW0DeltaJointAttentionEngine
    transfer = staticmethod(internw0_delta_to_arch)

    @classmethod
    def from_pretrained(cls, cfg: InternW0DeltaConfig) -> InternW0DeltaArchModel:
        """Use the recipe precision for the video RoPE frequency bases."""
        model = super().from_pretrained(cfg)
        model.core.blocks["video"].set_rope_base_dtype(model._dtype)
        model.core.engine.checkpoint_mixed_attn = cfg.mot_checkpoint_mixed_attn
        return model

    def _remap_pretrained_state_dict(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate the checkpoint against the core's action condition."""
        return self.transfer(payload, target_spec=self.spec)

    @classmethod
    def build_core(cls, spec: WorldModelSpec) -> InternW0DeltaWorldModel:
        """Use the model's window RNG and native four-term reductions."""
        return InternW0DeltaWorldModel(
            spec, engine=cls.build_engine(spec), layout=spec.build_layout())

    @classmethod
    def build_towers(cls, cfg: Any, spec: WorldModelSpec) -> dict[str, Any]:
        """Load the declared VAE with explicit training weight requirements."""
        from ...spec.core import build

        video = spec.stream("video")
        if video.source_encoder is None:
            raise ValueError("InternW0 video stream requires a VAE source encoder")
        kwargs = {"spec": spec, "path": cfg.vae_weight_path or cfg.model_id}
        if cfg.require_vae_weights:
            kwargs["require_weights"] = True
        vae = build(video.source_encoder, **kwargs)
        dtype = resolve_dtype(cfg.dtype)
        # The community casts the scaling statistics before taking the reciprocal.
        vae.mean = vae.mean.to(dtype=dtype)
        vae.std = vae.std.to(dtype=dtype)
        vae.scale = [vae.mean, 1.0 / vae.std]
        return {"vae": vae, "image_encoder": None}

    def build_train_runtime(self, *, args: Any, data_cfg: Any, ctx: Any):
        """Return rank-owned services without retaining them on the model."""
        del args
        from .runtime import InternW0TrainRuntime

        if data_cfg is not None:
            group = getattr(ctx, "data_parallel_group", self.core.loss_process_group)
            self.core._configure_action_loss(data_cfg.action_loss_pool_order, group)
        if not self.config.has_online_vlm:
            return None
        return InternW0TrainRuntime(
            self.config.action_vlm_encoder,
            width=self.spec.condition("vlm").width,
            device=ctx.device,
            dtype=self._dtype,
        )

    @torch.no_grad()
    def on_after_train_batch_fetch(
        self, *, args: Any, completed_steps: int, micro_step: int, batch: Any = None,
    ) -> None:
        """Materialize this rank's misses after fetching a CPU worker batch."""
        del completed_steps, micro_step
        from .vlm import materialize_vlm_batch

        if batch is None:
            return
        materialize_vlm_batch(
            batch,
            encoder=getattr(args, "internw0_vlm_encoder", None),
            width=(self.spec.condition("vlm").width
                   if "vlm" in self.spec.stream("action").cross_kv_slots else None),
            device=next(self.core.parameters()).device,
            dtype=self._dtype,
        )

    @torch.no_grad()
    def _encode_raw_video(
        self,
        video: Tensor,
        *,
        expected_frames: int,
        name: str,
    ) -> Tensor:
        """Encode one raw RGB segment and validate its latent geometry."""
        if video.ndim != 5:
            raise ValueError(f"{name} must have shape [B,C,T,H,W], got {tuple(video.shape)}")
        geometry = self.spec.geometry
        expected = (
            geometry.latent_channels,
            expected_frames,
            geometry.latent_grid[1],
            geometry.latent_grid[2],
        )
        latents = self.vae.encode(video.to(dtype=self._dtype), tiled=False).to(
            dtype=self._dtype
        )
        if tuple(latents.shape[1:]) != expected:
            raise ValueError(
                f"VAE produced {name} latents with shape {tuple(latents.shape[1:])}, "
                f"expected {expected}. Check the raw frame sampling and geometry."
            )
        return latents

    def encode_batch(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        """Encode or replay the window, anchor and recent video segments.

        Args:
            sample: Native raw ``video``, ``memory_video_anchor`` and
                ``memory_video_recent`` segments, or the corresponding three
                latent-cache fields. Action, cached conditions and native
                mask/weight/pool fields are passed through.
        """
        if sample.get("vlm_miss_indices") is not None:
            raise ValueError("InternW0 deferred VLM inputs require on_after_train_batch_fetch before forward")
        device = next(self.core.parameters()).device
        geometry = self.spec.geometry
        latent_keys = (
            "video_latents",
            "memory_video_anchor_latents",
            "memory_video_recent_latents",
        )
        raw_keys = ("video", "memory_video_anchor", "memory_video_recent")
        present_latents = [sample.get(key) is not None for key in latent_keys]
        present_raw = [sample.get(key) is not None for key in raw_keys]
        if any(present_latents) and not all(present_latents):
            raise ValueError(
                "InternW0 latent cache must provide video_latents, "
                "memory_video_anchor_latents and memory_video_recent_latents together"
            )
        if any(present_raw) and not all(present_raw):
            raise ValueError(
                "InternW0 raw input must provide video, memory_video_anchor and "
                "memory_video_recent together"
            )
        if all(present_latents):
            window = self._require(sample, "video_latents").to(
                device=device, dtype=self._dtype
            )
            memories = [
                self._require(sample, key).to(device=device, dtype=self._dtype)
                for key in latent_keys[1:]
            ]
        elif all(present_raw):
            raw_window = self._require(sample, "video").to(
                device=device, dtype=self._dtype
            )
            raw_anchor = self._require(sample, "memory_video_anchor").to(
                device=device, dtype=self._dtype
            )
            raw_recent = self._require(sample, "memory_video_recent").to(
                device=device, dtype=self._dtype
            )
            if raw_anchor.ndim == 4:
                raw_anchor = raw_anchor.unsqueeze(2)
            if raw_recent.ndim == 4:
                raw_recent = raw_recent.unsqueeze(2)
            window = self._encode_raw_video(
                raw_window,
                expected_frames=geometry.latent_grid[0] - 2,
                name="video",
            )
            memories = [
                self._encode_raw_video(
                    raw_anchor,
                    expected_frames=1,
                    name="memory_video_anchor",
                ),
                self._encode_raw_video(
                    raw_recent,
                    expected_frames=1,
                    name="memory_video_recent",
                ),
            ]
        elif sample.get("input_latents") is not None:
            window = self._require(sample, "input_latents").to(
                device=device, dtype=self._dtype
            )
            memories = [
                self._require(sample, key).to(device=device, dtype=self._dtype)
                for key in latent_keys[1:]
            ]
        else:
            raise ValueError(
                "InternW0 requires either raw video/memory inputs or the three "
                "latent-cache fields"
            )

        frames, height, width = geometry.latent_grid
        if (window.ndim != 5 or tuple(window.shape[1:]) !=
                (geometry.latent_channels, frames - 2, height, width)):
            raise ValueError(
                "video latents must contain the window, excluding anchor/recent"
            )
        for key, value in zip(latent_keys[1:], memories):
            if tuple(value.shape) != (
                window.shape[0],
                geometry.latent_channels,
                1,
                height,
                width,
            ):
                raise ValueError(f"{key} must have shape [B,C,1,H,W] matching the window")
        out = {
            self.spec.stream("video").batch_key: torch.cat((*memories, window), dim=2),
            self.spec.stream("action").batch_key: self._require(sample, "action").to(
                device=device, dtype=self._dtype),
        }
        uses_vlm = "vlm" in self.spec.stream("action").cross_kv_slots
        hits = sample.get("vlm_cache_hit_mask")
        if uses_vlm:
            context = self._require(sample, "vlm_context_cache")
            mask = self._require(sample, "vlm_mask_cache")
            if context.ndim != 3 or context.shape[0] != window.shape[0]:
                raise ValueError("vlm_context_cache must have shape [B,L,D] for the full batch")
            if mask.ndim != 2 or tuple(mask.shape) != tuple(context.shape[:2]):
                raise ValueError(
                    "vlm_mask_cache must have shape [B,L] matching vlm_context_cache"
                )
            if hits is not None and (not isinstance(hits, Tensor) or hits.shape != (window.shape[0],)):
                raise ValueError(
                    "vlm_cache_hit_mask must have shape [B] for the full batch"
                )
        elif any(sample.get(key) is not None for key in (
                "vlm_context_cache", "vlm_mask_cache", "vlm_cache_hit_mask")):
            raise ValueError("VLM cache input requires action_vlm_context_width in the model config")
        for condition in self.spec.conditions:
            if not condition.enabled or condition.source_key in out:
                continue
            value = self._require(sample, condition.source_key).to(device=device, dtype=self._dtype)
            if condition.name == "proprio":
                dim_pad = sample.get("proprio_dim_is_pad")
                if dim_pad is not None:
                    if dim_pad.ndim == 1:
                        dim_pad = dim_pad.unsqueeze(0)
                    if dim_pad.ndim == 2 and dim_pad.shape[0] == 1:
                        dim_pad = dim_pad.expand(window.shape[0], -1)
                    if dim_pad.shape != value.shape[:1] + value.shape[-1:]:
                        raise ValueError("proprio_dim_is_pad must match proprio width and batch")
                    dim_pad = dim_pad.to(device=device, dtype=torch.bool)
                    if value.ndim == 3:
                        dim_pad = dim_pad.unsqueeze(1)
                    # Mask the sequence first to preserve the community's
                    # strided Linear input and BF16 bias rounding.
                    value = value.masked_fill(dim_pad, 0.0)
                if value.ndim == 3:
                    value = value[:, 0, :]
            out[condition.source_key] = value
        for key in (
                "image_is_pad", "memory_video_anchor_is_pad", "memory_video_recent_is_pad",
                "video_spatial_valid_mask", "context_mask", "vlm_mask_cache", "action_mask",
                "action_is_pad", "action_dim_is_pad", "action_loss_weighted_valid_cells",
                "action_loss_weighted_valid_cells_pool"):
            if sample.get(key) is not None:
                out[key] = sample[key].to(device=device, dtype=torch.bool)
        for key in ("action_dim_loss_weight", "action_loss_weight"):
            if sample.get(key) is not None:
                out[key] = sample[key].to(device=device, dtype=torch.float32)
        if "global_step" in sample:
            out["global_step"] = sample["global_step"]
        return out
