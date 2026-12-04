# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""InternW0-Delta's four training objectives and model-specific L3/L4 core.

Math and operation order follow community commit 813b1d2, training/losses.py.
The core consumes encoded [anchor, recent, window] video and action.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn

from loongforge.embodied.model.registry import register_model

from ...builder import DiffusionDraw, DiffusionRuntime, WorldModel
from ...layout import TokenLayout
from ...losses import LossSpec
from ...spec.core import Spec, build
from ...spec.providers.internw0_delta.masks import action_valid_mask, read_batch_mask
from ...spec.providers.internw0_delta.spec import INTERNW0_CONDITION_FRAMES, SEMANTIC_TEACHER_LAYER
from ...spec.providers.internw0_delta.streams import InternW0DeltaConditions
from ...spec.providers.internw0_delta.visibility import delta_token_slice
from ...spec.world import WorldModelSpec
from ...streams.conditions import ConditionBus
from ...streams.engine import EngineOutput, JointAttentionEngine, StreamEngine, _joint_attention
from ...streams.state import QKV
from ...visibility.mask import AttentionPlan
from ..base import resolve_dtype
from ..families import DualStreamWanBase
from .config import InternW0DeltaConfig
from .transfer import internw0_delta_to_arch
from .rynnbrain import RynnBrainEncoder
from .vlm import materialize_vlm_batch

__all__ = ["InternW0DeltaArchModel", "InternW0DeltaWorldModel"]
logger = logging.getLogger(__name__)


class _InternW0JointAttentionEngine(JointAttentionEngine):
    """Select the community's compiled FlexAttention or padded-batch SDPA."""

    def __init__(self, *, backend: str = "dense", block_size: int | None = None) -> None:
        super().__init__(backend=backend, block_size=block_size)
        self._compiled_flex = None
        if backend == "flex":
            from torch.nn.attention.flex_attention import flex_attention

            self._compiled_flex = torch.compile(flex_attention, dynamic=True, fullgraph=True)

    def _materialize_attention_mask(self, plan: AttentionPlan, *, query_dtype: torch.dtype) -> Any:
        if self.backend == "flex" and plan.key_valid is not None:
            if not bool(plan.key_valid.all()):
                return plan.dense_bool()
            plan = replace(plan, key_valid=None)
        return super()._materialize_attention_mask(plan, query_dtype=query_dtype)

    def _execute_attention(self, packed: QKV, mask: Any) -> Tensor:
        if self.backend == "flex" and isinstance(mask, Tensor):
            return _joint_attention(packed, mask, backend="dense")
        if self._compiled_flex is not None and packed.q.device.type == "cuda":
            return _joint_attention(packed, mask, backend=self.backend, flex_kernel=self._compiled_flex)
        return super()._execute_attention(packed, mask)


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
            valid = read_batch_mask(batch, key, tuple(value.value.shape[:2]), value.value)
            if valid is not None:
                bus.conditions[name] = replace(value, key_valid=valid)
            elif name == "vlm":
                raise ValueError("vlm_mask_cache is required with vlm_context_cache")
        return bus

    def _prepare_group_attention(self, plan: AttentionPlan, conditions: ConditionBus,
                                 runtime: DiffusionRuntime) -> tuple[AttentionPlan, ConditionBus]:
        """Apply per-step key validity and pass spatial query validity to video."""
        if not isinstance(runtime, _InternW0DeltaRuntime):
            raise TypeError("InternW0 needs the masks computed by add_noise")
        bus = InternW0DeltaConditions(
            conditions=dict(conditions.conditions),
            video_query_valid=runtime.video_query_valid,
        )
        return replace(plan, key_valid=runtime.key_valid), bus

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
        padded = read_batch_mask(batch, "image_is_pad",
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
                valid = action_valid_mask(batch, raw)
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
        action_valid = action_valid_mask(batch, action)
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
        """Provide the online teacher to the shared loss loop."""
        if any(loss.name == "semantic_future" for loss in self.spec.losses):
            teacher = output.require_capture("video", SEMANTIC_TEACHER_LAYER)
            runtime = replace(runtime, targets={**runtime.targets, "semantic_future": teacher})
        return super().compute_losses(output, runtime, outputs, step=step, batch=batch)

    def _loss_value(self, loss: LossSpec, runtime: DiffusionRuntime, outputs: Mapping[str, Tensor], *,
                    batch: Mapping[str, Any] | None = None, active: Tensor | None = None) -> Tensor:
        """Prepare InternW0-specific targets and distributed reduction inputs."""
        prediction = outputs[str(loss.head)]
        group = self.loss_process_group
        batch = {} if batch is None else batch
        if loss.name in ("video_flow", "action_flow"):
            stream = self.spec.head(str(loss.head)).source_stream
            weight = self._loss_timestep_weight(loss, runtime, stream)
            if weight is None:
                weight = torch.ones_like(runtime.model_timesteps[stream])
            if loss.name == "action_flow":
                error = loss.objective.unreduced(prediction, runtime.targets["action"])
                return loss.reducer(error, weight=weight, batch=batch, group=group,
                                    expected_pool_count=self.action_loss_pool_count)
            target = runtime.targets["video"]
            prefix = self._clean_prefix("video", target)
            error = loss.objective.unreduced(prediction[:, :, prefix:], target[:, :, prefix:])
            return loss.reducer(error, weight=weight, valid=runtime.loss_valid["video"], group=group)
        if loss.name == "future_delta":
            target = runtime.targets["future_delta"]
            error = loss.objective.unreduced(prediction, target).mean(dim=2)
            return loss.reducer(error, valid=runtime.loss_valid["future_delta"], group=group)
        if loss.name == "semantic_future":
            if active is None:
                raise ValueError("semantic_future requires a teacher capture and an active-sample mask")
            real = self.spec.geometry.video_seq_len
            count = self.spec.geometry.tokens_per_frame
            teacher = runtime.targets["semantic_future"]
            if prediction.shape[1] != self.delta_slice.stop or teacher.shape != prediction.shape:
                raise ValueError("semantic_future requires the static video.delta segment in captures")
            student = prediction[:, self.delta_slice]
            teacher = teacher[:, real - count:real].detach()
            _, spatial_tokens, future = self._video_masks(batch, runtime.noised["video"])
            valid = (active & future[:, -1])[:, None].expand(-1, count)
            if spatial_tokens is not None:
                valid = valid & spatial_tokens
            error = loss.objective.unreduced(student, teacher)
            return loss.reducer(error, valid=valid, group=group)
        raise ValueError(f"unsupported InternW0 base loss {loss.name!r}")

    def _sum_loss_terms(self, terms: Sequence[Tensor]) -> Tensor:
        """Preserve the community's left-to-right floating-point accumulation."""
        total = terms[0]
        for term in terms[1:]:
            total = total + term
        return total


@register_model("internw0_delta")
class InternW0DeltaArchModel(DualStreamWanBase):
    """The InternW0-Delta world model."""

    config_cls = InternW0DeltaConfig
    engine_cls = _InternW0JointAttentionEngine
    transfer = staticmethod(internw0_delta_to_arch)

    def __init__(self, config: InternW0DeltaConfig, core: InternW0DeltaWorldModel, *, vae: nn.Module,
                 image_encoder: nn.Module | None, vlm_factory: Callable[..., nn.Module] | None = None) -> None:
        super().__init__(config, core, vae=vae, image_encoder=image_encoder)
        self._vlm_factory = vlm_factory if vlm_factory is not None else self._build_vlm_factory(config)
        # Cache the frozen tower outside the registered modules and training checkpoints.
        self._vlm_cache: tuple[torch.device, nn.Module] | None = None

    @classmethod
    def from_pretrained(cls, cfg: InternW0DeltaConfig) -> InternW0DeltaArchModel:
        """Apply the recipe's RoPE precision and attention checkpointing."""
        model = super().from_pretrained(cfg)
        model.core.blocks["video"].set_rope_base_dtype(model._dtype)
        if cfg.mot_checkpoint_mixed_attn:
            model.core.engine.checkpoint_joint_attention = True
            model.core.engine.checkpoint_post_attn_streams = frozenset(model.spec.stream_names)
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
        """Build the VAE and bind the optional rank-local VLM tower factory."""
        video = spec.stream("video")
        if video.source_encoder is None:
            raise ValueError("InternW0 video stream requires a VAE source encoder")
        vae = cls._build_video_vae(video.source_encoder, spec=spec, path=cfg.vae_weight_path or cfg.model_id or "",
                                   require_weights=cfg.require_vae_weights)
        dtype = resolve_dtype(cfg.dtype)
        # The community casts the scaling statistics before taking the reciprocal.
        vae.mean = vae.mean.to(dtype=dtype)
        vae.std = vae.std.to(dtype=dtype)
        vae.scale = [vae.mean, 1.0 / vae.std]
        return {"vae": vae, "image_encoder": None, "vlm_factory": cls._build_vlm_factory(cfg)}

    @staticmethod
    def _build_video_vae(source_encoder: Spec, *, spec: WorldModelSpec, path: str, require_weights: bool) -> nn.Module:
        """Initialize the shared Wan VAE and apply the InternW0 weight policy."""
        geometry = spec.geometry
        stem = {16: "Wan2.1_VAE", 48: "Wan2.2_VAE"}.get(geometry.latent_channels)
        if stem is None:
            raise ValueError(f"geometry.latent_channels={geometry.latent_channels} matches no Wan VAE")
        if geometry.vae_temporal_stride != 4:
            raise ValueError(f"geometry.vae_temporal_stride={geometry.vae_temporal_stride}, "
                             f"but {stem} requires temporal stride 4.")
        weights = None
        if path:
            root = Path(path).expanduser()
            candidates = (root / f"{stem}.pth", root / f"{stem}.safetensors") if root.is_dir() else (root,)
            weights = next((candidate for candidate in candidates if candidate.is_file()), None)
        if weights is None and require_weights:
            raise FileNotFoundError(f"Required Wan VAE weights {stem}.pth were not found under {path!r}")

        vae = build(source_encoder, spec=spec)
        if weights is None:
            vae._arch_weight_receipt = {"loaded": False, "strict": require_weights}
            return vae
        if weights.suffix == ".safetensors":
            from safetensors.torch import load_file

            state = load_file(str(weights), device="cpu")
        else:
            state = torch.load(weights, map_location="cpu", weights_only=True)
        for key in ("state_dict", "model_state"):
            if isinstance(state, dict) and key in state:
                state = state[key]
        missing, unexpected = getattr(vae, "model", vae).load_state_dict(state, strict=require_weights)
        vae._arch_weight_receipt = {
            "loaded": True, "path": str(weights.resolve()), "strict": require_weights, "tensor_keys": len(state),
            "missing_keys": list(missing), "unexpected_keys": list(unexpected),
        }
        logger.info("[arch] VAE loaded from %s; missing=%d unexpected=%d", weights, len(missing), len(unexpected))
        return vae

    @staticmethod
    def _build_vlm_factory(cfg: InternW0DeltaConfig) -> Callable[..., nn.Module] | None:
        if not cfg.has_online_vlm:
            return None
        return partial(RynnBrainEncoder, config=cfg.action_vlm_encoder)

    def on_after_data_iterators_initialized(self, *, data_cfg: Any, ctx: Any, **_: Any) -> None:
        """Bind the configured source pools to the training data-parallel group."""
        if data_cfg is not None:
            group = getattr(ctx, "data_parallel_group", self.core.loss_process_group)
            self.core._configure_action_loss(data_cfg.action_loss_pool_order, group)

    def close_training_towers(self) -> None:
        """Release the online tower when training exits."""
        self._vlm_cache = None

    def _get_vlm_encoder(self, *, width: int | None, device: torch.device) -> nn.Module | None:
        if width is None or self._vlm_factory is None:
            return None
        if self._vlm_cache is None or self._vlm_cache[0] != device:
            self._vlm_cache = None
            # Loading the tower must not advance the diffusion RNG.
            devices = [device] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                encoder = self._vlm_factory(device=device, dtype=self._dtype)
            if int(encoder.context_dim) != width:
                raise ValueError(f"InternW0 VLM hidden width {encoder.context_dim} does not match action width {width}")
            self._vlm_cache = (device, encoder)
        return self._vlm_cache[1]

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
        device = next(self.core.parameters()).device
        if sample.get("vlm_miss_indices") is not None:
            sample = dict(sample)
            width = self.spec.condition("vlm").width if "vlm" in self.spec.stream("action").cross_kv_slots else None
            with torch.autocast(device_type=device.type, enabled=False):
                materialize_vlm_batch(sample, encoder=self._get_vlm_encoder(width=width, device=device),
                                      width=width, device=device, dtype=self._dtype)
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
