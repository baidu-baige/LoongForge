# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from typing import Any, Mapping, Tuple, Dict, Optional
import math

from ....diffusion.schedule import DiscreteFlowMatchTable
from ....diffusion.loss import PerFrameMaskedReducer
from .spec import SingleStreamSpec
from .trunk import _SharedWanTrunk


class SingleStreamCore(nn.Module):
    """``ArchCore`` implementation for single-trunk multi-segment Wan models.

    Parameter namespaces:
      * ``trunk.*`` -- shared Wan DiT blocks, input embedders, condition
        embedders, and shared ``norm_out`` / ``output_modulation``;
      * ``heads.video_flow.*`` -- video output projection;
      * ``heads.action_flow.*`` -- action output projection.
    """

    def __init__(self, spec: SingleStreamSpec) -> None:
        super().__init__()
        self.spec = spec
        self.trunk = _SharedWanTrunk(spec)
        patch_vol = math.prod(spec.patch_size)
        self.heads = nn.ModuleDict({
            "video_flow": nn.Linear(spec.hidden_size, spec.latent_channels * patch_vol),
            "action_flow": nn.Linear(spec.hidden_size, spec.action_dim),
        })
        self.video_schedule = DiscreteFlowMatchTable(
            num_train_timesteps=spec.num_train_timesteps,
            shift=spec.video_shift,
            sigma_min=spec.sigma_min,
            extra_one_step=spec.extra_one_step,
        )
        self.action_schedule = DiscreteFlowMatchTable(
            num_train_timesteps=spec.num_train_timesteps,
            shift=spec.action_shift,
            sigma_min=spec.sigma_min,
            extra_one_step=spec.extra_one_step,
        )
        self.reducer = PerFrameMaskedReducer(eps=1e-6)

    @classmethod
    def from_spec(cls, spec: SingleStreamSpec, **options: Any) -> "SingleStreamCore":
        """Build ``SingleStreamCore`` from a validated ``SingleStreamSpec``."""
        if options:
            raise ValueError(
                f"SingleStreamCore.from_spec got unknown options {sorted(options)}"
            )
        if not isinstance(spec, SingleStreamSpec):
            raise TypeError(
                f"SingleStreamCore expects SingleStreamSpec, got {type(spec).__name__}"
            )
        return cls(spec)

    def frozen_module_paths(self) -> Tuple[str, ...]:
        """All trunk and head modules are trainable by default."""
        return ()

    def _noise_stream(
        self,
        latent: Tensor,
        schedule: DiscreteFlowMatchTable,
        *,
        action_mask: Optional[Tensor] = None,
        noisy_cond_prob: float = 0.0,
        cpu_gen: Optional[torch.Generator] = None,
        cuda_gen: Optional[torch.Generator] = None,
    ) -> Dict[str, Tensor]:
        batch_size, _, frames, _, _ = latent.shape
        timestep_ids = schedule.sample_ids(frames, generator=cpu_gen)
        noise = torch.empty_like(latent).normal_(generator=cuda_gen)
        device_ids = timestep_ids.to(latent.device, non_blocking=latent.is_cuda)
        timesteps = schedule.timesteps_for_ids(device_ids)
        sigma = schedule.sigmas_for_ids(latent, device_ids, t_dim=2)
        noisy = (1.0 - sigma) * latent + sigma * noise
        targets = noise - latent

        if torch.rand(1, generator=cpu_gen).item() < noisy_cond_prob:
            cond_ids = schedule.sample_ids(
                frames, min_boundary=0.5, max_boundary=1.0, generator=cpu_gen
            )
            cond_noise = torch.empty_like(latent).normal_(generator=cuda_gen)
            device_cond_ids = cond_ids.to(latent.device, non_blocking=latent.is_cuda)
            cond_timesteps = schedule.timesteps_for_ids(device_cond_ids)
            cond_sigma = schedule.sigmas_for_ids(latent, device_cond_ids, t_dim=2)
            cond_latent = (1.0 - cond_sigma) * latent + cond_sigma * cond_noise
        else:
            cond_timesteps = torch.zeros_like(timesteps)
            cond_latent = latent

        if action_mask is not None:
            mask = action_mask.to(device=latent.device, dtype=latent.dtype)
            noisy = noisy * mask
            targets = targets * mask
            cond_latent = cond_latent * mask

        return {
            "noisy": noisy,
            "cond": cond_latent,
            "targets": targets,
            "timesteps": timesteps[None].repeat(batch_size, 1),
            "timestep_ids": device_ids[None].repeat(batch_size, 1),
            "cond_timesteps": cond_timesteps[None].repeat(batch_size, 1),
        }

    def predict_segments(
        self,
        *,
        noisy_latent: Tensor,
        cond_latent: Tensor,
        noisy_action: Tensor,
        cond_action: Tensor,
        text_emb: Tensor,
        latent_timesteps: Tensor,
        latent_cond_timesteps: Tensor,
        action_timesteps: Tensor,
        action_cond_timesteps: Tensor,
        chunk_size: int,
        window_size: int,
    ) -> Tuple[Tensor, Tensor]:
        """Deterministic forward for parity checks: ``(latent_pred, action_pred)``."""
        batch_size, _, frames, height, width = noisy_latent.shape
        pt, ph, pw = self.spec.patch_size
        latent_h, action_h = self.trunk(
            noisy_latent=noisy_latent,
            cond_latent=cond_latent,
            noisy_action=noisy_action,
            cond_action=cond_action,
            text_emb=text_emb,
            latent_timesteps=latent_timesteps,
            latent_cond_timesteps=latent_cond_timesteps,
            action_timesteps=action_timesteps,
            action_cond_timesteps=action_cond_timesteps,
            chunk_size=chunk_size,
            window_size=window_size,
        )
        nf, nh, nw = frames // pt, height // ph, width // pw
        latent_pred = (
            self.heads["video_flow"](latent_h)
            .reshape(batch_size, nf, nh, nw, pt, ph, pw, self.spec.latent_channels)
            .permute(0, 7, 1, 4, 2, 5, 3, 6)
            .reshape(batch_size, self.spec.latent_channels, frames, height, width)
        )
        action_pred = self.heads["action_flow"](action_h).reshape(
            batch_size, -1, self.spec.action_dim
        )
        return latent_pred, action_pred

    def forward(self, batch: Mapping[str, Any]) -> Tuple[Tensor, Dict[str, Any]]:
        """One training step: sample per-frame noise, run trunk, reduce losses."""
        latents = batch["latents"]
        actions = batch["actions"]
        actions_mask = batch["actions_mask"]
        text_emb = batch["text_emb"]
        cpu_gen = batch.get("cpu_gen")
        cuda_gen = batch.get("cuda_gen")

        video_state = self._noise_stream(
            latents, self.video_schedule,
            noisy_cond_prob=self.spec.noisy_cond_prob,
            cpu_gen=cpu_gen, cuda_gen=cuda_gen,
        )
        action_state = self._noise_stream(
            actions, self.action_schedule,
            action_mask=actions_mask,
            noisy_cond_prob=self.spec.action_noisy_cond_prob,
            cpu_gen=cpu_gen, cuda_gen=cuda_gen,
        )
        if self.spec.random_window:
            chunk_size = int(
                torch.randint(1, self.spec.chunk_size + 1, (1,),
                              generator=cpu_gen).item()
            )
            window_low = min(4, self.spec.window_size)
            window_size = int(
                torch.randint(window_low, self.spec.window_size + 1, (1,),
                              generator=cpu_gen).item()
            )
        else:
            chunk_size = self.spec.chunk_size
            window_size = self.spec.window_size

        latent_pred, action_pred_flat = self.predict_segments(
            noisy_latent=video_state["noisy"],
            cond_latent=video_state["cond"],
            noisy_action=action_state["noisy"],
            cond_action=action_state["cond"],
            text_emb=text_emb,
            latent_timesteps=video_state["timesteps"],
            latent_cond_timesteps=video_state["cond_timesteps"],
            action_timesteps=action_state["timesteps"],
            action_cond_timesteps=action_state["cond_timesteps"],
            chunk_size=chunk_size,
            window_size=window_size,
        )
        action_target = action_state["targets"]
        a_frames = action_target.shape[2]
        action_pred = (
            action_pred_flat
            .reshape(action_target.shape[0], a_frames, -1, self.spec.action_dim)
            .permute(0, 3, 1, 2)
            .unsqueeze(-1)
        )

        video_weights = self.video_schedule.weights_for_ids(
            video_state["timestep_ids"].flatten()
        ).reshape(video_state["timesteps"].shape)
        action_weights = self.action_schedule.weights_for_ids(
            action_state["timestep_ids"].flatten()
        ).reshape(action_state["timesteps"].shape)

        video_err = F.mse_loss(
            latent_pred.float(), video_state["targets"].float().detach(),
            reduction="none",
        )
        action_err = F.mse_loss(
            action_pred.float(), action_target.float().detach(),
            reduction="none",
        )
        video_loss = self.reducer(video_err, weight=video_weights)
        action_loss = self.reducer(
            action_err, weight=action_weights, valid=actions_mask
        )
        total = (
            self.spec.video_loss_weight * video_loss
            + self.spec.action_loss_weight * action_loss
        )
        return total, {
            "loss": total.detach(),
            "loss_video_flow": video_loss.detach(),
            "loss_action_flow": action_loss.detach(),
        }
