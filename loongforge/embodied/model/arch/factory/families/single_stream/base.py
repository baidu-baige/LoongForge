# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor
from typing import Any, Mapping, Tuple, Optional, Dict
from ...checkpoint import load_sharded_safetensors_remapped
from ...base import ArchModelBase, RenameRules
from .config import SingleStreamConfig
from .core import SingleStreamCore


class SingleStreamBase(ArchModelBase):
    """Trainer-facing shell for single-trunk offline-latent models."""

    core_cls: type = SingleStreamCore
    core_options: Mapping[str, Any] = {}
    tower_sources: Mapping[str, Any] = {}
    config_cls: type = SingleStreamConfig
    safetensors_rules: Optional[RenameRules] = None
    safetensors_drop: Tuple[str, ...] = ()
    safetensors_optional_drop: Tuple[str, ...] = ()

    @staticmethod
    def _sample_at_step(batch: Any, iteration: Optional[int]) -> Dict[str, Any]:
        if hasattr(batch, "as_dict"):
            sample = dict(batch.as_dict())
        elif hasattr(batch, "to_sample"):
            sample = dict(batch.to_sample())
        else:
            sample = dict(batch)
        if iteration is not None:
            given = sample.get("global_step")
            if given is not None and int(given) != int(iteration):
                raise ValueError(
                    f"batch global_step={int(given)} disagrees with trainer "
                    f"iteration={int(iteration)}"
                )
            sample["global_step"] = int(iteration)
        return sample

    @classmethod
    def from_pretrained(cls, cfg: Any) -> "SingleStreamBase":
        model = super().from_pretrained(cfg)
        ckpt = getattr(cfg, "pretrained_checkpoint_path", None)
        if ckpt:
            model.load_pretrained(ckpt)
        return model

    def load_pretrained(self, path: str, device: Any = None) -> Optional[int]:
        from pathlib import Path

        target = Path(path).expanduser()
        if target.is_dir() and self.safetensors_rules is not None:
            load_sharded_safetensors_remapped(
                self.core,
                str(target),
                self.safetensors_rules,
                drop=self.safetensors_drop,
                optional_drop=self.safetensors_optional_drop,
            )
            if device is not None:
                self.to(device)
            return None
        return super().load_pretrained(path, device=device)

    def stochastic_generators(
        self, latents: Tensor
    ) -> Tuple[Optional[torch.Generator], Optional[torch.Generator]]:
        del latents
        return None, None

    def encode_batch(self, sample: Mapping[str, Any]) -> Dict[str, Any]:
        latents = self._require(sample, "latents")
        actions = self._require(sample, "actions")
        actions_mask = self._require(sample, "actions_mask")
        text_emb = self._require(sample, "text_emb")
        if latents.ndim != 5:
            raise ValueError(
                f"single_stream expects 5-D latents [B,C,F,H,W], "
                f"got {tuple(latents.shape)}"
            )
        if actions.ndim != 5:
            raise ValueError(
                f"single_stream expects 5-D actions [B,C,F,T,1], "
                f"got {tuple(actions.shape)}"
            )
        if latents.shape[1] != self.spec.latent_channels:
            raise ValueError(
                f"latents channels {latents.shape[1]} != "
                f"spec.latent_channels {self.spec.latent_channels}"
            )
        if actions.shape[1] != self.spec.action_dim:
            raise ValueError(
                f"actions channels {actions.shape[1]} != "
                f"spec.action_dim {self.spec.action_dim}"
            )
        device = latents.device
        encoded: Dict[str, Any] = {
            "latents": latents.to(dtype=self._dtype),
            "actions": actions.to(device=device, dtype=self._dtype),
            "actions_mask": actions_mask.to(device=device, dtype=torch.bool),
            "text_emb": text_emb.to(device=device, dtype=self._dtype),
        }
        for key in ("global_step", "cpu_gen", "cuda_gen"):
            if key in sample:
                encoded[key] = sample[key]
        self._run_batch_checks(encoded)
        return encoded

    def forward(self, batch: Any, iteration: Optional[int] = None
                ) -> Tuple[Tensor, Dict[str, Any]]:
        encoded = self.encode_batch(self._sample_at_step(batch, iteration))
        cpu_gen, cuda_gen = self.stochastic_generators(encoded["latents"])
        if cpu_gen is not None:
            encoded["cpu_gen"] = cpu_gen
        if cuda_gen is not None:
            encoded["cuda_gen"] = cuda_gen
        total, metrics = self.core(encoded)
        return total, self._publish_metrics(total, metrics)
