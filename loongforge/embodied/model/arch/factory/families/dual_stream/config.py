# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared ``model:`` config section for the ``dual_stream_wan`` family."""

from __future__ import annotations

from dataclasses import dataclass

from ...base import ArchModelConfig


@dataclass(frozen=True)
class DualStreamWanConfig(ArchModelConfig):
    """Shared ``model:`` section for the ``dual_stream_wan`` family.

    Attributes:
        model_id: Repo or directory holding the VAE and CLIP image encoder.
            The streams are built from the spec, so this is the *tower* stack
            only; fine-tuned DiT weights arrive via ``--pretrained-checkpoint``.
        compile_vae_encode: Wrap the VAE encode call in ``torch.compile``.
    """

    model_id: str = "Wan-AI/Wan2.1-I2V-14B-480P"
    compile_vae_encode: bool = False
