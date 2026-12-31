# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Typed model configuration for the VLM-as-a-stream Pi05 recipe."""

from dataclasses import dataclass

from ..families.vlm_stream import VlmStreamFamilyConfig

__all__ = ["Pi05ArchConfig"]


@dataclass(frozen=True)
class Pi05ArchConfig(VlmStreamFamilyConfig):
    """Task dimensions and static multimodal input sizes for Pi05 training."""

    model_type: str = "pi05_composable"
    action_dim: int = 7
    max_token_len: int = 200
    num_images: int = 2

    @property
    def max_action_dim(self) -> int:
        """The padded input/output width is owned by geometry."""
        return self.build_spec().geometry.action_dim

    def provider_kwargs(self) -> dict[str, int]:
        """Forward model scalars; runtime and checkpoint settings stay outside the provider."""
        return {
            "action_dim": self.action_dim,
            "max_token_len": self.max_token_len,
            "num_images": self.num_images,
        }
