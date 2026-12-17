# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""InternW0-Delta's typed config: the family base plus three provider arguments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from ..families import DualStreamWanConfig

__all__ = ["InternW0DeltaConfig"]


@dataclass(frozen=True)
class InternW0DeltaConfig(DualStreamWanConfig):
    """``--model-name internw0_delta``.

    Attributes:
        condition_frames: Clean history frames prepended to the noised video
            sequence. Enters the frame count the provider hands to the geometry,
            so it cannot be a plain geometry override.
        inference_steps: Denoising steps for the action stream at eval time.
        proprio_dim: Width of the raw proprioception vector.
    """

    model_type: str = "internw0_delta"
    condition_frames: Optional[int] = None
    inference_steps: Optional[int] = None
    proprio_dim: Optional[int] = None

    def provider_kwargs(self) -> Dict[str, Any]:
        """The three provider arguments, each left out while unset.

        A ``None`` is dropped so the provider's own default stays the single
        source for that argument.
        """
        kwargs = {"condition_frames": self.condition_frames,
                  "inference_steps": self.inference_steps,
                  "proprio_dim": self.proprio_dim}
        return {name: value for name, value in kwargs.items()
                if value is not None}
