# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VPP2's typed config: the family base plus four provider arguments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from ..families import VideoStreamFamilyConfig

__all__ = ["Vpp2Config"]


@dataclass(frozen=True)
class Vpp2Config(VideoStreamFamilyConfig):
    """``--model-name vpp2`` with a ``--config-file`` under ``composable/``.

    Stage 3 training: the video stream is frozen and the action path is trained.

    Attributes:
        video_prefix_frames: How many leading video frames the action stream
            may attend to. Shapes a visibility rule, hence a provider argument
            and not a section key. The name matches the provider signature
            because ``provider_kwargs()`` forwards field names verbatim.
        inference_steps: Denoising steps for the action stream at eval time.
        proprio_dim: Width of the raw proprioception vector, i.e. the input
            width of the token encoder whose output is appended to the text
            slot. Unrelated to any stream width.
        action_only_first_frame_fast_path: Zero the video stream's target
            instead of VAE-encoding it; selects the video stream's batch
            source.
    """

    model_type: str = "vpp2_composable"
    video_prefix_frames: Optional[int] = None
    inference_steps: Optional[int] = None
    proprio_dim: Optional[int] = None
    action_only_first_frame_fast_path: bool = True
    video_checkpoint_path: Optional[str] = None
    action_dit_pretrained_path: Optional[str] = None
    projection_init_checkpoint: Optional[str] = None

    def provider_kwargs(self) -> Dict[str, Any]:
        """The four provider arguments; checkpoint fields stay out.

        An unset (``None``) argument is left out so the provider's own default
        stays the single source for it.
        """
        kwargs = {"video_prefix_frames": self.video_prefix_frames,
                  "inference_steps": self.inference_steps,
                  "proprio_dim": self.proprio_dim,
                  "action_only_first_frame_fast_path": self.action_only_first_frame_fast_path}
        return {name: value for name, value in kwargs.items()
                if value is not None}

    def split_checkpoint_paths(self) -> Dict[str, Optional[str]]:
        """Per-stream warm-start files, keyed like ``Vpp2ArchModel.split_sources``."""
        return {"video": self.video_checkpoint_path,
                "action": self.action_dit_pretrained_path}

    def preserved_checkpoint(self) -> Optional[str]:
        """The file holding the projection tensors no split file carries."""
        return self.projection_init_checkpoint
