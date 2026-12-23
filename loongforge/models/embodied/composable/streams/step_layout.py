# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Per-step layouts (``WorldModelSpec.step_layout``): packings drawn anew every training step."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, ClassVar

import torch
from torch import Tensor

from ..geometry.layout import SegmentRange, TokenLayout
from ..geometry.phases import Phase
from ..spec.pairs import pairs
from ..visibility.mask import AttentionPlan

if TYPE_CHECKING:
    from ..spec.world import WorldModelSpec
    from ..visibility.combine import Visibility

__all__ = ["ChunkWindowLayout"]


@dataclass(frozen=True)
class ChunkWindowLayout:
    """Pack a video and an action stream, each next to a condition copy, with a chunk and window drawn per step.

    One step packs every sample into one sequence, in four blocks plus padding:
    ``[video noisy | video condition | action noisy | action condition | pad]``.
    The first two form the ``video`` segment, the rest the ``action``
    segment, so the trunk padding stays with the last trunk member. A chunk
    size and an attention window are drawn on the host generator every step,
    in that order (LingBot-VA's draw order).

    Attributes:
        visibility: Visibility of a step for a drawn window, over the
            ``sample_id``, ``frame`` and ``noise`` labels.
        video: Name of the video stream; its raw tensor is ``[B, C, F, H, W]``.
        action: Name of the action stream; its raw tensor is ``[B, C, F, T, 1]``.
        phases: ``phase`` label of each block, in packing order: video noisy,
            video condition, action noisy, action condition.
        chunk_size: Largest chunk drawn; the draw is ``randint(1, chunk_size + 1)``.
        window_size: Largest window drawn; the draw is ``randint(min_window, window_size + 1)``.
        min_window: Smallest window drawn.
        pad_multiple: The packed sequence is padded to a multiple of this.
        patch: Video patch size ``(t, h, w)``.
    """

    NOISY: ClassVar[int] = 0
    """``noise`` label of the noised copies."""
    CLEAN: ClassVar[int] = 1
    """``noise`` label of the condition copies."""

    visibility: Callable[[int], Visibility]
    video: str
    action: str
    phases: tuple[Phase, Phase, Phase, Phase]
    chunk_size: int = 4
    window_size: int = 64
    min_window: int = 4
    pad_multiple: int = 128
    patch: tuple[int, int, int] = (1, 2, 2)

    def __post_init__(self) -> None:
        if self.chunk_size < 1 or not 1 <= self.min_window <= self.window_size or self.pad_multiple < 1:
            raise ValueError(f"ChunkWindowLayout needs chunk_size >= 1 and 1 <= min_window <= window_size, got {self}")
        if len(self.phases) != 4:
            raise ValueError(f"ChunkWindowLayout needs one phase per block (4), got {self.phases}")

    def __call__(self, spec: WorldModelSpec, raw: Mapping[str, Tensor]
                 ) -> tuple[TokenLayout, tuple[AttentionPlan, ...]]:
        chunk = int(torch.randint(1, self.chunk_size + 1, (1,)).item())
        window = int(torch.randint(self.min_window, self.window_size + 1, (1,)).item())
        video, action = raw[self.video], raw[self.action]
        layout, structural = _step_plan(self, tuple(video.shape), tuple(action.shape), chunk, window, video.device)
        return layout, (AttentionPlan(structural=structural, layout=layout),)

    def build(self, video_shape: tuple[int, ...], action_shape: tuple[int, ...], *, chunk: int) -> TokenLayout:
        """The layout of raw video ``[B, C, F, H, W]`` and action ``[B, C, F, T, 1]`` tensors.

        Labels: ``sample_id``, ``frame`` (``2 * (frame // chunk)``, plus one
        for action), ``noise`` (0 noisy, 1 condition) and ``phase``; padding
        carries -1 on every label.
        """
        batch, _, frames, height, width = video_shape
        p_t, p_h, p_w = self.patch
        video_frames = torch.arange(frames // p_t).repeat_interleave((height // p_h) * (width // p_w))
        action_frames = torch.arange(action_shape[2]).repeat_interleave(action_shape[3] * action_shape[4])
        video_frame = (video_frames // chunk * 2).repeat(batch)
        action_frame = (action_frames // chunk * 2 + 1).repeat(batch)
        video_sample = torch.arange(batch).repeat_interleave(video_frames.numel())
        action_sample = torch.arange(batch).repeat_interleave(action_frames.numel())
        video_noisy, video_clean, action_noisy, action_clean = self.phases
        blocks = (
            (video_sample, video_frame, self.NOISY, video_noisy),
            (video_sample, video_frame, self.CLEAN, video_clean),
            (action_sample, action_frame, self.NOISY, action_noisy),
            (action_sample, action_frame, self.CLEAN, action_clean),
        )
        total = sum(block[0].numel() for block in blocks)
        pad = (-total) % self.pad_multiple
        filler = torch.full((pad,), -1, dtype=torch.long)

        def label(parts: list[Tensor]) -> Tensor:
            return torch.cat([*parts, filler])

        labels = {
            "sample_id": label([sample for sample, _, _, _ in blocks]),
            "frame": label([frame for _, frame, _, _ in blocks]),
            "noise": label([torch.full_like(frame, noise) for _, frame, noise, _ in blocks]),
            "phase": label([torch.full_like(frame, int(phase)) for _, frame, _, phase in blocks]),
        }
        video_tokens = 2 * video_sample.numel()
        segments = (SegmentRange(self.video, 0, video_tokens), SegmentRange(self.action, video_tokens, total + pad))
        return TokenLayout(segments=segments, labels=pairs(labels))


@lru_cache(maxsize=16)
def _step_plan(layout_spec: ChunkWindowLayout, video_shape: tuple[int, ...], action_shape: tuple[int, ...],
               chunk: int, window: int, device: torch.device) -> tuple[TokenLayout, Tensor]:
    """Host layout and on-device structural mask of one step shape; cached across steps."""
    with torch.device("cpu"):
        layout = layout_spec.build(video_shape, action_shape, chunk=chunk)
    on_device = TokenLayout(segments=layout.segments,
                            labels=tuple((key, value.to(device)) for key, value in layout.labels))
    return layout, layout_spec.visibility(window).evaluate(on_device)
