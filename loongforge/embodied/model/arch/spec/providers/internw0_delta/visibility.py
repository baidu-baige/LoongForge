# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Static delta layout and phase visibility for InternW0-Delta."""

from dataclasses import replace

import torch

from ....geometry import GeometrySpec
from ....layout import TokenLayout
from ....visibility.combine import Visibility
from ....visibility.phases import CONDITION, REAL_VIDEO, Phase
from ....visibility.rules import frame_causal, label_edge, same_stream


def delta_token_slice(geometry: GeometrySpec) -> slice:
    """Return the static one-frame query range after the real video range."""
    start = geometry.padded_seq_len
    return slice(start, start + geometry.tokens_per_frame)


def build_internw0_delta_layout(base: TokenLayout, geometry: GeometrySpec) -> TokenLayout:
    """Extend the video range with a labelled query map, then pack action."""
    video, action = base.segments
    count = geometry.tokens_per_frame
    query = delta_token_slice(geometry)
    spatial = slice(video.start, video.start + count)
    labels = {}
    for name, values in base.labels.items():
        query_values = values[spatial]
        if name == "phase":
            query_values = torch.full_like(query_values, Phase.DELTA)
        elif name == "frame":
            # Only real latent frames participate in frame-axis broadcasts.
            query_values = torch.full_like(query_values, -1)
        labels[name] = torch.cat((values[:video.stop], query_values, values[video.stop:]))
    return TokenLayout(segments=(
        replace(video, stop=query.stop),
        replace(action, start=query.stop, stop=action.stop + count),
    ), labels=labels)


def internw0_delta_visibility() -> dict[str, Visibility]:
    """Compose the community frame-attention rules from phase labels.

    Clean video is frame-causal. Future video reads all real video. Delta
    queries read recent, current, and delta tokens. Action queries read all
    clean video, delta tokens, and the action stream.
    """
    return {
        "video": ((label_edge("phase", CONDITION, CONDITION) & frame_causal())
                  | label_edge("phase", REAL_VIDEO, (Phase.FUTURE,))
                  | label_edge("phase", (Phase.RECENT, Phase.CURRENT, Phase.DELTA),
                               (Phase.DELTA,))),
        "action": (same_stream()
                   | label_edge("phase", CONDITION + (Phase.DELTA,), (Phase.ACTION,))),
    }
