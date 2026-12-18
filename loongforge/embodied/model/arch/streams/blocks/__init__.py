# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Algorithm implementations for the L2 stream modules (Lane B).

Division of labour inside this directory: ``spec.py`` / ``state.py`` define
shapes and protocols, ``engine.py`` defines the call order, and this package
defines how a single layer is actually computed.

Stream implementations here are ``nn.Module`` subclasses and own all parameters
(INV-3: the engine holds no parameters). This is a subpackage rather than a
single file because the WAN family and later non-WAN topologies share the
``StreamModule`` protocol but not the operators; keeping both operator sets
in one file would make them reference each other.
"""

from __future__ import annotations

from .qwen_vl_encoder import QwenVLEncoder, QwenVLEncoderConfig
from .wan_dit import (
    FP32LayerNorm,
    RMSNorm,
    SelfAttentionIO,
    SlottedCrossAttention,
    WanDiTBlock,
    WanSharedTrunk,
    assemble_freqs_3d,
    modulate,
    rope_apply,
    rope_freqs_1d,
    rope_freqs_3d,
    rope_freqs_from_positions,
    sinusoidal_embedding,
)
from .wan_clip import WanClipEncoderComponent
from .wan_vae import WanVaeEncoder
from .wan_streams import (
    ActionStream,
    WanDeltaVideoStream,
    WanDiTStream,
    WanTrunkActionEntry,
    WanTrunkVideoEntry,
    WanVideoStream,
    build_context_projector,
    pack_cross_kv,
)

__all__ = [
    "ActionStream", "FP32LayerNorm", "QwenVLEncoder", "QwenVLEncoderConfig",
    "RMSNorm", "SelfAttentionIO", "SlottedCrossAttention", "WanClipEncoderComponent",
    "WanDeltaVideoStream", "WanDiTBlock", "WanDiTStream", "WanSharedTrunk",
    "WanTrunkActionEntry", "WanTrunkVideoEntry", "WanVaeEncoder",
    "WanVideoStream", "assemble_freqs_3d", "build_context_projector",
    "modulate", "pack_cross_kv", "rope_apply", "rope_freqs_1d",
    "rope_freqs_3d", "rope_freqs_from_positions", "sinusoidal_embedding",
]
