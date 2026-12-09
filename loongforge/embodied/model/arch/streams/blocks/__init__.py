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

from .qwen_vl_encoder import QwenVLEncoder, QwenVLEncoderConfig, build_qwen_vl_encoder
from .wan_clip import WanClipEncoderComponent, bind_wan_clip_contract
from .wan_dit import (
    FP32LayerNorm,
    RMSNorm,
    SelfAttentionIO,
    SlottedCrossAttention,
    WanDiTBlock,
    assemble_freqs_3d,
    modulate,
    rope_apply,
    rope_freqs_1d,
    rope_freqs_3d,
    sinusoidal_embedding,
)
from .wan_encoders import build_wan_clip, build_wan_vae
from .wan_streams import (
    ActionStream,
    WanDeltaVideoStream,
    WanDiTStream,
    WanVideoStream,
    build_context_projector,
    pack_cross_kv,
)

__all__ = [
    "ActionStream", "FP32LayerNorm", "QwenVLEncoder", "QwenVLEncoderConfig",
    "RMSNorm", "SelfAttentionIO", "SlottedCrossAttention",
    "WanClipEncoderComponent", "WanDeltaVideoStream", "WanDiTBlock",
    "WanDiTStream", "WanVideoStream", "assemble_freqs_3d",
    "bind_wan_clip_contract", "build_context_projector",
    "build_qwen_vl_encoder", "build_wan_clip", "build_wan_vae", "modulate",
    "pack_cross_kv", "rope_apply", "rope_freqs_1d", "rope_freqs_3d",
    "sinusoidal_embedding",
]
