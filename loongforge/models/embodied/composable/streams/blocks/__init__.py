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
from .gemma import (
    GemmaRMSNorm,
    GemmaSwiGLU,
    GemmaVlmStream,
    SiglipVisionTower,
    gated_residual,
    sin_first_sinusoidal_embedding,
)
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
from .wan_clip import WanClipEncoderComponent
from .wan_vae import WanVaeEncoder
from .wan_streams import (
    ActionStream,
    WanDiTStream,
    WanVideoStream,
    build_context_projector,
    pack_cross_kv,
)

__all__ = [
    "ActionStream", "FP32LayerNorm", "GemmaRMSNorm", "GemmaSwiGLU",
    "GemmaVlmStream", "QwenVLEncoder", "QwenVLEncoderConfig",
    "RMSNorm", "SelfAttentionIO", "SiglipVisionTower", "SlottedCrossAttention",
    "WanClipEncoderComponent", "WanDiTBlock", "WanDiTStream", "WanVaeEncoder",
    "WanVideoStream", "assemble_freqs_3d", "build_context_projector",
    "gated_residual", "modulate", "pack_cross_kv", "rope_apply",
    "rope_freqs_1d", "rope_freqs_3d", "sin_first_sinusoidal_embedding",
    "sinusoidal_embedding",
]
