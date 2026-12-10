# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint rename table for LingBot-VA (``WanTransformer3DModel`` -> arch).

Key structural mappings from Diffusers-layout ``WanTransformer3DModel`` to
``SingleStreamCore`` (``trunk.*`` + ``heads.{video_flow,action_flow}.*``):

* ``norm2`` <-> ``norm3`` swap: legacy ``norm2`` is the affine cross-attention
  LayerNorm, which ``WanDiTBlock`` names ``norm3``;
* ``attn1`` -> ``self_attn``, ``attn2`` -> ``cross_attn`` (single ``text`` slot),
  ``to_out.0`` -> ``o``;
* ``ffn.net.0.proj`` -> ``ffn.0``, ``ffn.net.2`` -> ``ffn.2``;
* top-level ``scale_shift_table`` -> ``trunk.output_modulation`` (shared across
  both modalities); per-block ``scale_shift_table`` -> ``trunk.blocks.{i}.modulation``;
* ``condition_embedder_action.text_embedder.*`` (dead copy from ``deepcopy`` in
  ``wan_model.py:856``) and optional ``patch_embedding.*`` (upstream redundant
  Conv3d key ignored by ``lingbot_va/checkpoint.py:14``) are explicitly dropped.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

from ..base import RenameRules, remap_state_dict

__all__ = [
    "LINGBOT_VA_DROP",
    "LINGBOT_VA_OPTIONAL_DROP",
    "LINGBOT_VA_RENAME_RULES",
    "lingbot_va_to_arch",
]

LINGBOT_VA_DROP: Tuple[str, ...] = (
    "condition_embedder_action.text_embedder.",
)

LINGBOT_VA_OPTIONAL_DROP: Tuple[str, ...] = (
    "patch_embedding.",
)

LINGBOT_VA_RENAME_RULES: RenameRules = (
    # Output heads.
    (r"^proj_out\.", r"heads.video_flow."),
    (r"^action_proj_out\.", r"heads.action_flow."),
    # Top-level shared output modulation and input embedders.
    (r"^scale_shift_table$", r"trunk.output_modulation"),
    (r"^patch_embedding_mlp\.", r"trunk.patch_embedding_mlp."),
    (r"^action_embedder\.", r"trunk.action_embedder."),
    (r"^condition_embedder\.", r"trunk.condition_embedder."),
    (r"^condition_embedder_action\.", r"trunk.condition_embedder_action."),
    # Per-block norms: legacy norm2 (cross-attn affine) -> WanDiTBlock norm3.
    (r"^blocks\.(\d+)\.norm2\.", r"trunk.blocks.\1.norm3."),
    (r"^blocks\.(\d+)\.norm1\.", r"trunk.blocks.\1.norm1."),
    (r"^blocks\.(\d+)\.norm3\.", r"trunk.blocks.\1.norm2."),
    # Per-block self-attention (attn1 -> self_attn).
    (r"^blocks\.(\d+)\.attn1\.to_q\.", r"trunk.blocks.\1.self_attn.q."),
    (r"^blocks\.(\d+)\.attn1\.to_k\.", r"trunk.blocks.\1.self_attn.k."),
    (r"^blocks\.(\d+)\.attn1\.to_v\.", r"trunk.blocks.\1.self_attn.v."),
    (r"^blocks\.(\d+)\.attn1\.to_out\.0\.", r"trunk.blocks.\1.self_attn.o."),
    (r"^blocks\.(\d+)\.attn1\.norm_q\.", r"trunk.blocks.\1.self_attn.norm_q."),
    (r"^blocks\.(\d+)\.attn1\.norm_k\.", r"trunk.blocks.\1.self_attn.norm_k."),
    # Per-block cross-attention (attn2 -> cross_attn, single "text" slot).
    (r"^blocks\.(\d+)\.attn2\.to_q\.", r"trunk.blocks.\1.cross_attn.q."),
    (r"^blocks\.(\d+)\.attn2\.to_out\.0\.", r"trunk.blocks.\1.cross_attn.o."),
    (r"^blocks\.(\d+)\.attn2\.norm_q\.", r"trunk.blocks.\1.cross_attn.norm_q."),
    (r"^blocks\.(\d+)\.attn2\.to_k\.", r"trunk.blocks.\1.cross_attn.kv.text.k."),
    (r"^blocks\.(\d+)\.attn2\.to_v\.", r"trunk.blocks.\1.cross_attn.kv.text.v."),
    (r"^blocks\.(\d+)\.attn2\.norm_k\.", r"trunk.blocks.\1.cross_attn.kv.text.norm_k."),
    # Per-block FFN (Diffusers FeedForward -> nn.Sequential) and modulation.
    (r"^blocks\.(\d+)\.ffn\.net\.0\.proj\.", r"trunk.blocks.\1.ffn.0."),
    (r"^blocks\.(\d+)\.ffn\.net\.2\.", r"trunk.blocks.\1.ffn.2."),
    (r"^blocks\.(\d+)\.scale_shift_table$", r"trunk.blocks.\1.modulation"),
)


def lingbot_va_to_arch(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Remap a ``WanTransformer3DModel`` state dict onto ``SingleStreamCore``."""
    state = payload.get("state_dict", payload) if isinstance(payload, Mapping) else payload
    # TE RMSNorm's ``_extra_state`` suffix has no counterpart in the pure-PyTorch
    # ``arch.streams.blocks.wan_dit.RMSNorm`` used by ``SingleStreamCore``.
    # Drop those keys up front so they never reach the rename rules.
    state = {k: v for k, v in state.items() if not k.endswith("._extra_state")}
    active_optional = tuple(
        prefix for prefix in LINGBOT_VA_OPTIONAL_DROP
        if any(key.startswith(prefix) for key in state)
    )
    active_drop = tuple(
        prefix for prefix in LINGBOT_VA_DROP
        if any(key.startswith(prefix) for key in state)
    )
    return remap_state_dict(
        state,
        LINGBOT_VA_RENAME_RULES,
        drop=active_drop + active_optional,
    )
