# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LingBot-VA's checkpoint rename table: diffusers ``WanTransformer3DModel`` keys to composable keys."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Mapping

from ..base import RenameRules, remap_state_dict

if TYPE_CHECKING:
    from ...spec.world import WorldModelSpec

__all__ = ["LINGBOT_VA_RENAME_RULES", "lingbot_va_to_arch"]

_BLOCK = r"^blocks\.(\d+)\."
_VIDEO_BLOCK = r"blocks.video.blocks.\1."

LINGBOT_VA_RENAME_RULES: RenameRules = (
    (_BLOCK + r"scale_shift_table$", _VIDEO_BLOCK + "modulation"),
    (_BLOCK + r"attn1\.to_(q|k|v)\.", _VIDEO_BLOCK + r"self_attn.\2."),
    (_BLOCK + r"attn1\.to_out\.0\.", _VIDEO_BLOCK + "self_attn.o."),
    (_BLOCK + r"attn1\.(norm_q|norm_k)\.", _VIDEO_BLOCK + r"self_attn.\2."),
    (_BLOCK + r"attn2\.to_q\.", _VIDEO_BLOCK + "cross_attn.q."),
    (_BLOCK + r"attn2\.norm_q\.", _VIDEO_BLOCK + "cross_attn.norm_q."),
    (_BLOCK + r"attn2\.to_(k|v)\.", _VIDEO_BLOCK + r"cross_attn.kv.text.\2."),
    (_BLOCK + r"attn2\.norm_k\.", _VIDEO_BLOCK + "cross_attn.kv.text.norm_k."),
    (_BLOCK + r"attn2\.to_out\.0\.", _VIDEO_BLOCK + "cross_attn.o."),
    # The upstream cross-attention norm is ``norm2``; the composable block names it ``norm3``.
    (_BLOCK + r"norm2\.", _VIDEO_BLOCK + "norm3."),
    (_BLOCK + r"ffn\.net\.0\.proj\.", _VIDEO_BLOCK + "ffn.0."),
    (_BLOCK + r"ffn\.net\.2\.", _VIDEO_BLOCK + "ffn.2."),
    (r"^patch_embedding_mlp\.", "blocks.video.patch_embedding."),
    (r"^action_embedder\.", "blocks.action.action_encoder."),
    (r"^condition_embedder\.text_embedder\.linear_1\.", "blocks.video.context_embedding.text.0."),
    (r"^condition_embedder\.text_embedder\.linear_2\.", "blocks.video.context_embedding.text.2."),
    (r"^condition_embedder\.time_embedder\.linear_1\.", "blocks.video.time_embedding.0."),
    (r"^condition_embedder\.time_embedder\.linear_2\.", "blocks.video.time_embedding.2."),
    (r"^condition_embedder\.time_proj\.", "blocks.video.time_projection.1."),
    (r"^condition_embedder_action\.time_embedder\.linear_1\.", "blocks.action.time_embedding.0."),
    (r"^condition_embedder_action\.time_embedder\.linear_2\.", "blocks.action.time_embedding.2."),
    (r"^condition_embedder_action\.time_proj\.", "blocks.action.time_projection.1."),
    (r"^scale_shift_table$", "blocks.video.out_modulation"),
    (r"^proj_out\.", "heads.video_flow.head."),
    (r"^action_proj_out\.", "heads.action_flow.head."),
)
"""Rules in match order. The trunk blocks, text projection and output modulation belong to the video stream."""

_UNUSED_PREFIXES = (
    # A deep copy of the video embedder whose text projection upstream never calls.
    "condition_embedder_action.text_embedder.",
    # A conv patch embedding some exports still carry next to the linear one that is used.
    "patch_embedding.",
)


def lingbot_va_to_arch(payload: Mapping[str, Any], *,
                       target_spec: WorldModelSpec | None = None,
                       drop: Iterable[str] = ()) -> dict[str, Any]:
    """Map a LingBot-VA diffusers transformer state dict onto ``WorldModel.state_dict()`` keys.

    Args:
        payload: The transformer state dict (the sharded safetensors merged).
        target_spec: Unused; part of the shared transfer signature.
        drop: Extra key prefixes to discard, forwarded to ``remap_state_dict``.

    Returns:
        A dict keyed by the composable parameter names. Upstream's text projection
        lands on the video stream, the trunk owner; the unused action copy and
        the conv patch embedding are dropped when present.
    """
    unused = tuple(prefix for prefix in _UNUSED_PREFIXES if any(key.startswith(prefix) for key in payload))
    return remap_state_dict(payload, LINGBOT_VA_RENAME_RULES, drop=(*unused, *drop))
