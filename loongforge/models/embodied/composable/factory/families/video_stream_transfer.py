# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint rename rules shared by every member of the video-stream family.

All three family members save through ``{"mot": <mot>.state_dict()}``, so the
source namespace is ``mixtures.<stream>.`` for every one of them and only the
extra branches (VPP2's CLIP, InternW0-Delta's future-delta head) differ. Each
model's ``transfer.py`` prepends its own rules to ``VIDEO_STREAM_RENAME_RULES``.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping

from ..base import RenameRules

__all__ = ["CATCH_ALL", "HEAD_RULES", "PROPRIO_PAYLOAD_KEY", "TEXT_RULES",
           "VIDEO_STREAM_RENAME_RULES", "attach_proprio"]

# The source namespace is ``mixtures.<stream>.`` for all three family members:
# saving goes through ``{"mot": <mot>.state_dict()}`` (``vpp2.py:1799``,
# ``fastwam/mot/fastwam.py:1169``,
# ``InternW0-Delta wam/training/checkpoint.py:11``), and every ``MoT`` has
# exactly one submodule, ``self.mixtures = nn.ModuleDict`` (``mot.py:28``,
# ``fastwam/mot/model.py:74``, ``mixture_of_transformers.py:90``), keyed
# ``"video"`` / ``"action"``.
# Inside ``VPP2``, ``video_expert`` / ``mot`` / ``dit`` are **three
# registrations of the same objects** (``vpp2.py:104-107``), so one tensor has
# three keys in ``VPP2.state_dict()`` -- we match the prefix that is on disk,
# not the in-memory aliases.
#
# One fact runs through the whole table: weights live in exactly three
# namespaces (``mot_spec_dataflow.svg``) -- L2's ``blocks.<stream>.*`` and
# ``condition_encoders.<condition>.*``, plus L4's ``heads.<head>.*``. So the
# legacy habit of growing the head inside the expert (``WanVideoDiT.head``) is
# a **cross-layer move** here, not a prefix rename: it is the only class of
# rule in this table that changes the tree shape, which is why it comes first.
HEAD_RULES: RenameRules = (
    # Cross-layer move: legacy grows the output head inside the expert
    # (``WanVideoDiT.head`` / ``ActionDiT.head``), while in the new
    # architecture the head is a standalone L4 object.
    # Must precede the catch-all, or it would be treated as an in-stream
    # parameter.
    # The video head's inner Linear is also named head, so the source key
    # literally reads ``head.head.weight``.
    (r"^mixtures\.video\.head\.head\.", "heads.video_flow.head."),
    (r"^mixtures\.video\.head\.modulation$", "heads.video_flow.modulation"),
    # The action head is a bare ``nn.Linear`` (``action_dit.py:150``,
    # ``fastwam/action/dit.py:132``, ``InternW0-Delta action_dit.py:128``), so
    # it has no modulation and no inner head. The ``ActionHead`` sitting next
    # to it in all three repos is dead code.
    (r"^mixtures\.action\.head\.", "heads.action_flow.head."),
)

TEXT_RULES: RenameRules = (
    # Condition projectors are filed by **slot name**: legacy gave each
    # condition its own name (``img_emb`` / ``text_embedding``), while the new
    # architecture unifies them under ``context_embedding.<slot>``, where the
    # slot is ``ConditionSpec.name``.
    (r"^mixtures\.(video|action)\.text_embedding\.",
     r"blocks.\1.context_embedding.text."),
    # The cross-attention KV side is grouped by slot name too.
    (r"^mixtures\.(video|action)\.blocks\.(\d+)\.cross_attn\.(k|v|norm_k)\.",
     r"blocks.\1.blocks.\2.cross_attn.kv.text.\3."),
)

CATCH_ALL: RenameRules = (
    # Everything else only swaps the top-level prefix: the submodule names
    # ``self_attn.{q,k,v,o,norm_q,norm_k}`` / ``norm3`` / ``ffn.{0,2}`` /
    # ``modulation`` / ``time_embedding.{0,2}`` / ``time_projection.1`` /
    # ``patch_embedding`` / ``action_encoder`` are **deliberately** kept
    # byte-identical to legacy in the L2 implementation, so this single rule
    # covers the vast majority of the tensors.
    (r"^mixtures\.(video|action)\.", r"blocks.\1."),
)

VIDEO_STREAM_RENAME_RULES: RenameRules = (
    HEAD_RULES + TEXT_RULES + CATCH_ALL)
"""The rules every member of the ``video_stream`` family shares.

This is the **whole** table for fastwam: its video expert asserts
``has_image_input is False`` and ``require_clip_embedding is False``
(``fastwam/wan/dit.py:567-568``), so there is no CLIP branch to rename, and
its cross-attention KV is the plain ``k`` / ``v`` / ``norm_k``. The
``img_emb`` / ``k_img`` names exist in that repo only inside the Diffusers
importer (``fastwam/utils/state_dict.py:89-118``) and never reach a saved
checkpoint. VPP2 and InternW0-Delta each prepend their own rules.
"""

PROPRIO_PAYLOAD_KEY = "proprio_encoder"
"""The proprio encoder's key in legacy ckpts, **a sibling of** ``"mot"``.

Written at ``vpp2.py:1800-1801``, read at ``:1841-1842``; the same sibling
appears in fastwam (``mot/fastwam.py:1174``) and in InternW0-Delta
(``wam/training/checkpoint.py:15-16``). It is not inside the ``mot`` subtree
because the legacy ``nn.Linear`` hangs off the top-level model rather than off
any single expert -- its output is concatenated into the context shared by
both streams, so assigning it to either stream would be wrong.

The new architecture states this plainly as the third parameter namespace,
``condition_encoders.<condition>.*``, so this top-level key lands exactly on
``condition_encoders.proprio.{weight,bias}`` (``TokenEncoder`` subclasses
``nn.Linear`` instead of wrapping one precisely so those two keys match
literally).
"""


def attach_proprio(
    out: Dict[str, Any],
    payload: Mapping[str, Any],
    *,
    payload_key: str = PROPRIO_PAYLOAD_KEY,
    condition: str = "proprio",
    fold_type_embedding: bool = True,
) -> None:
    """Move a sibling proprio encoder payload into ``condition_encoders.<condition>``.

    FastWAM and VPP2 use a plain linear encoder and fold any source
    ``type_embedding`` into ``bias`` (``fold_type_embedding=True``). Recipes
    using ``TypedTokenEncoder`` pass ``fold_type_embedding=False`` to keep
    ``bias`` and ``type_embedding`` separate.

    Args:
        out: Remapped state dict, modified in place.
        payload: The full checkpoint; a bare ``mot`` subtree carries no
            proprio encoder and leaves ``out`` untouched.
        payload_key: Top-level payload key holding the encoder state dict.
        condition: Target condition name under ``condition_encoders``.
        fold_type_embedding: Fold ``type_embedding`` into ``bias`` when present.
    """
    encoder = payload.get(payload_key)
    if encoder is None:
        return
    extra = encoder.get("type_embedding") if fold_type_embedding else None
    for name, value in encoder.items():
        if fold_type_embedding and name == "type_embedding":
            continue
        if fold_type_embedding and name == "bias" and extra is not None:
            value = value + extra
        out[f"condition_encoders.{condition}.{name}"] = value
