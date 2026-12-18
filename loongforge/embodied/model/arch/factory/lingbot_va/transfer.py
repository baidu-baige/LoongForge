# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LingBot-VA's checkpoint rename table and sharded safetensors reader.

The released checkpoints are Diffusers ``WanTransformer3DModel`` directories
(``transformer/diffusion_pytorch_model-*.safetensors`` plus an index). Their
keys land in the three arch namespaces: the shared layers, text projector and
output modulation in ``trunks.0.*``, each modality's entry and timestep
embedding in ``blocks.<stream>.*``, and the two output projections in
``heads.*``.

Two names swap meaning on the way: Diffusers' ``norm2`` is the affine norm in
front of cross-attention, which ``WanDiTBlock`` calls ``norm3``, and the
per-block ``scale_shift_table`` is ``WanDiTBlock.modulation``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from ..base import RenameRules, remap_state_dict

if TYPE_CHECKING:
    from ...spec.world import WorldModelSpec

__all__ = ["LINGBOT_VA_DROP", "LINGBOT_VA_RENAME_RULES", "lingbot_va_to_arch",
           "read_lingbot_va_checkpoint"]

_BLOCK = r"^blocks\.(\d+)\."
_TRUNK = r"trunks.0.blocks.\1."

LINGBOT_VA_RENAME_RULES: RenameRules = (
    (_BLOCK + r"attn1\.to_q\.", _TRUNK + "self_attn.q."),
    (_BLOCK + r"attn1\.to_k\.", _TRUNK + "self_attn.k."),
    (_BLOCK + r"attn1\.to_v\.", _TRUNK + "self_attn.v."),
    (_BLOCK + r"attn1\.to_out\.0\.", _TRUNK + "self_attn.o."),
    (_BLOCK + r"attn1\.norm_(q|k)\.", _TRUNK + r"self_attn.norm_\2."),
    (_BLOCK + r"attn2\.to_q\.", _TRUNK + "cross_attn.q."),
    (_BLOCK + r"attn2\.to_out\.0\.", _TRUNK + "cross_attn.o."),
    (_BLOCK + r"attn2\.norm_q\.", _TRUNK + "cross_attn.norm_q."),
    (_BLOCK + r"attn2\.to_(k|v)\.", _TRUNK + r"cross_attn.kv.text.\2."),
    (_BLOCK + r"attn2\.norm_k\.", _TRUNK + "cross_attn.kv.text.norm_k."),
    (_BLOCK + r"norm2\.", _TRUNK + "norm3."),
    (_BLOCK + r"ffn\.net\.0\.proj\.", _TRUNK + "ffn.0."),
    (_BLOCK + r"ffn\.net\.2\.", _TRUNK + "ffn.2."),
    (_BLOCK + r"scale_shift_table$", _TRUNK + "modulation"),
    (r"^condition_embedder\.text_embedder\.linear_1\.", "trunks.0.context_embedding.text.0."),
    (r"^condition_embedder\.text_embedder\.linear_2\.", "trunks.0.context_embedding.text.2."),
    (r"^condition_embedder\.time_embedder\.linear_1\.", "blocks.video.time_embedding.0."),
    (r"^condition_embedder\.time_embedder\.linear_2\.", "blocks.video.time_embedding.2."),
    (r"^condition_embedder\.time_proj\.", "blocks.video.time_projection.1."),
    (r"^condition_embedder_action\.time_embedder\.linear_1\.", "blocks.action.time_embedding.0."),
    (r"^condition_embedder_action\.time_embedder\.linear_2\.", "blocks.action.time_embedding.2."),
    (r"^condition_embedder_action\.time_proj\.", "blocks.action.time_projection.1."),
    (r"^patch_embedding_mlp\.", "blocks.video.patch_embedding."),
    (r"^action_embedder\.", "blocks.action.action_encoder."),
    (r"^scale_shift_table$", "trunks.0.output_modulation"),
    (r"^proj_out\.", "heads.video_flow.head."),
    (r"^action_proj_out\.", "heads.action_flow.head."),
)
"""Diffusers key to ``WorldModel.state_dict()`` key, first match wins."""

LINGBOT_VA_DROP: tuple[str, ...] = (
    # The Conv3d patchify the reference builds but never calls; it embeds
    # patches through ``patch_embedding_mlp``.
    "patch_embedding.",
    # A deepcopy of the shared text projector; the reference projects text
    # once, through ``condition_embedder``.
    "condition_embedder_action.text_embedder.",
)
"""Checkpoint prefixes the reference never runs."""


def lingbot_va_to_arch(payload: Mapping[str, Any], *,
                       target_spec: WorldModelSpec | None = None,
                       drop: Iterable[str] = LINGBOT_VA_DROP) -> dict[str, Any]:
    """Map a Diffusers LingBot-VA state dict onto ``WorldModel.state_dict()`` keys.

    Args:
        payload: The flat Diffusers state dict.
        target_spec: Unused; part of the ``TransferFn`` signature.
        drop: Prefixes to discard; each must match at least one key.

    Returns:
        A dict keyed by the arch parameter names.
    """
    del target_spec
    return remap_state_dict(payload, LINGBOT_VA_RENAME_RULES, drop=drop)


def read_lingbot_va_checkpoint(path: str | Path) -> dict[str, Any]:
    """Read a sharded Diffusers transformer checkpoint into one state dict.

    Args:
        path: The model directory (holding ``transformer/``) or the
            ``transformer/`` directory itself.

    Returns:
        Every tensor of the index's ``weight_map``, on CPU.

    Raises:
        FileNotFoundError: The directory holds no single safetensors index.
    """
    from safetensors.torch import load_file

    root = Path(path).expanduser()
    directory = root / "transformer" if (root / "transformer").is_dir() else root
    indexes = sorted(directory.glob("*.safetensors.index.json"))
    if len(indexes) != 1:
        raise FileNotFoundError(f"expected one *.safetensors.index.json in {directory}, found {len(indexes)}")
    weight_map = json.loads(indexes[0].read_text(encoding="utf-8"))["weight_map"]
    state: dict[str, Any] = {}
    for shard in sorted(set(weight_map.values())):
        state.update(load_file(str(directory / shard), device="cpu"))
    missing = sorted(set(weight_map) - set(state))
    if missing:
        raise KeyError(f"{len(missing)} indexed tensors are absent from the shards, first 5: {missing[:5]}")
    return state
