# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Strict ordered checkpoint mapping from the repository's legacy Pi05."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch

from ..base import RenameRules, remap_state_dict

if TYPE_CHECKING:
    from ...spec.arch import ArchSpec

__all__ = ["PI05_RENAME_RULES", "pi05_to_arch"]

PI05_RENAME_RULES: RenameRules = (
    (r"^paligemma_with_expert\.paligemma\.model\.language_model\.layers\.(\d+)\.", r"blocks.vlm.blocks.\1."),
    (r"^paligemma_with_expert\.paligemma\.model\.language_model\.", "blocks.vlm."),
    (r"^paligemma_with_expert\.paligemma\.model\.(vision_tower|multi_modal_projector)\.", r"blocks.vlm.\1."),
    (r"^paligemma_with_expert\.gemma_expert\.model\.layers\.(\d+)\.", r"blocks.action.blocks.\1."),
    (r"^paligemma_with_expert\.gemma_expert\.model\.", "blocks.action."),
    (r"^(?:action_)?time_mlp_(in|out)\.", r"blocks.action.time_mlp_\1."),
    (r"^action_in_proj\.", "blocks.action.action_in_proj."),
    (r"^action_out_proj\.", "heads.action_flow.head."),
)

_EMBED = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
_LM_HEAD = "paligemma_with_expert.paligemma.lm_head.weight"


def pi05_to_arch(payload: Mapping[str, Any], *,
                 target_spec: ArchSpec | None = None) -> dict[str, Any]:
    """Normalize policy aliases, declare legacy-only drops, then apply the rename table.

    Conflicting aliases and all unmatched keys fail rather than silently discarding weights.
    The optional tied LM head is consumed as the embedding when safetensors omits that alias.
    """
    tree = payload.get("state_dict", payload)
    normalized: dict[str, Any] = {}
    for key, value in tree.items():
        name = key
        for prefix in ("model.architecture.pi05_model.", "architecture.pi05_model.", "model.", "pi05."):
            if name.startswith(prefix):
                name = name.removeprefix(prefix)
                break
        if name in normalized:
            if not torch.equal(normalized[name], value):
                raise ValueError(f"conflicting Pi05 checkpoint aliases for {name!r}")
            continue
        normalized[name] = value
    if _LM_HEAD in normalized and _EMBED not in normalized:
        normalized[_EMBED] = normalized.pop(_LM_HEAD)
    unused = {"state_proj.weight", "state_proj.bias", "paligemma_with_expert.gemma_expert.lm_head.weight", _LM_HEAD}
    drop = tuple(key for key in normalized if key in unused)
    return remap_state_dict(normalized, PI05_RENAME_RULES, drop=drop)
