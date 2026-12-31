# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Transfer the action head. The frozen backbone loads from its own model path."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ..base import RenameRules, remap_state_dict

if TYPE_CHECKING:
    from ...spec.arch import ArchSpec


_RULES: RenameRules = (
    (r"^(?:model\.)?action_head\.(vlln|vl_self_attention)\.", r"condition_encoders.vlm_features.\1."),
    (r"^(?:model\.)?action_head\.action_decoder\.", "heads.flow.action_decoder."),
    (r"^(?:model\.)?action_head\.(model|state_encoder|action_encoder|position_embedding)\.", r"blocks.action.\1."),
)


def gr00t_n1_7_to_arch(payload: Mapping[str, Any], *, target_spec: ArchSpec | None = None) -> dict[str, Any]:
    tree = payload.get("state_dict", payload)
    drop = tuple(prefix for prefix in ("backbone.", "model.backbone.") if any(k.startswith(prefix) for k in tree))
    return remap_state_dict(tree, _RULES, drop=drop)
