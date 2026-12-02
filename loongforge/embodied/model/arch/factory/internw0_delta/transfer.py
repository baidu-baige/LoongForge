# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint mapping for the T5 and cached VLM InternW0-Delta paths."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Mapping

from torch import Tensor

from ..base import (DUAL_STREAM_WAN_RENAME_RULES, PROPRIO_PAYLOAD_KEY, RenameRules,
                    remap_state_dict)

if TYPE_CHECKING:
    from ...spec.world import WorldModelSpec

__all__ = ["FUTURE_DELTA_QUERY_PREFIX", "INTERNW0_DELTA_REJECTED",
           "INTERNW0_DELTA_RENAME_RULES", "internw0_delta_to_arch"]


_FUTURE_DELTA_RULES: RenameRules = (
    # The second cross-layer move in this family. The future-delta head is
    # ``Sequential(LayerNorm, Linear)`` grown **inside the video expert**
    # (``wan_video_dit.py:557-563``), while in the new architecture it is the
    # standalone L4 head ``future_delta``, a ``FutureDeltaHead`` whose two
    # submodules are ``norm`` and ``head``. Index 0 is the LayerNorm and index
    # 1 the Linear, so the two Sequential indices split into two rules rather
    # than one prefix swap.
    (r"^mixtures\.video\.future_delta_head\.0\.", "heads.future_delta.norm."),
    (r"^mixtures\.video\.future_delta_head\.1\.", "heads.future_delta.head."),
)

INTERNW0_DELTA_RENAME_RULES: RenameRules = _FUTURE_DELTA_RULES + DUAL_STREAM_WAN_RENAME_RULES
"""The shared T5 rules and the future-delta head. The VLM rules take precedence for action K/V."""

FUTURE_DELTA_QUERY_PREFIX = "mixtures.video.future_delta_queries"
"""Legacy key for the query bank, moved into ``blocks.video`` by the family rule."""

_ACTION_VLM_RULES: RenameRules = (
    (r"^mixtures\.action\.blocks\.(\d+)\.cross_attn\.(k|v|norm_k)\.",
     r"blocks.action.blocks.\1.cross_attn.kv.vlm.\2."),
)

INTERNW0_DELTA_REJECTED: dict[str, str] = {
    "understanding":
        "weights for trainable Qwen-VL. This model accepts frozen VLM caches",
    "track_bridge":
        "the 4D distillation student with its learned track_queries "
        "(track_bridge.py:84-93). The base four-objective recipe does not "
        "construct track parameters; a separate distillation recipe is required",
}
"""Top-level sibling payload keys this function refuses, and why.

Each is written by ``wam/training/checkpoint.py:17-24`` under its own config
gate. Refusing is not a gap in the remapping: for every one of them the new
architecture has no module at all, so the alternative is a ``strict=True``
failure one step later with a key list instead of a reason. Strip the entry
from the payload to say "load the rest without it".
"""


def _validate_action_condition(spec: WorldModelSpec, state_dict: Mapping[str, Any], *, action_vlm: bool) -> None:
    """Check the action conditioning slot and input width before copying weights."""
    action = spec.stream("action")
    expects_vlm = "vlm" in action.cross_kv_slots
    vlm_width = spec.condition("vlm").width if expects_vlm else None
    if action_vlm != expects_vlm:
        raise ValueError(
            f"InternW0-Delta checkpoint uses {'VLM' if action_vlm else 'T5'} action conditioning, "
            f"but the recipe uses {'VLM' if expects_vlm else 'T5'} "
            f"(model.action_vlm_context_width={vlm_width!r})"
        )
    if expects_vlm:
        slot, width, field = "vlm", vlm_width, "model.action_vlm_context_width"
    else:
        slot, width, field = "text", action.residual_width, "model.streams.action.residual_width"

    kv_weights = (f".cross_attn.kv.{slot}.k.weight", f".cross_attn.kv.{slot}.v.weight")
    for key, tensor in state_dict.items():
        if key == "condition_encoders.action_proprio.weight":
            axis = 0
        elif key.startswith("blocks.action.blocks.") and key.endswith(kv_weights):
            axis = 1
        else:
            continue
        if not isinstance(tensor, Tensor) or tensor.ndim != 2 or tensor.shape[axis] != width:
            raise ValueError(
                f"InternW0-Delta checkpoint action condition width mismatch at {key!r}: "
                f"expected a 2-D weight with width {width} on axis {axis} from {field}, "
                f"got shape {getattr(tensor, 'shape', None)}"
            )


def internw0_delta_to_arch(payload: Mapping[str, Any], *, action_vlm: bool | None = None,
                           target_spec: WorldModelSpec | None = None,
                           drop: Iterable[str] = ()) -> dict[str, Any]:
    """Map an InternW0-Delta checkpoint onto ``WorldModel.state_dict()`` keys.

    ``payload`` may be the whole checkpoint written by
    ``save_wam_checkpoint`` (``wam/training/checkpoint.py:9-25``) or the
    ``mot`` subtree alone. ``step`` and ``torch_dtype`` are ignored; the four
    optional siblings are handled explicitly. Both proprio encoders keep all
    their parameters. An empty ``understanding`` is the normal shape for the
    frozen VLM. Non-empty unsupported siblings are listed in
    ``INTERNW0_DELTA_REJECTED``.

    Checkpoints predating the alias cleanup may spell expert keys with an extra
    ``.base.`` segment, which the legacy loader strips on the fly
    (``checkpoint.py:45-56``) and this function does not: converting such a
    file means running it through the legacy loader and re-saving, so the
    normalisation happens once rather than in two places.

    Args:
        payload: Either the full checkpoint dict or the ``mot`` subtree.
        action_vlm: Override the action slot for bare ``mot`` payloads. The
            full checkpoint selects the slot by its action proprio encoder.
        target_spec: Validate the checkpoint's action condition against this spec.
        drop: Key prefixes to discard, forwarded to ``remap_state_dict``.

    Returns:
        A dict keyed by the new architecture's parameter names.

    Raises:
        ValueError: The payload carries unsupported parameters or has an
            incompatible action condition for the target spec.
    """
    present = [key for key in INTERNW0_DELTA_REJECTED if payload.get(key)]
    if present:
        detail = "; ".join(f"{key}: {INTERNW0_DELTA_REJECTED[key]}"
                           for key in present)
        raise ValueError(
            f"this InternW0-Delta checkpoint carries {present}, which the new "
            f"architecture has no module for -- {detail}"
        )
    tree = payload["mot"] if "mot" in payload else payload
    action_proprio = payload.get("action_proprio_encoder")
    if action_vlm is None:
        action_vlm = bool(action_proprio)
    if action_proprio and not action_vlm:
        raise ValueError("action_proprio_encoder requires the action VLM slot")
    rules = INTERNW0_DELTA_RENAME_RULES
    if action_vlm:
        rules = _ACTION_VLM_RULES + rules
    out = remap_state_dict(tree, rules, drop=drop)
    for key, condition in ((PROPRIO_PAYLOAD_KEY, "proprio"),
                           ("action_proprio_encoder", "action_proprio")):
        state = payload.get(key)
        if state is not None:
            out.update({f"condition_encoders.{condition}.{name}": tensor
                        for name, tensor in state.items()})
    if target_spec is not None:
        _validate_action_condition(target_spec, out, action_vlm=action_vlm)
    return out
