# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Carry dense DeepStack increments through the pipeline hidden-state boundary."""

from __future__ import annotations

import torch


def dense_deepstack_increment(
    hidden_states: torch.Tensor,
    visual_pos_masks: torch.Tensor,
    feature: torch.Tensor,
) -> torch.Tensor:
    """Scatter visual tokens into a zero-filled tensor shaped like hidden_states."""
    if hidden_states.dim() != 3:
        raise ValueError(
            f"hidden_states must be [S, B, H], got {tuple(hidden_states.shape)}"
        )
    if visual_pos_masks.dim() == 3 and visual_pos_masks.shape[-1] == 1:
        visual_pos_masks = visual_pos_masks[..., 0]
    if visual_pos_masks.shape != hidden_states.shape[:2]:
        raise ValueError(
            f"visual_pos_masks {tuple(visual_pos_masks.shape)} does not match "
            f"hidden_states {tuple(hidden_states.shape[:2])}"
        )
    mask = visual_pos_masks.to(device=hidden_states.device, dtype=torch.bool)
    mask = mask.unsqueeze(-1).expand_as(hidden_states).contiguous()
    source = feature.reshape(-1, hidden_states.shape[-1]).to(
        device=hidden_states.device, dtype=hidden_states.dtype
    )
    increment = hidden_states.new_zeros(hidden_states.shape)
    return increment.masked_scatter(mask, source)


def pack_deepstack_pp(
    hidden_states: torch.Tensor,
    increments: list[torch.Tensor],
) -> torch.Tensor:
    """Concatenate dense increments after hidden_states along the sequence axis."""
    if not increments:
        return hidden_states
    return torch.cat((hidden_states, *increments), dim=0)


def unpack_deepstack_pp(
    hidden_states: torch.Tensor,
    increment_count: int,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Split packed increments by the count derived from the pipeline layout."""
    if increment_count <= 0:
        return hidden_states, ()
    chunks = increment_count + 1
    if hidden_states.shape[0] % chunks:
        raise RuntimeError(
            f"DeepStack PP expected {chunks} equal sequence chunks, "
            f"got sequence length {hidden_states.shape[0]}"
        )
    parts = hidden_states.split(hidden_states.shape[0] // chunks, dim=0)
    return parts[0], parts[1:]


def check_deepstack_pp_config(config) -> None:
    if config.sequence_parallel:
        raise RuntimeError("DeepStack PP transport currently requires sequence_parallel=False.")
    if not config.variable_seq_lengths or config.reduce_variable_seq_shape_p2p_comm:
        raise RuntimeError(
            "DeepStack PP transport requires variable_seq_lengths=True and "
            "reduce_variable_seq_shape_p2p_comm=False."
        )
