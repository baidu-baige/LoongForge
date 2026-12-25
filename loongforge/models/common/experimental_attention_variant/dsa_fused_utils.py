# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Utility functions for Deepseek Sparse Attention."""

import torch
from megatron.core import parallel_state
from megatron.core.tensor_parallel.mappings import all_to_all


def select_packed_sp_rotary_rows(frequencies, cu_seqlens, local_tokens, tp_group, cp_group):
    """Select document positions for this SP rank's packed query tokens."""
    positions = torch.arange(local_tokens, device=frequencies.device) + local_tokens * tp_group.rank()
    cp_size = cp_group.size()
    local_cu = (cu_seqlens // cp_size).long()
    docs = torch.bucketize(positions, local_cu[1:], right=True)
    positions = positions - local_cu[docs]
    if cp_size > 1:
        width = (local_cu[docs + 1] - local_cu[docs]) // 2
        cp_rank = cp_group.rank()
        positions = torch.where(
            positions < width,
            positions + cp_rank * width,
            positions + (2 * cp_size - cp_rank - 2) * width,
        )
    return frequencies.index_select(0, positions)


def all_to_all_hp2sp_with_padding(input_):
    """
    all_to_all with padding to handle cases where S is not divisible by TP.

    From [S, B, H/TP, D] -> [S_padded/TP, B, H, D]

    The inverse of all_to_all_sp2hp_with_padding, the returned output is padded
    in sequence dimension if padding is needed.
    """
    world_size = parallel_state.get_tensor_model_parallel_world_size()
    tp_group = parallel_state.get_tensor_model_parallel_group()

    s, *bhd = input_.shape

    remainder = s % world_size
    padding_size = (world_size - remainder) % world_size
    
    if padding_size > 0:
        out = input_.new_zeros(input_.shape[0] + padding_size, *input_.shape[1:])
        out[:input_.shape[0]] = input_
        input_ = out

    s_padded = input_.size(0)
    input_ = input_.reshape(world_size, s_padded // world_size, *bhd)

    input_exchanged = all_to_all(tp_group, input_)  # [TP, s/TP, *bhd]
    output = input_exchanged.movedim(0, -3)  # [s/TP, (b,) TP, h, d]
    output = output.flatten(-3, -2).contiguous()  # [s/TP, (b,) h, d]
    return output


def all_to_all_sp2hp_with_padding(input_, ori_s=None):
    """
    all_to_all with padding to handle cases where S is not divisible by TP.
    
    From [S/TP, B, H, D] -> [S, B, H/TP, D]
    
    The inverse of all_to_all_hp2sp_with_padding.
    
    Args:
        input_: [S/TP, B, H, D]
        ori_s: original sequence length before padding, used to remove padding after all_to_all
    """
    world_size = parallel_state.get_tensor_model_parallel_world_size()
    tp_group = parallel_state.get_tensor_model_parallel_group()

    # Bypass the function if we are using only 1 GPU.
    if world_size == 1:
        return input_

    s_local, b, h, d = input_.shape
    h_local = h // world_size  # H/TP

    # Split the heads into world_size groups
    # [s_local, b, h, d] -> [s_local, b, world_size, h_local, d]
    input_ = input_.reshape(s_local, b, world_size, h_local, d)

    # move world_size to the front for all_to_all
    input_ = input_.movedim(2, 0).contiguous()  # [world_size, s_local, b, h_local, d]

    # all_to_all to gather sequence and scatter heads
    input_exchanged = all_to_all(tp_group, input_)

    # Concate sequence dim.
    output = input_exchanged.reshape(world_size * s_local, b, h_local, d)

    # Remove padding if needed
    if ori_s is not None:
        output = output[:ori_s, :, :, :].contiguous()

    return output


class _GatherHeadsAndSplitSequence(torch.autograd.Function):
    """Gather heads from tensor parallel region and split along sequence dimension."""

    @staticmethod
    def forward(ctx, input_):
        """input_: [seq_len, batch, heads_per_tp, head_dim]"""
        # Gather head and split sequence at the same time
        output = all_to_all_hp2sp_with_padding(input_)  # [seq_len_padded/tp, batch, total_heads, head_dim]
        ctx.orig_s = input_.size(0)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """grad_output: [seq_len_padded/tp, batch, total_heads, head_dim]"""
        # Gather sequence and scatter head at the same time
        orig_s = ctx.orig_s
        output = all_to_all_sp2hp_with_padding(grad_output, orig_s)  # [seq_len, batch, heads_per_tp, head_dim]
        return output


class _GatherSequenceAndScatterHeads(torch.autograd.Function):
    """Gather sequence from sequence parallel region and scatter heads along tensor parallel."""

    @staticmethod
    def forward(ctx, input_):
        """input_: [batch, seq_len_padded/tp, total_heads, head_dim]"""
        # Swap batch and sequence dim to prepare for all_to_all_sp2hp_with_padding
        input_ = input_.transpose(0, 1).contiguous()
        # Gather sequence and scatter head at the same time
        output = all_to_all_sp2hp_with_padding(input_)  # [seq_len, batch, heads_per_tp, head_dim]
        # Swap back batch and sequence dim
        output = output.transpose(0, 1).contiguous()
        return output
    
    @staticmethod
    def backward(ctx, grad_output):
        """grad_output: [batch, seq_len, heads_per_tp, head_dim]"""
        # Swap batch and sequence dim to prepare for all_to_all_hp2sp_with_padding
        grad_output = grad_output.transpose(0, 1).contiguous()
        # Gather head and split sequence at the same time
        output = all_to_all_hp2sp_with_padding(grad_output)  # [seq_len_padded/tp, batch, total_heads, head_dim]
        # Swap back batch and sequence dim
        output = output.transpose(0, 1).contiguous()
        return output


def gather_heads_and_split_sequence(input_):
    """Wrapper for autograd function: gather heads + split sequence"""
    return _GatherHeadsAndSplitSequence.apply(input_)


def gather_sequence_and_scatter_heads(input_):
    """Wrapper for autograd function: gather sequence + scatter heads"""
    return _GatherSequenceAndScatterHeads.apply(input_)
