# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

""" Utils """

import torch
import torch.distributed as dist
from torch import Tensor

from typing import Dict

from megatron.core import mpu
from megatron.core.packed_seq_params import resolve_cp_group
from megatron.core.models.common.embeddings.rope_utils import (
    get_pos_emb_on_this_cp_rank as mcore_get_pos_emb_on_this_cp_rank
)

try:
    import transformer_engine_torch as tex
except ImportError:
    tex = None


class _Select(torch.autograd.Function):
    """Transformer Engine's PyTorch CP implementation currently utilizes
    the DualChunkSwap strategy to ensure load balancing across CP ranks.
    For qkv_format = 'thd', DualChunkSwap divides each sequence into (cp_size * 2) chunks 
    and distributes 2 chunks of every sequence onto a CP rank. 
    """
    @staticmethod
    def forward(ctx, val, packed_seq_params, cp_group):
        """Forward function."""
        cp_size = cp_group.size()
        cp_rank = cp_group.rank()
        if cp_size == 1:
            # no partitioning, passthrough
            ctx.cp_size = 1
            return val

        # packed_seq_params is None means not using packing
        if packed_seq_params is None:
            index = get_select_ids(cp_rank, cp_size)
            val = val.view(
                2 * cp_size,
                val.shape[0] // (2 * cp_size),
                *val.shape[1:]
            )
            val = val.index_select(0, index)
            val = val.view(-1, *val.shape[2: ])
            
            # Save for backward
            ctx.cp_size = cp_size
            ctx.index = index

            return val
        
        qkv_format = packed_seq_params.qkv_format
        assert tex is not None, "transformer-engine is not installed."
        assert qkv_format == "thd", "if using Packing, only qkv_format=thd is supported"
        
        cu_seqlens_q = packed_seq_params.cu_seqlens_q
        cu_seqlens_kv = packed_seq_params.cu_seqlens_kv
        assert (
            cu_seqlens_q is not None and cu_seqlens_kv is not None
        ), "cu_seqlens_q and cu_seqlens_kv can not be None when qkv_format = thd!"

        origin_len = val.shape[0]
        seq_idx_val = tex.thd_get_partitioned_indices(
            cu_seqlens_q, origin_len, cp_size, cp_rank
        )
        val = val.index_select(0, seq_idx_val)

        # Save for backward
        ctx.cp_size = cp_size
        ctx.cp_group = cp_group
        ctx.seq_idx_val = seq_idx_val.long().to(device=val.device)
        ctx.origin_len = origin_len
        ctx.device = val.device
        ctx.dtype = val.dtype

        return val
        
    @staticmethod
    def backward(ctx, grad_output):
        """Backward function."""
        if grad_output is None:
            return None, None, None

        if getattr(ctx, "cp_size", 1) == 1:
            return grad_output, None, None
        
        if getattr(ctx, "index", None) is not None:
            output = torch.zeros(
                2 * ctx.cp_size,
                grad_output.shape[0] // 2,
                *grad_output.shape[1:],
                dtype=grad_output.dtype,
                device=grad_output.device
            )
            output[ctx.index] = grad_output.view(2, -1, *grad_output.shape[1:])
            output = output.view(-1, *output.shape[2: ])
            return output, None, None

        # grad_output.shape: [local_seq_len, ...]
        out_shape = (int(ctx.origin_len),) + tuple(grad_output.shape[1:])
        output = torch.zeros(out_shape, dtype=ctx.dtype, device=ctx.device)

        seq_idx = ctx.seq_idx_val
        if seq_idx.dtype != torch.long or seq_idx.device != output.device:
            seq_idx = seq_idx.long().to(device=output.device)

        output.index_copy_(0, seq_idx, grad_output)

        dist.all_reduce(output, op=dist.ReduceOp.SUM, group=ctx.cp_group)

        return output, None, None

def get_select_ids(cp_rank: int, cp_size: int):
    """ Get select ids for each gpu."""
    return torch.tensor(
        [cp_rank, (2 * cp_size - cp_rank - 1)], device="cpu", pin_memory=True
    ).cuda(non_blocking=True)

def get_inputs_on_this_cp_rank(val: Tensor, packed_seq_params=None, *, cp_group: dist.ProcessGroup):
    """Get input on each cp_rank

    Args:
        val (Tensor): Input data
        packed_seq_params (PackedSeqParams): Packing parameters

    Returns:
        val (Tensor): Input on this rank
    """

    return _Select.apply(val, packed_seq_params, resolve_cp_group(cp_group, packed_seq_params))

def get_pos_emb_on_this_cp_rank(pos_emb: Tensor, seq_dim: int, packed_seq_params=None) -> Tensor:
    """Get the position embedding on the current context parallel rank.

    Args:
        pos_emb (Tensor): Positional embedding tensor
        seq_dim (int): Sequence dimension
        packed_seq_params (PackedSeqParams): Packed sequence parameters
    
    Returns:
        pos_emb: Position embedding on this rank
    """
    cp_group = resolve_cp_group(mpu.get_context_parallel_group(), packed_seq_params)
    if packed_seq_params is None:
        return mcore_get_pos_emb_on_this_cp_rank(pos_emb, seq_dim, cp_group)
    else:
        cp_size = cp_group.size()
        cp_rank = cp_group.rank()
        
        cu_seqlens = packed_seq_params.cu_seqlens_q
        seq_idx_val = tex.thd_get_partitioned_indices(
                        cu_seqlens, pos_emb.shape[seq_dim], cp_size, cp_rank
                    )      
        pos_emb = pos_emb.index_select(seq_dim, seq_idx_val)

        return pos_emb


def get_batch_on_this_cp_rank(batch: Dict, cp_group: dist.ProcessGroup):
    """slice batch along sequence dimension for context parallelism"""
    if cp_group.size() > 1:
        labels = batch.get('labels', None)
        loss_mask = batch.get('loss_mask', None)
        packed_seq_params = batch.get('packed_seq_params', None)

        assert labels is not None and loss_mask is not None, "labels and loss_mask must in batch"

        labels = get_inputs_on_this_cp_rank(labels.transpose(0, 1), packed_seq_params, cp_group=cp_group).transpose(0, 1)
        loss_mask = get_inputs_on_this_cp_rank(loss_mask.transpose(0, 1), packed_seq_params, cp_group=cp_group).transpose(0, 1)

        batch['labels'] = labels
        batch['loss_mask'] = loss_mask

    return batch
