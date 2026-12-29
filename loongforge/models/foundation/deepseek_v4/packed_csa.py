# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LoongForge FlashMLA for physical key indices produced by native packed CSA."""

from functools import lru_cache
from importlib.util import find_spec

import torch
from torch import Tensor
from torch.nn.functional import pad

from megatron.core.transformer.experimental_attention_variant.csa_utils.fused_sparse_attention import (
    _csa_fwd_flash_mla,
)
from loongforge.models.common.experimental_attention_variant.dsa_kernel_backend import (
    BACKEND_SM80,
    BACKEND_SM100,
    BACKEND_TILELANG,
    _tilelang_sparse_mla_bwd,
    get_dsa_backend,
)


@lru_cache(maxsize=1)
def _has_sm100_backward() -> bool:
    return find_spec("flash_mla_bwd") is not None


class _PackedFlashMLA(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, query: Tensor, kv: Tensor, sink: Tensor, indices: Tensor, scale: float
    ) -> Tensor:
        backend = get_dsa_backend()
        sm = torch.cuda.get_device_capability(query.device)[0] if backend.name == BACKEND_SM100 else None
        tilelang = backend.name == BACKEND_TILELANG or (
            backend.name == BACKEND_SM100 and (sm != 10 or not _has_sm100_backward())
        )
        value_dim = query.shape[-1]
        qk_padding = 0
        if value_dim == 512 and (backend.name == BACKEND_SM80 or (sm == 10 and not tilelang)):
            # Ampere FlashMLA and the LF SM100 backward need D_QK=576.
            # Their V is the first 512 KV dimensions. Extend only Q/KV and
            # keep the model's original scale and value dimension.
            qk_padding = 64
            query = pad(query, (0, qk_padding))
            kv = pad(kv, (0, qk_padding))
        # The native compactor already applies document and causal filtering.
        # Physical compressed rows follow local KV and must not be masked by
        # FlashMLA's index-space causal check.
        kv = kv.unsqueeze(1).contiguous()
        alignment = 128 if sm == 9 or (sm == 10 and query.size(1) == 128) else 64
        indices = pad(indices, (0, -indices.shape[-1] % alignment), value=-1).contiguous()
        query = query.contiguous()
        if backend.name == BACKEND_SM100:
            # The image installs native FlashMLA. The separate LF forward
            # wheel is Blackwell-only and is unnecessary on either device.
            out, lse, _ = _csa_fwd_flash_mla(
                query, kv.squeeze(1), indices, scale, d_v=value_dim, attn_sink=sink
            )
        else:
            out, _, lse, _ = backend.sparse_mla_fwd(
                query, kv, indices.unsqueeze(1), scale, value_dim,
                q_start_index_s=kv.size(0), attn_sink=sink,
            )
        ctx.backend = backend
        ctx.scale = scale
        ctx.tilelang = tilelang
        ctx.value_dim = value_dim
        ctx.save_for_backward(query, kv, sink, indices.unsqueeze(1), out, lse)
        return out

    @staticmethod
    def backward(ctx, dout: Tensor):
        query, kv, sink, indices, out, lse = ctx.saved_tensors
        backend = ctx.backend
        dout = dout.contiguous()
        # The LF SM80/SM100 wrappers accept a separate sink. TileLang
        # consumes the already adjusted denominator.
        if ctx.tilelang:
            dq, dkv = _tilelang_sparse_mla_bwd(
                query, kv, out, dout, indices, torch.logaddexp(lse, sink).contiguous(),
                ctx.scale, kv.size(0),
            )
        else:
            dq, dkv = backend.sparse_mla_bwd(
                query, kv, out, dout, indices, lse.contiguous(), sm_scale=ctx.scale,
                q_start_index_s=kv.size(0), attn_sink=sink.detach(),
            )
        # LSE excludes the sink. FlashMLA returns +inf for an empty query row,
        # where both the attention output and the sink gradient are zero.
        sink_probability = torch.sigmoid(sink - lse.float())
        dsink = -(dout.float() * out.float()).sum(dim=-1).mul(sink_probability).sum(dim=0)
        return dq[..., :ctx.value_dim], dkv.squeeze(1)[..., :ctx.value_dim], dsink, None, None


def packed_flash_mla(
    query: Tensor, kv: Tensor, sink: Tensor, indices: Tensor, scale: float
) -> Tensor:
    """Apply the LF sparse MLA backend to packed THD tensors and global KV IDs."""
    return _PackedFlashMLA.apply(query, kv, sink, indices, scale)
