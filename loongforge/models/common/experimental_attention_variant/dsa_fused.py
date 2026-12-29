# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified from Megatron-LM under the BSD 3-Clause License.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""
Adjusted from megatron.core.transformer.experimental_attention_variant.dsa (MegatronLM).

Fused DSA (DeepSeek Sparse Attention) implementation.
Avoids materializing full [sq, sk] tensors to reduce memory for long-sequence training.

Key differences from the original:
1. Fused indexer kernel (CUDA) replaces einsum-based [b, sq, sk] score materialization.
2. Fused attention kernel (CUDA + TileLang) replaces bmm-based [b, np, sq, skv] computation.
3. Packed sequence (thd format) support with cu_seqlens sharding.
4. Sparse KL loss on [s/TP, topk] subset via triton_attn_dist, with immediate backward().
5. MQA absorbed KV layout: query [sq, b, h, kv_lora_rank], key [skv, b, kv_lora_rank], no value.
6. RoPE splits [pe, nope] (PE-first) vs original's [nope, pe].
"""

import copy
import math
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F

from megatron.core.models.common.embeddings import (
    RotaryEmbedding,
    YarnRotaryEmbedding,
    apply_rotary_pos_emb,
)
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region,
    reduce_from_tensor_model_parallel_region,
)
from megatron.core.transformer.chunkpipe import get_decoder_chunk
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexerLossAutoScaler,
    DSAIndexerLossLoggingHelper as DSAIndexerLossLoggingHelperFused,
    get_dsa_index_share_topk_holder,
    is_dsa_skip_topk_layer,
    rotate_activation,
    source_dsa_compute_layer,
)

from loongforge.engines.megatron import get_args

from .dsa_fused_utils import (
    all_to_all_hp2sp_with_padding,
    all_to_all_sp2hp_with_padding,
    gather_sequence_and_scatter_heads,
    select_packed_sp_rotary_rows,
)
from .dsa_fused_kernels import (
    triton_attn_dist,
    DSADotProductAttention,
    DSAIndexerKernel,
    fused_apply_mla_rope,
)
from .dsa_kernel_backend import BACKEND_SM80, resolve_backend_name

# FlashMLA (SM90/SM100) sparse attention requires at least this many query heads.
_DSA_MIN_HEAD_DIM = 128
# The SM80 sparse MLA kernels tile heads in blocks of this size (h_q % 16 == 0).
_SM80_HEAD_BLOCK = 16


def sparse_mla_padded_heads(num_heads: int, backend: str) -> int:
    """Head count the sparse MLA kernel is launched with; extra heads are zero padding.

    FlashMLA needs 128 heads.  The SM80 kernels only need a multiple of 16
    (sparse_mla_{fwd,bwd}_sm80.cu), so padding to 128 there just computes zero heads:
    2x the work at 64 heads, 4x at 32.
    """
    if backend == BACKEND_SM80:
        return -(-num_heads // _SM80_HEAD_BLOCK) * _SM80_HEAD_BLOCK
    return max(num_heads, _DSA_MIN_HEAD_DIM)


@dataclass
class DSAIndexerFusedSubmodules:
    """
    Configuration class for specifying the submodules of an DSA Indexer.

    Args:
        linear_wq_b: Linear projection for query bottleneck expansion.
        linear_wk: Linear projection for key.
        k_norm: Layer normalization for key.
        linear_weights_proj: Linear projection for attention weights.
    """

    linear_wq_b: Union[ModuleSpec, type] = None
    linear_wk: Union[ModuleSpec, type] = None
    k_norm: Union[ModuleSpec, type] = None
    linear_weights_proj: Union[ModuleSpec, type] = None


class DSAIndexerFused(MegatronModule):
    """
    DSA Lightning Indexer for DeepSeek Sparse Attention.

    Computes index scores to identify the top-k most relevant key-value pairs for each query in
    sparse attention.

    Reference:
        https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py#L431-L480
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: DSAIndexerFusedSubmodules,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ) -> None:
        """Initialize the indexer.

        Args:
            config (TransformerConfig): The configuration for the transformer model.
            submodules (DSAIndexerFusedSubmodules): Indexer submodules specification.
            pg_collection (ProcessGroupCollection, optional): Process groups for the indexer.
        """
        if not getattr(config, "dsa_indexer_use_sparse_loss", True):
            raise ValueError(
                "fused DSA only supports dsa_indexer_use_sparse_loss=True; "
                "use portable DSA for dense indexer loss"
            )
        super().__init__(config=config)
        self.hidden_size = self.config.hidden_size
        self.qk_pos_emb_head_dim = self.config.qk_pos_emb_head_dim
        self.q_lora_rank = (
            self.config.q_lora_rank
            if self.config.q_lora_rank is not None
            else self.config.hidden_size
        )

        self.index_n_heads = self.config.dsa_indexer_n_heads
        self.index_head_dim = self.config.dsa_indexer_head_dim
        self.index_topk = self.config.dsa_indexer_topk

        self.softmax_scale: float = self.index_head_dim**-0.5

        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp', 'pp'])
        self.pg_collection = pg_collection

        # Initialize Position Embedding.
        if self.config.rope_type == 'rope':
            self.rotary_pos_emb = RotaryEmbedding(
                self.qk_pos_emb_head_dim,
                rotary_percent=self.config.rotary_percent,
                rotary_base=self.config.rotary_base,
                cp_group=self.pg_collection.cp,
            )
        elif self.config.rope_type == 'yarn':
            self.rotary_pos_emb = YarnRotaryEmbedding(
                self.qk_pos_emb_head_dim,
                rotary_base=self.config.rotary_base,
                scaling_factor=self.config.rotary_scaling_factor,
                original_max_position_embeddings=self.config.original_max_position_embeddings,
                beta_fast=self.config.beta_fast,
                beta_slow=self.config.beta_slow,
                mscale=self.config.mscale,
                mscale_all_dim=self.config.mscale_all_dim,
                cp_group=self.pg_collection.cp,
            )
        else:
            raise ValueError(
                f'Unsupported RoPE type: {self.config.rope_type}, supported types are "rope" and '
                f'"yarn"'
            )

        self.linear_wq_b = build_module(
            submodules.linear_wq_b,
            self.q_lora_rank,
            self.index_n_heads * self.index_head_dim,
            config=self.config,
            init_method=self.config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )

        self.linear_wk = build_module(
            submodules.linear_wk,
            self.hidden_size,
            self.index_head_dim,
            config=self.config,
            init_method=self.config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )

        k_norm_config = copy.copy(self.config)
        k_norm_config.normalization = "LayerNorm"
        k_norm_eps = getattr(self.config, "dsa_indexer_k_norm_epsilon", None)
        if k_norm_eps is None:
            k_norm_eps = self.config.layernorm_epsilon
        self.k_norm = build_module(
            submodules.k_norm,
            config=k_norm_config,
            hidden_size=self.index_head_dim,
            eps=k_norm_eps,
        )

        self.linear_weights_proj = build_module(
            submodules.linear_weights_proj,
            self.hidden_size,
            self.index_n_heads,
            config=self.config,
            init_method=self.config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )

        self.indexer_kernel = DSAIndexerKernel()

    def _apply_rope(
        self,
        x: torch.Tensor,
        rotary_pos_emb: torch.Tensor,
        mscale: float,
        cu_seqlens: torch.Tensor,
        rotary_pos_cos: torch.Tensor = None,
        rotary_pos_sin: torch.Tensor = None,
        *,
        is_sp: bool = False
    ):
        """Apply RoPE to the input tensor."""
        if self.config.apply_rope_fusion:
            cp_rank = self.pg_collection.cp.rank()
            cp_size = self.pg_collection.cp.size()
            sp_offset = self.pg_collection.tp.rank() * x.shape[0] if is_sp else 0

            x = fused_apply_mla_rope(
                x,
                rotary_pos_cos,
                rotary_pos_sin,
                self.index_head_dim - self.qk_pos_emb_head_dim,
                self.qk_pos_emb_head_dim,
                cu_seqlens,
                cp_rank,
                cp_size,
                pe_first=True,
                sp_offset=sp_offset,
            )
        else:
            # x_pe   [seqlen, *, qk_pos_emb_head_dim]
            # x_nope [seqlen, *, index_head_dim - qk_pos_emb_head_dim]
            x_pe, x_nope = torch.split(
                x, [self.qk_pos_emb_head_dim, self.index_head_dim - self.qk_pos_emb_head_dim], dim=-1
            )

            sp_sliced = is_sp and self.pg_collection.tp.size() > 1
            if sp_sliced:
                rotary_pos_emb = select_packed_sp_rotary_rows(
                    rotary_pos_emb, cu_seqlens, x_pe.size(0),
                    self.pg_collection.tp, self.pg_collection.cp,
                )
                x_pe = x_pe.unsqueeze(1)
                cu_seqlens = None
            x_pe = apply_rotary_pos_emb(
                x_pe,
                rotary_pos_emb,
                config=self.config,
                cu_seqlens=cu_seqlens,
                mscale=mscale,
                cp_group=self.pg_collection.cp,
                mla_rotary_interleaved=getattr(self.config, "dsa_indexer_rope_interleaved", False),
            )
            if sp_sliced:
                x_pe = x_pe.squeeze(1)
            # [seqlen, *, index_head_dim]
            x = torch.cat([x_pe, x_nope], dim=-1)
        return x

    def get_query_key_weight_tensors(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for DSA Indexer that returns both index scores and top-k indices.

        This is used when KL loss is enabled to compare indexer scores with true attention scores.

        Args:
            x: hidden states [seqlen, batch, hidden_size].
            qr: Low-rank query tensor [seqlen, (batch,) q_lora_rank].
            packed_seq_params: Packed sequence parameters for variable length sequences.

        Returns:
            q: Index query tensor [batch, seqlen, index_head_num, index_head_dim].
            k: Index key tensor [batch, seqlen, index_head_dim].
            weights: Index weights tensor [batch, index_head_num].
        """
        # assert packed_seq_params is None, "Packed sequence is not supported for DSAttentionFused"

        # Detach x and qr to prevent gradients of indexer from flowing back to the main model.
        x = x.detach()  # [s/TP, (b,) d]
        qr = qr.detach()  # [s/TP, (b,) qr]

        # =========================================
        # Prepare RoPE and seqlen related params
        # =========================================
        rotary_seq_len = self.rotary_pos_emb.get_rotary_seq_len(
            None, None, x, self.config, packed_seq_params
        )

        chunk = get_decoder_chunk()
        positions = chunk.rotary_positions if chunk is not None else None
        pos_emb_offset = 0
        if positions is not None:
            rotary_seq_len = chunk.rotary_length
        elif chunk is not None:
            pos_emb_offset = chunk.start

        # rotary_pos_emb:[s, b, 1, 64]
        mscale = 1.0
        rotary_pos_cos = None
        rotary_pos_sin = None
        packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == 'thd'
        if self.config.rope_type == "rope":
            rotary_pos_emb = self.rotary_pos_emb(rotary_seq_len, offset=pos_emb_offset, packed_seq=packed_seq)
            mscale = 1.0
        else:
            if self.config.apply_rope_fusion:
                rotary_pos_cos, rotary_pos_sin = self.rotary_pos_emb.get_cached_cos_sin(
                    rotary_seq_len, dtype=x.dtype, packed_seq=packed_seq
                )
                mscale = 1.0
                rotary_pos_emb = None
            else:
                rotary_pos_emb, mscale = self.rotary_pos_emb(
                    rotary_seq_len, offset=pos_emb_offset, packed_seq=packed_seq)
        if positions is not None:
            rotary_pos_emb = rotary_pos_emb.index_select(0, positions[chunk.start:chunk.end])

        if packed_seq_params is not None:
            if packed_seq_params.cu_seqlens_q_padded is not None:
                cu_seqlens_q = packed_seq_params.cu_seqlens_q_padded
            else:
                cu_seqlens_q = packed_seq_params.cu_seqlens_q
            if packed_seq_params.cu_seqlens_kv_padded is not None:
                cu_seqlens_kv = packed_seq_params.cu_seqlens_kv_padded
            else:
                cu_seqlens_kv = packed_seq_params.cu_seqlens_kv
        else:
            cu_seqlens_q = cu_seqlens_kv = None

        # =========================================
        # q linear and apply rope to q
        # =========================================
        # qr: [s / TP, (b,) qr]
        # q: [s / TP, (b,) h * d]
        q, _ = self.linear_wq_b(qr)
        # if self.config.sequence_parallel and self.pg_collection.tp.size() > 1:
        #     q = gather_from_sequence_parallel_region(q)  # [s, (b,) h * d]
        q = q.view(*q.size()[:-1], self.index_n_heads, self.index_head_dim)  # [..., h, d]
        if packed_seq_params is None:
            offset = self.pg_collection.tp.rank() * q.size(0)
            if self.config.apply_rope_fusion:
                q = self._apply_rope(q, None, mscale, cu_seqlens_q, rotary_pos_cos[offset:offset + q.size(0)],
                                        rotary_pos_sin[offset:offset + q.size(0)])
            else:
                q = self._apply_rope(q, rotary_pos_emb[offset:offset + q.size(0)], mscale, cu_seqlens_q)
        else:
            q = self._apply_rope(q, rotary_pos_emb, mscale, cu_seqlens_q, rotary_pos_cos, rotary_pos_sin, is_sp=True)

        # =========================================
        # k linear and apply rope to k
        # =========================================
        # k: [s / TP, b, d]
        k, _ = self.linear_wk(x)
        k = self.k_norm(k)
        if self.config.sequence_parallel and self.pg_collection.tp.size() > 1:
            k = gather_from_sequence_parallel_region(k)  # [s, b, d]

        if packed_seq_params is None:
            k = k.unsqueeze(-2)  # [s, b, 1, d]
            k = self._apply_rope(k, rotary_pos_emb, mscale, cu_seqlens_kv, rotary_pos_cos, rotary_pos_sin)
            k = k.squeeze(-2)  # [s, b, d]
        else:
            # Cause head and batchsize are both 1, omit the batch squeeze and head unsqueeze
            k = self._apply_rope(k, rotary_pos_emb, mscale, cu_seqlens_kv, rotary_pos_cos, rotary_pos_sin)  # [s, b, d]

        # =========================================
        # Rotate activation
        # =========================================
        # The Hadamard transform is orthogonal (Hq.Hk == q.k), so this only shapes the FP8
        # quantization error. DeepSeek-V3.2 applies it; GLM-5.x does not.
        if getattr(self.config, "dsa_indexer_rotate_activation", True):
            q = rotate_activation(q)
            k = rotate_activation(k)

        # =========================================
        # weight linear
        # =========================================
        # weights: [s / TP, b, h]
        weights, _ = self.linear_weights_proj(x)  # [s / TP, b, h]
        # if self.config.sequence_parallel and self.pg_collection.tp.size() > 1:
        #     weights = gather_from_sequence_parallel_region(weights)  # [s, b, h]
        weights *= self.index_n_heads ** -0.5

        return q, k, weights

    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        """
        Forward pass for DSA Indexer.

        Args:
            x: hidden states [seqlen, batch, hidden_size].
            qr: Low-rank query tensor [seqlen, (batch,) q_lora_rank].
            mask: Attention mask [batch, seqlen, seqlen].
            packed_seq_params: Packed sequence parameters for variable length sequences.

        Returns:
            topk_indices: Top-k indices for sparse attention [batch, seqlen, index_topk].
        """

        # =========================================
        # Indexer forward to get query/key/weights
        # =========================================
        (
            indexer_query,  # [s/TP, (b,) h, d]
            indexer_key,  # [s, b, d]
            indexer_weights,  # [s/TP, b, h]
        ) = self.get_query_key_weight_tensors(x, qr, packed_seq_params)

        # DSAIndexerKernel does not support batched input
        if packed_seq_params is None:
            indexer_query = indexer_query.squeeze(1).contiguous()  # [s/TP, h, d]
        indexer_key = indexer_key.squeeze(1).contiguous()  # [s, d]
        indexer_weights = indexer_weights.squeeze(1).contiguous()  # [s/TP, h]

        chunk = get_decoder_chunk()
        kv_offset = self.pg_collection.tp.rank() * indexer_query.size(0)
        if chunk is not None:
            indexer_key = chunk.extend_keys(self, indexer_key)
            kv_offset += chunk.start
        (
            index_score_topk,  # [s/TP, topk]
            topk_indices  # [s/TP, topk]
        ) = self.indexer_kernel(
            indexer_query,
            indexer_key,
            indexer_weights,
            self.index_topk,
            chunk_offset=kv_offset,
            packed_seq_params=packed_seq_params,
        )

        return index_score_topk, topk_indices


@dataclass
class DSAttentionFusedSubmodules:
    """
    Configuration class for specifying the submodules of DSAttentionFused.

    Args:
        indexer: DSA Indexer module for computing sparse attention indices.
    """

    indexer: Union[ModuleSpec, type] = None


class DSAttentionFused(MegatronModule):
    """
    This module implements sparse attention mechanism using an DSA Indexer to compute top-k
    attention indices for reducing computational complexity.

    Reference:
        https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py#L491-L597
    """

    supports_dsa_mtp = True

    def __init__(
        self,
        config: TransformerConfig,
        submodules: DSAttentionFusedSubmodules,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        attention_dropout: Optional[float] = None,
        softmax_scale: Optional[float] = None,
        k_channels: Optional[int] = None,
        v_channels: Optional[int] = None,
        cp_comm_type: str = "p2p",
        pg_collection: ProcessGroupCollection = None,
        is_mtp_layer: bool = False,
    ):
        super().__init__(config=config)

        self.layer_number = layer_number
        if is_mtp_layer:
            # Keep MTP layers off the decoder layers' indexer-loss tracker slots.
            self.layer_number = self.layer_number + self.config.num_layers
        self.pg_collection = pg_collection
        args = get_args()
        self.use_dsa_sp_first = getattr(args, "use_dsa_sp_first", False) if args is not None else False

        # Cross-layer top-k index sharing (IndexShare, GLM-5.2). MTP layers always own an indexer.
        self.index_topk_freq = getattr(self.config, "dsa_indexer_topk_freq", 1)
        self.index_skip_topk_offset = getattr(self.config, "dsa_indexer_skip_topk_offset", 0)
        self.index_share = self.index_topk_freq > 1 and not is_mtp_layer
        self.skip_topk = (
            self.index_share
            and is_dsa_skip_topk_layer(
                self.layer_number, self.index_skip_topk_offset, self.index_topk_freq
            )
        )
        self.source_layer = (
            source_dsa_compute_layer(
                self.layer_number, self.index_skip_topk_offset, self.index_topk_freq
            )
            if self.skip_topk
            else self.layer_number
        )

        self.indexer = None
        if not self.skip_topk:
            self.indexer = build_module(
                submodules.indexer, config=self.config, pg_collection=pg_collection
            )

        if softmax_scale is None:
            softmax_scale = 1.0 / math.sqrt(
                k_channels if k_channels is not None else config.kv_channels
            )
        self.softmax_scale = softmax_scale

        self.sparse_attention = build_module(
            DSADotProductAttention,
            config=self.config,
            softmax_scale=self.softmax_scale,
        )

        self.attn_sink = None

        self.num_attention_heads = config.num_attention_heads
        self.num_attention_heads_padded = sparse_mla_padded_heads(
            config.num_attention_heads, resolve_backend_name(args))

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor,
        x: torch.Tensor,
        qr: torch.Tensor,
        attn_mask_type: AttnMaskType = None,
        attention_bias: torch.Tensor = None,
        packed_seq_params: PackedSeqParams = None,
        index_share_carrier: object = None,
    ):
        """
        Forward pass for MQA Sparse Attention.

        Args:
            query: Query tensor with absorbed kv_up_proj weight [sq, b, h, kv_lora_rank].
            key: Key low-rank tensor [skv, b, kv_lora_rank].
            value: In MQA setup, this is None.
            x: Original hidden states [sq, b, hidden_size].
            qr: Low-rank query representation [sq, b, q_lora_rank].
            attention_mask: Attention mask tensor [b, 1, sq, sk].
            attn_mask_type: Type of attention mask.
            attention_bias: Optional attention bias.
            packed_seq_params: Packed sequence parameters.
            index_share_carrier: Per-forward object holding cross-layer top-k state.

        Returns:
            output: Output tensor [sq, b, hidden_size]
        """
        sq = query.size(0)

        topk_holder = (
            get_dsa_index_share_topk_holder(
                packed_seq_params, index_share_carrier, self.skip_topk, self.layer_number,
                self.source_layer
            )
            if self.index_share
            else None
        )

        if self.skip_topk:
            # ===================================
            # Reuse top-k indices from the source computing layer (IndexShare).
            # This layer owns no indexer weights, so it also contributes no indexer loss --
            # matching HF, where shared layers have no indexer parameters at all.
            # ===================================
            if self.source_layer not in topk_holder:
                raise RuntimeError(
                    "DSA index-share skip layer "
                    f"(layer_number={self.layer_number}) needs top-k indices from source "
                    f"computing layer {self.source_layer}, but that layer did not run before "
                    "it in this pipeline stage. Cross-PP top-k sharing is not supported. "
                    "Ensure every pipeline stage starts on a computing layer "
                    f"(dsa_indexer_topk_freq={self.index_topk_freq}, "
                    f"dsa_indexer_skip_topk_offset={self.index_skip_topk_offset}). "
                    f"Holder has layers {sorted(topk_holder)}."
                )
            index_scores = None
            topk_indices = topk_holder[self.source_layer]
        else:
            # Detach x and qr to prevent gradients of indexer from flowing back to the main model.
            x = x.detach()
            qr = qr.detach()

            # ===================================
            # Get index scores and top-k indices
            # ===================================
            (
                index_scores,  # [s / TP, topk]
                topk_indices  # [s / TP, topk]
            ) = self.indexer(
                x, qr, packed_seq_params=packed_seq_params
            )

        if topk_holder is not None and not self.skip_topk:
            # Publish for the skip layers that follow in this pipeline stage. topk_indices is
            # [s/TP, topk] with TP-sharded query rows and global KV indices, and every layer in
            # the stage shares the same TP group and chunk offset, so consumers can reuse it
            # verbatim.
            topk_holder[self.layer_number] = topk_indices

        # ===================================
        # Run sparse attention kernel
        # ===================================
        is_thd = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
        if self.use_dsa_sp_first:
            # query is already chunked [S/TP, B, H, D]
            chunk_query = query
        elif is_thd:
            chunk_query = all_to_all_hp2sp_with_padding(query.unsqueeze(1)).squeeze(1)
        else:
            # query: [S, B, H/TP, D] -> [S/TP, B, H, D] via All-to-All
            chunk_query = all_to_all_hp2sp_with_padding(query)

        #pad 0 for dim(2)
        if self.num_attention_heads < self.num_attention_heads_padded:
            pad_size = self.num_attention_heads_padded - self.num_attention_heads
            chunk_query = F.pad(chunk_query, [0, 0, 0, pad_size])  # [.., H, D] -> [.., 128, D]

        chunk_sq = chunk_query.size(0)
        offset = self.pg_collection.tp.rank() * chunk_sq
        chunk = get_decoder_chunk()
        if chunk is not None:
            offset += chunk.start

        output, p_out = self.sparse_attention(
            chunk_query,
            key,
            (topk_indices if is_thd else topk_indices.unsqueeze(0)).int(),
            offset,
            attn_mask_type=attn_mask_type,
            packed_seq_params=packed_seq_params,
            return_p_out=True,
            attn_sink=self.attn_sink,
        )

        # Unpad output head dim back to original
        if self.num_attention_heads < self.num_attention_heads_padded:
            output = output[..., :self.num_attention_heads, :]
            p_out = p_out[:, :self.num_attention_heads, :]

        # ===================================
        # Attach indexer loss
        # ===================================
        # Skip layers own no indexer weights, so they have no index_scores and contribute no
        # indexer loss -- matching HF, where shared layers carry no indexer parameters.
        if self.training and torch.is_grad_enabled() and not self.skip_topk:
            # Compute KL divergence loss between indexer scores and true attention scores
            indexer_loss_coeff = getattr(self.config, 'dsa_indexer_loss_coeff', 0.0)

            with torch.no_grad():
                main_attn_probs = triton_attn_dist(p_out, self.softmax_scale)  # [seq / TP, topk]

            index_attn_probs = torch.softmax(index_scores, dim=-1)  # [seq / TP, topk]

            loss = F.kl_div(
                (index_attn_probs + 1e-10).log(),
                main_attn_probs + 1e-10,
                reduction="none" if chunk is not None and chunk.row_valid is not None else "sum",
            )
            if chunk is not None and chunk.row_valid is not None:
                valid = chunk.row_valid[offset:offset + chunk_sq]
                loss = loss.masked_fill(~valid[:, None], 0).sum()
                loss_norm = chunk.row_valid.sum().clamp_min(1)
            elif chunk is not None:
                loss_norm = chunk.sequence_length
            elif self.use_dsa_sp_first:
                loss_norm = sq * self.pg_collection.tp.size()
            else:
                loss_norm = sq
            indexer_loss = indexer_loss_coeff * loss / loss_norm
            indexer_loss = reduce_from_tensor_model_parallel_region(indexer_loss)

            # Save indexer loss for logging
            if indexer_loss_coeff > 0:
                DSAIndexerLossLoggingHelperFused.save_loss_to_tracker(
                    loss=indexer_loss,
                    layer_number=self.layer_number,
                    num_layers=self.config.num_layers + (self.config.mtp_num_layers or 0),
                )

            # Attach loss to output
            output = DSAIndexerLossAutoScaler.apply(output, indexer_loss)

        if not self.use_dsa_sp_first:
            if is_thd:
                # thd format: [t, h, d] -> [t, 1, h, d] to get [s_local, b=1, h, d]
                # Use all_to_all_sp2hp_with_padding directly (seq-first layout)
                # instead of gather_sequence_and_scatter_heads (which expects batch-first
                # and does transpose(0,1), incorrectly swapping seq and batch dims)
                output = output.unsqueeze(1)  # [t, h, d] -> [t, 1, h, d]
                output = all_to_all_sp2hp_with_padding(output)  # [S, 1, h/TP, d]
                output = output.squeeze(1)  # [S, 1, h/TP, d] -> [S, h/TP, d]
            else:
                output = gather_sequence_and_scatter_heads(output)

        return output if is_thd else output.transpose(0, 1).contiguous()
