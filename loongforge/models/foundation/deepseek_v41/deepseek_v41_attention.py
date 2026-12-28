# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause AND MIT
# Adapted portions from NVIDIA Megatron-LM. See NOTICE.deepseek_v41.

"""MCore sparse attention with shared CSA2 state for DeepSeek-V4.1-Flash."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Optional

import torch
from megatron.core.models.common.embeddings.yarn_rotary_pos_embedding import (
    _yarn_find_correction_range,
    _yarn_linear_ramp_mask,
)
from megatron.core.transformer.experimental_attention_variant.csa import (
    _pool_compressor_values,
    get_window_topk_idxs,
    unfused_compressed_sparse_attn,
)
from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
    _GroupedOutputProjection,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.tensor_parallel.layers import set_tensor_model_parallel_attributes
from megatron.core.tensor_parallel.mappings import copy_to_tensor_model_parallel_region
from megatron.core.utils import get_pg_size
from torch import nn
from torch.utils.checkpoint import checkpoint

from .deepseek_v41_linear import linear_output, local_linear, projection_builders


@dataclass(frozen=True)
class DeepseekV41AttentionState:
    """Immutable state shared by all layers in one model forward."""

    compressed_kv: torch.Tensor | None = None
    compressed_latent: torch.Tensor | None = None
    compressed_positions: torch.Tensor | None = None
    compressed_valid: torch.Tensor | None = None
    compressed_sequence_ids: torch.Tensor | None = None
    compression_ratio: int = 0
    index_keys: torch.Tensor | None = None
    topk_indices: torch.Tensor | None = None
    candidates: torch.Tensor | None = None


def _power_of_two_ceiling(value: torch.Tensor) -> torch.Tensor:
    """Round positive FP32 values to the next exactly represented power of two."""
    bits = value.contiguous().float().view(torch.int32)
    exponent = (bits >> 23) & 255
    has_mantissa = (bits & ((1 << 23) - 1)) != 0
    return ((exponent + has_mantissa.to(torch.int32)) << 23).view(torch.float32)


def _fake_quantize(values: torch.Tensor, *, format: str, block_size: int) -> torch.Tensor:
    """Apply the released cache quantization boundary with a STE gradient."""
    padding = -values.shape[-1] % block_size
    if padding:
        padded = torch.nn.functional.pad(values, (0, padding))
        return _fake_quantize(padded, format=format, block_size=block_size)[..., : values.shape[-1]]

    grouped = values.float().unflatten(-1, (-1, block_size))
    maximum = grouped.abs().amax(-1, keepdim=True)
    if format == "fp8":
        scale = _power_of_two_ceiling(maximum.clamp_min(1e-4) / 448.0)
        rounded = (grouped / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    else:
        if format == "nvfp4":
            scale = (maximum.clamp_min(6 * 2**-9) / 6).to(torch.float8_e4m3fn).float()
        elif format == "mxfp4":
            scale = _power_of_two_ceiling(maximum.clamp_min(6 * 2**-126) / 6)
        else:
            raise ValueError(f"Unsupported DeepSeek-V4.1 cache format: {format}")
        normalized = (grouped / scale).clamp(-6.0, 6.0)
        magnitude = normalized.abs()
        midpoints = magnitude.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
        levels = magnitude.new_tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        lower = torch.bucketize(magnitude, midpoints)
        ties = magnitude == midpoints[lower.clamp_max(6)]
        selected = lower + (ties & (lower % 2 == 1)).to(lower.dtype)
        rounded = torch.copysign(levels[selected], normalized)
    dequantized = rounded.mul(scale).flatten(-2).to(values.dtype)
    return values + (dequantized - values).detach()


# Match the Bridge V4.1 budget for per-head scores, gathered KV and stable sorting.
_SCORE_CHUNK_BYTES = 256 << 20


def _stable_topk(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the ``k`` largest scores per row, breaking ties toward the lower index.

    Adapted from the stable top-k in NVIDIA Megatron-LM
    ``megatron/bridge/models/deepseek/deepseek_v41/modeling/ops.py`` (BSD-3-Clause).
    ``torch.topk`` leaves ties to the backend, while rectified indexer scores tie at
    zero routinely. Rows are sorted in chunks to bound the sort temporary; each narrow
    slice is cloned because a slice would otherwise retain its full sorted chunk.

    Args:
        scores: ``[..., sequence, positions]``.
        k: Entries to keep per query, at most ``positions``.

    Returns:
        Values and int64 indices, both ``[..., sequence, min(k, positions)]``, best
        first; equal scores keep the lower index first.
    """
    row_bytes = max(scores[..., :1, :].numel() * (scores.element_size() + 8), 1)
    chunk = max(1, _SCORE_CHUNK_BYTES // row_bytes)
    values, indices = [], []
    for start in range(0, scores.size(-2), chunk):
        ordered = scores[..., start : start + chunk, :].sort(dim=-1, descending=True, stable=True)
        values.append(ordered.values[..., :k].clone())
        indices.append(ordered.indices[..., :k].clone())
    if not values:
        empty = scores[..., :k]
        return empty, torch.zeros_like(empty, dtype=torch.long)
    return torch.cat(values, dim=-2), torch.cat(indices, dim=-2)


def _sparse_attention(
    query: torch.Tensor, kv: torch.Tensor, sink: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """Run MCore CSA in query chunks without retaining expanded KV for backward."""
    batch, length, heads, dim = query.shape
    # MCore gathers KV per query and performs the unfused attention in FP32.
    per_query = batch * indices.size(-1) * (dim + 4 * heads) * 4
    chunk = max(1, _SCORE_CHUNK_BYTES // max(1, per_query))
    query = query.transpose(0, 1)
    kv = kv.transpose(0, 1)
    scale = dim**-0.5
    if length <= chunk:
        return unfused_compressed_sparse_attn(query, kv, sink, indices, scale)

    outputs = []
    for start in range(0, length, chunk):
        args = (query[start : start + chunk], kv, sink, indices[:, start : start + chunk], scale)
        if torch.is_grad_enabled():
            output = checkpoint(unfused_compressed_sparse_attn, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            output = unfused_compressed_sparse_attn(*args)
        outputs.append(output)
    return torch.cat(outputs, dim=0)


class DeepseekV41RMSNorm(nn.Module):
    """Normalize attention and residual streams in FP32 before casting back."""

    def __init__(
        self,
        hidden_size: int,
        eps: float,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        value = hidden_states.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return (value * self.weight.float()).to(hidden_states.dtype)


def _apply_rope(values: torch.Tensor, frequencies: torch.Tensor, *, inverse: bool = False):
    rotary_dim = frequencies.shape[-1] * 2
    pairs = torch.view_as_complex(values[..., -rotary_dim:].float().unflatten(-1, (-1, 2)).contiguous())
    if values.ndim == 4:
        frequencies = frequencies.unsqueeze(2)
    if inverse:
        frequencies = frequencies.conj()
    rotated = torch.view_as_real(pairs * frequencies).flatten(-2).to(values.dtype)
    output = values.clone(memory_format=torch.contiguous_format)
    output[..., -rotary_dim:] = rotated
    return output


class DeepseekV41Attention(nn.Module):
    """Full/Reuse/Reindex CSA2 with the released causal selection contract."""

    def __init__(
        self,
        config,
        layer_idx: int,
        backend,
        *,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.pg_collection = pg_collection
        self.compress_ratio = config.csa_compress_ratios[layer_idx]
        self.is_kv_source = layer_idx in config.kv_source_layer_ids
        self.is_index_source = layer_idx in config.index_source_layer_ids
        self.num_heads = config.num_attention_heads
        self.tp_size = get_pg_size(pg_collection.tp) if pg_collection is not None else 1
        if self.num_heads % self.tp_size:
            raise ValueError("DeepSeek-V4.1 attention heads must divide tensor parallel size")
        if config.o_groups % self.tp_size:
            raise ValueError("DeepSeek-V4.1 output groups must divide tensor parallel size")
        if config.index_n_heads % self.tp_size:
            raise ValueError("DeepSeek-V4.1 index heads must divide tensor parallel size")
        self.num_local_heads = self.num_heads // self.tp_size
        self.num_local_groups = config.o_groups // self.tp_size
        self.index_local_heads = config.index_n_heads // self.tp_size
        self.head_dim = config.v_head_dim
        self.o_groups = config.o_groups
        self.o_lora_rank = config.o_lora_rank

        replicated, column, row = projection_builders(config, backend, pg_collection.tp)
        self.linear_q_down_proj = replicated(config.hidden_size, config.q_lora_rank)
        self.linear_q_up_proj = column(config.q_lora_rank, config.num_attention_heads * config.v_head_dim)
        self.linear_kv_proj = replicated(config.hidden_size, config.v_head_dim)
        self.linear_proj = row(
            config.o_groups * config.o_lora_rank, config.hidden_size, init_method=config.output_layer_init_method
        )
        self.q_layernorm = DeepseekV41RMSNorm(config.q_lora_rank, config.layernorm_epsilon, config.params_dtype)
        # The column projection already sums the full-sequence input gradient.
        self.q_layernorm.weight.average_gradients_across_tp_domain = True
        self.kv_layernorm = DeepseekV41RMSNorm(config.v_head_dim, config.layernorm_epsilon, config.params_dtype)
        self.attn_sink = nn.Parameter(torch.zeros(self.num_local_heads, dtype=torch.float32))
        mark_keep_in_fp32(self.attn_sink)
        set_tensor_model_parallel_attributes(
            self.attn_sink,
            is_parallel=True,
            dim=0,
            stride=1,
        )

        group_input = self.num_local_heads * config.v_head_dim // self.num_local_groups
        self.linear_o_group_proj = nn.Parameter(
            torch.empty(
                self.num_local_groups * config.o_lora_rank,
                group_input,
                dtype=config.params_dtype,
            )
        )
        set_tensor_model_parallel_attributes(
            self.linear_o_group_proj,
            is_parallel=True,
            dim=0,
            stride=1,
        )
        config.init_method(self.linear_o_group_proj)

        self.compressor_wkv = None
        self.compressor_wgate = None
        self.compressor_norm = None
        if self.is_kv_source and self.compress_ratio:
            compressor = partial(local_linear, config=config, init_method=config.init_method)
            self.compressor_wkv = compressor(config.hidden_size, config.v_head_dim)
            self.compressor_norm = DeepseekV41RMSNorm(config.v_head_dim, config.layernorm_epsilon, config.params_dtype)
            if self.compress_ratio > 1:
                self.compressor_wgate = compressor(config.hidden_size, config.v_head_dim)

        self.indexer_wq_b = None
        self.indexer_wk = None
        self.indexer_k_norm = None
        self.indexer_weights_proj = None
        if self.is_index_source:
            self.indexer_wq_b = column(config.q_lora_rank, config.index_n_heads * config.index_head_dim)
            self.indexer_weights_proj = column(config.hidden_size, config.index_n_heads)
            if self.is_kv_source and self.compress_ratio:
                self.indexer_wk = replicated(config.v_head_dim, config.index_head_dim)
                self.indexer_k_norm = DeepseekV41RMSNorm(
                    config.index_head_dim, config.layernorm_epsilon, config.params_dtype
                )
            for module in (
                self.indexer_wq_b,
                self.indexer_wk,
                self.indexer_k_norm,
                self.indexer_weights_proj,
            ):
                if module is not None:
                    module.requires_grad_(False)

    def _rotations(self, positions: torch.Tensor) -> torch.Tensor:
        compressed = self.compress_ratio
        dim = self.config.qk_rope_head_dim
        theta = self.config.compress_rope_theta if compressed else self.config.rotary_base
        frequencies = 1.0 / (theta ** (torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) / dim))
        if compressed and self.config.rope_type == "yarn":
            low, high = _yarn_find_correction_range(
                self.config.beta_fast, self.config.beta_slow, dim, theta, self.config.original_max_position_embeddings
            )
            ramp = _yarn_linear_ramp_mask(low, high, dim // 2, positions.device)
            frequencies = frequencies / self.config.rotary_scaling_factor * ramp + frequencies * (1 - ramp)
        angles = positions.float().unsqueeze(-1) * frequencies
        return torch.polar(torch.ones_like(angles), angles)

    def _compress(self, hidden_states: torch.Tensor):
        ratio = self.compress_ratio
        length = hidden_states.shape[1] // ratio * ratio
        values = hidden_states[:, :length]
        if ratio == 1:
            return self.compressor_norm(self.compressor_wkv(values))
        # As in Bridge, only the gated compression math needs FP32.
        with torch.autocast(device_type=values.device.type, enabled=False):
            values = values.float()
            projected = nn.functional.linear(values, self.compressor_wkv.weight.float())
            scores = nn.functional.linear(values, self.compressor_wgate.weight.float())
        # Core pools along dimension 1. Fold each non-overlapping group into the batch.
        groups = (hidden_states.size(0), length // ratio)
        shape = (-1, ratio, self.head_dim)
        pooled = _pool_compressor_values(
            projected.reshape(shape), scores.reshape(shape), hidden_states.dtype
        ).unflatten(0, groups)
        return self.compressor_norm(pooled)

    @torch.no_grad()
    def _update_index(
        self,
        state: DeepseekV41AttentionState,
        q_latent: torch.Tensor,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        rotations: torch.Tensor,
    ) -> DeepseekV41AttentionState:
        if not self.is_index_source:
            return state
        if state.compressed_latent is None or state.compressed_positions is None:
            raise ValueError("DeepSeek-V4.1 indexer requires a preceding Full CSA2 source")
        query = linear_output(self.indexer_wq_b(q_latent)).view(
            q_latent.shape[0],
            q_latent.shape[1],
            self.index_local_heads,
            self.config.index_head_dim,
        )
        query = _apply_rope(query, rotations)
        if self.config.attention_fake_quant:
            query = _fake_quantize(query, format="mxfp4", block_size=32)
        keys = state.index_keys
        if keys is None or self.is_kv_source:
            keys = linear_output(self.indexer_wk(state.compressed_latent))
            keys = self.indexer_k_norm(keys)
            keys = _apply_rope(keys, rotations[:, : keys.size(1) * self.compress_ratio : self.compress_ratio])
            if self.config.attention_fake_quant:
                keys = _fake_quantize(keys, format="mxfp4", block_size=32)
        weights = linear_output(self.indexer_weights_proj(hidden_states))
        weights = weights * (self.config.index_head_dim**-0.5 * self.config.index_n_heads**-0.5)
        # Bridge keeps indexer scores in the model dtype before stable selection.
        batch, length, heads, _ = query.shape
        per_query = batch * heads * keys.size(1) * query.element_size()
        chunk = max(1, _SCORE_CHUNK_BYTES // max(1, per_query))
        scores = query.new_empty(batch, length, keys.size(1))
        for start in range(0, length, chunk):
            rows = slice(start, start + chunk)
            per_head = torch.einsum("bshd,bkd->bshk", query[:, rows], keys).relu_()
            scores[:, rows] = (per_head * weights[:, rows].unsqueeze(-1)).sum(dim=2)
        if self.tp_size > 1:
            torch.distributed.all_reduce(scores, group=self.pg_collection.tp)
        visible = state.compressed_positions.unsqueeze(1) + state.compression_ratio - 1 <= position_ids.unsqueeze(-1)
        visible = visible & state.compressed_valid.unsqueeze(1)
        scores.masked_fill_(~visible, float("-inf"))

        candidates = state.candidates
        if self.layer_idx == self.config.candidate_source_layer_id:
            block_size = self.config.candidate_block_size
            blocks = (scores.shape[-1] + block_size - 1) // block_size
            padded = scores.new_full((*scores.shape[:2], blocks * block_size), float("-inf"))
            padded[..., : scores.shape[-1]] = scores
            block_scores = padded.view(*scores.shape[:2], blocks, block_size).amax(-1)
            latest = ((position_ids + 1) // state.compression_ratio - 1) // block_size
            block_ids = torch.arange(blocks, device=scores.device)
            block_scores = block_scores.masked_fill(block_ids == latest.unsqueeze(-1), float("inf"))
            keep_values, keep_indices = _stable_topk(block_scores, min(self.config.candidate_topk_blocks, blocks))
            candidates = torch.zeros_like(block_scores, dtype=torch.bool)
            candidates.scatter_(-1, keep_indices, keep_values > float("-inf"))
        elif self.config.candidate_source_layer_id >= 0 and candidates is not None:
            block_ids = torch.arange(scores.shape[-1], device=scores.device) // self.config.candidate_block_size
            scores = scores.masked_fill(~candidates.gather(-1, block_ids.expand_as(scores)), float("-inf"))

        topk = min(self.config.index_topk, scores.shape[-1])
        values, indices = _stable_topk(scores, topk)
        # Put invalid (-inf) slots past every real position so valid indices stay in
        # position order and unused slots gather at the tail as -1.
        indices = torch.where(values > float("-inf"), indices, scores.shape[-1])
        selected = indices.sort(dim=-1).values
        selected = torch.where(selected < scores.shape[-1], selected, -1)
        return replace(state, index_keys=keys, topk_indices=selected, candidates=candidates)

    def _attention_indices(
        self,
        valid: torch.Tensor,
        position_ids: torch.Tensor,
        sequence_ids: torch.Tensor | None,
        state: DeepseekV41AttentionState,
    ) -> torch.Tensor:
        """Map MCore's causal window and the shared CSA2 selection to rows of [local KV, compressed KV]."""
        batch, length = valid.shape
        window = self.config.csa_window_size
        rows = torch.arange(batch, device=valid.device)[:, None, None]
        local = get_window_topk_idxs(min(window, length), batch, length, valid.device)
        # Positions count real tokens. Map the window back to physical rows even
        # when a batch has left padding or gaps between segments.
        slots = torch.arange(length, device=valid.device).expand_as(valid)
        tokens = slots.masked_fill(~valid, length).sort(dim=1).values
        logical = (valid.cumsum(1) - 1).clamp_min(0)
        local = local[rows.squeeze(-1), logical]
        keys = tokens[rows, local.clamp_min(0)].clamp_max(length - 1)
        distance = position_ids.unsqueeze(-1) - position_ids[rows, keys]
        keep = (local >= 0) & valid.unsqueeze(-1) & (distance >= 0) & (distance < window)
        if sequence_ids is not None:
            keep &= sequence_ids[rows, keys] == sequence_ids.unsqueeze(-1)
        local = keys.masked_fill(~keep, -1)
        if not self.compress_ratio:
            return local

        # Every KV source is an index source. The shared top-k already encodes
        # causal visibility and invalid groups as -1.
        selected = state.topk_indices
        keep = selected >= 0
        if sequence_ids is not None and state.compressed_sequence_ids is not None:
            keep &= state.compressed_sequence_ids[rows, selected.clamp_min(0)] == sequence_ids.unsqueeze(-1)
        return torch.cat((local, (selected + length).masked_fill(~keep, -1)), dim=-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        state: DeepseekV41AttentionState,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        sequence_ids: torch.Tensor | None = None,
        vision_token_types: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, DeepseekV41AttentionState]:
        if hidden_states.ndim != 3:
            raise ValueError("DeepSeek-V4.1 attention expects [batch, sequence, hidden]")
        batch, sequence, _ = hidden_states.shape
        valid = (
            torch.ones(batch, sequence, dtype=torch.bool, device=hidden_states.device)
            if attention_mask is None
            else attention_mask.bool()
        )
        q_latent = self.q_layernorm(linear_output(self.linear_q_down_proj(hidden_states)))
        query = linear_output(self.linear_q_up_proj(q_latent)).view(
            batch, sequence, self.num_local_heads, self.head_dim
        )
        current_kv = self.kv_layernorm(linear_output(self.linear_kv_proj(hidden_states)))
        rotations = self._rotations(position_ids)
        query = _apply_rope(query, rotations)
        local_kv = _apply_rope(current_kv, rotations)
        if self.config.attention_fake_quant:
            local_kv = _fake_quantize(local_kv, format="fp8", block_size=32)

        next_state = state
        if self.compress_ratio and self.is_kv_source:
            compressed_latent = self._compress(hidden_states)
            length = compressed_latent.size(1) * self.compress_ratio
            group_starts = slice(0, length, self.compress_ratio)
            compressed_rotations = rotations[:, group_starts]
            compressed_kv = _apply_rope(compressed_latent, compressed_rotations)
            if self.config.attention_fake_quant:
                compressed_kv = _fake_quantize(compressed_kv, format="nvfp4", block_size=16)
            compressed_valid = valid[:, :length].view(batch, -1, self.compress_ratio).all(-1)
            next_state = DeepseekV41AttentionState(
                compressed_kv=compressed_kv,
                compressed_latent=compressed_latent,
                compressed_positions=position_ids[:, group_starts],
                compressed_valid=compressed_valid,
                compressed_sequence_ids=(None if sequence_ids is None else sequence_ids[:, group_starts]),
                compression_ratio=self.compress_ratio,
            )
        if self.compress_ratio:
            if next_state.compressed_kv is None or next_state.compression_ratio != self.compress_ratio:
                raise ValueError(f"DeepSeek-V4.1 layer {self.layer_idx} has no matching CSA2 source state")
            next_state = self._update_index(next_state, q_latent, hidden_states, position_ids, rotations)

        kv = local_kv
        if self.compress_ratio:
            kv = torch.cat((kv, next_state.compressed_kv), dim=1)
        # The shared KV projection is replicated on every TP rank. Preserve
        # that forward value while reducing its gradient across TP ranks.
        kv = copy_to_tensor_model_parallel_region(
            kv,
            group=self.pg_collection.tp,
        )
        indices = self._attention_indices(valid, position_ids, sequence_ids, next_state)
        attended = _sparse_attention(query, kv, self.attn_sink, indices)
        attended = attended.transpose(0, 1).reshape_as(query)
        attended = _apply_rope(attended, rotations, inverse=True)
        attended = _GroupedOutputProjection.apply(attended.flatten(2), self.linear_o_group_proj, self.num_local_groups)
        output = linear_output(self.linear_proj(attended.contiguous()))
        return output.masked_fill(~valid.unsqueeze(-1), 0), next_state
