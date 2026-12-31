# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Portable transformer blocks for diffusion conditioned on vision-language tokens."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from ...geometry.spec import GeometrySpec
    from ...spec.arch import ArchSpec
    from ..conditions import ConditionSpec
    from ..spec import StreamSpec


class CategorySpecificLinear(nn.Module):
    """One weight matrix and bias per category, selected independently for each row."""

    def __init__(self, num_categories: int, input_dim: int, hidden_dim: int):
        super().__init__()
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x: Tensor, ids: Tensor) -> Tensor:
        return torch.bmm(x, self.W[ids]) + self.b[ids, None]


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories: int, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x: Tensor, ids: Tensor) -> Tensor:
        return self.layer2(F.relu(self.layer1(x, ids)), ids)


class CategoryActionEncoder(nn.Module):
    """Concatenate a sine-first time code to each projected action."""

    def __init__(self, categories: int, action_dim: int, width: int):
        super().__init__()
        self.W1 = CategorySpecificLinear(categories, action_dim, width)
        self.W2 = CategorySpecificLinear(categories, 2 * width, width)
        self.W3 = CategorySpecificLinear(categories, width, width)

    def forward(self, actions: Tensor, timestep: Tensor, ids: Tensor) -> Tensor:
        x = self.W1(actions, ids)
        half = x.shape[-1] // 2
        exponent = -torch.arange(half, device=x.device, dtype=torch.float32) * (math.log(10000.) / half)
        angle = timestep.float()[:, None] * exponent.exp()
        code = torch.cat((angle.sin(), angle.cos()), dim=-1).to(x.dtype)
        x = self.W2(torch.cat((x, code[:, None].expand_as(x)), dim=-1), ids)
        return self.W3(x * x.sigmoid(), ids)


class _TimeMLP(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.linear_1 = nn.Linear(256, width)
        self.linear_2 = nn.Linear(width, width)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class TimestepEncoder(nn.Module):
    """Cosine-first encoding with 128 frequencies including the 1/10000 endpoint."""

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.timestep_embedder = _TimeMLP(embedding_dim)

    def forward(self, timestep: Tensor) -> Tensor:
        index = torch.arange(128, device=timestep.device, dtype=torch.float32)
        angle = timestep.float()[:, None] * (-math.log(10000.) * index / 127).exp()
        code = torch.cat((angle.cos(), angle.sin()), dim=-1)
        return self.timestep_embedder(code.to(self.timestep_embedder.linear_1.weight.dtype))


class AdaLayerNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.linear = nn.Linear(width, 2 * width)
        self.norm = nn.LayerNorm(width, elementwise_affine=False)

    def forward(self, x: Tensor, temb: Tensor) -> Tensor:
        scale, shift = self.linear(F.silu(temb)).chunk(2, dim=-1)
        return self.norm(x) * (1 + scale[:, None]) + shift[:, None]


class _Positions(nn.Module):
    def __init__(self, width: int, length: int):
        super().__init__()
        rates = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.) / width))
        angle = torch.arange(length)[:, None] * rates
        self.register_buffer("pe", torch.stack((angle.sin(), angle.cos()), dim=-1).reshape(1, length, width))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.pe[:, :x.shape[1]]


class _Attention(nn.Module):
    def __init__(self, width: int, heads: int, context: int, dropout: float, kernel: Callable):
        super().__init__()
        self.heads = heads
        self.kernel = kernel
        self.to_q = nn.Linear(width, width)
        self.to_k = nn.Linear(context, width)
        self.to_v = nn.Linear(context, width)
        self.to_out = nn.Sequential(nn.Linear(width, width), nn.Dropout(dropout))

    def forward(self, x: Tensor, context: Tensor, mask: Tensor | None) -> Tensor:
        def split(value: Tensor) -> Tensor:
            return value.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        query = split(self.to_q(x))
        key, value = split(self.to_k(context)), split(self.to_v(context))
        valid = None if mask is None else mask[:, None, None, :]
        result = self.kernel(query, key, value, attn_mask=valid, dropout_p=0.0, is_causal=False)
        return self.to_out(result.transpose(1, 2).flatten(2))


class _GeluProjection(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.proj = nn.Linear(width, 4 * width)

    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(self.proj(x), approximate="tanh")


class _FeedForward(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(_GeluProjection(width), nn.Dropout(dropout),
                                 nn.Linear(4 * width, width), nn.Dropout(dropout))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class BasicTransformerBlock(nn.Module):
    """One attention residual followed by one feed-forward residual."""

    def __init__(self, width: int, heads: int, *, context: int | None = None, adaptive: bool = False,
                 dropout: float = 0., positions: int = 0, kernel: Callable = F.scaled_dot_product_attention):
        super().__init__()
        self.pos_embed = _Positions(width, positions) if positions else nn.Identity()
        self.norm1 = AdaLayerNorm(width) if adaptive else nn.LayerNorm(width)
        self.attn1 = _Attention(width, heads, context or width, dropout, kernel)
        self.norm3 = nn.LayerNorm(width, elementwise_affine=not adaptive)
        self.ff = _FeedForward(width, dropout)
        self.final_dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, context: Tensor | None = None, mask: Tensor | None = None,
                temb: Tensor | None = None) -> Tensor:
        hidden = self.norm1(x) if temb is None else self.norm1(x, temb)
        hidden = self.pos_embed(hidden)
        x = self.final_dropout(self.attn1(hidden, hidden if context is None else context, mask)) + x
        return self.ff(self.norm3(x)) + x


class SelfAttentionTransformer(nn.Module):
    def __init__(self, width: int, heads: int, depth: int, dropout: float,
                 kernel: Callable = F.scaled_dot_product_attention):
        super().__init__()
        self.transformer_blocks = nn.ModuleList(
            BasicTransformerBlock(width, heads, dropout=dropout, kernel=kernel) for _ in range(depth))

    def forward(self, x: Tensor) -> Tensor:
        x = x.contiguous()
        for block in self.transformer_blocks:
            x = block(x)
        return x


class VlConditionEncoder(nn.Module):
    def __init__(self, *, spec: ConditionSpec, geometry: GeometrySpec, world: ArchSpec,
                 heads: int, depth: int, dropout: float, normalize: bool = True,
                 kernel: Callable = F.scaled_dot_product_attention):
        super().__init__()
        if not spec.width or heads <= 0 or spec.width % heads or depth < 0:
            raise ValueError("Condition width must divide into whole heads and depth must be nonnegative")
        self.vlln = nn.LayerNorm(spec.width) if normalize else nn.Identity()
        self.vl_self_attention = SelfAttentionTransformer(spec.width, heads, depth, dropout, kernel)

    def forward(self, x: Tensor) -> Tensor:
        return self.vl_self_attention(self.vlln(x))


class AlternateVLDiT(nn.Module):
    """Alternate masked cross-attention with unmasked self-attention."""

    def __init__(self, width: int, heads: int, depth: int, context: int, output_dim: int,
                 dropout: float, positions: int = 0, kernel: Callable = F.scaled_dot_product_attention):
        super().__init__()
        self.timestep_encoder = TimestepEncoder(width)
        self.transformer_blocks = nn.ModuleList(
            BasicTransformerBlock(width, heads, context=context if i % 2 == 0 else None,
                                  adaptive=True, dropout=dropout, positions=positions, kernel=kernel)
            for i in range(depth))
        self.norm_out = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(width, 2 * width)
        self.proj_out_2 = nn.Linear(width, output_dim)

    def forward(self, x: Tensor, features: Tensor, timestep: Tensor, masks: tuple[Tensor | None, ...]) -> Tensor:
        temb = self.timestep_encoder(timestep)
        x, features = x.contiguous(), features.contiguous()
        for block, mask in zip(self.transformer_blocks, masks, strict=True):
            x = block(x, features if mask is not None else None, mask, temb)
        shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=1)
        return self.proj_out_2(self.norm_out(x) * (1 + scale[:, None]) + shift[:, None])


class CategoryDiTStream(nn.Module):
    """Encode one state token and a chunk of actions before conditional denoising."""

    def __init__(self, *, spec: StreamSpec, geometry: GeometrySpec, world: ArchSpec,
                 categories: int, state_dim: int, hidden_size: int, max_seq_len: int,
                 history: int = 1, state_dropout: float = 0., dropout: float = 0.,
                 attend_text_every_n_blocks: int = 2, num_timestep_buckets: int = 1000,
                 kernel: Callable = F.scaled_dot_product_attention):
        super().__init__()
        width = spec.residual_width
        if width != spec.num_heads * spec.head_dim or width % 2:
            raise ValueError("DiT width must be even and match the attention width")
        if min(categories, state_dim, hidden_size, history, attend_text_every_n_blocks, num_timestep_buckets) <= 0:
            raise ValueError("DiT dimensions, category count, interval and bucket count must be positive")
        if max_seq_len < geometry.action_horizon or not 0 <= state_dropout <= 1:
            raise ValueError("Invalid position capacity or state dropout probability")
        self.history = history
        self.state_dim = state_dim
        self.state_dropout_prob = state_dropout
        self.attend_text_every_n_blocks = attend_text_every_n_blocks
        self.num_timestep_buckets = num_timestep_buckets
        self.model = AlternateVLDiT(width, spec.num_heads, spec.num_layers,
                                    world.condition(spec.cross_kv_slots[0]).width, hidden_size, dropout, kernel=kernel)
        self.state_encoder = CategorySpecificMLP(categories, state_dim * history, hidden_size, width)
        self.action_encoder = CategoryActionEncoder(categories, geometry.action_dim, width)
        self.position_embedding = nn.Embedding(max_seq_len, width)
        nn.init.normal_(self.position_embedding.weight, std=0.02)

    def encode_state(self, state: Tensor, ids: Tensor) -> Tensor:
        if state.ndim == 2:
            state = state.unsqueeze(1)
        if state.shape[1:] != (self.history, self.state_dim):
            raise ValueError("State history length or width does not match the stream")
        x = self.state_encoder(state.reshape(state.shape[0], 1, -1), ids)
        if self.training and self.state_dropout_prob:
            drop = torch.rand(x.shape[0], device=x.device) < self.state_dropout_prob
            x = x * (1 - drop[:, None, None].to(x.dtype))
        return x

    def forward(self, noisy: Tensor, time: Tensor, ids: Tensor, state: Tensor,
                features: Tensor, masks: tuple[Tensor | None, ...]) -> Tensor:
        buckets = (time * self.num_timestep_buckets).long()
        actions = self.action_encoder(noisy, buckets, ids)
        positions = torch.arange(actions.shape[1], device=actions.device)
        actions = actions + self.position_embedding(positions)[None]
        return self.model(torch.cat((state, actions), dim=1), features, buckets, masks)
