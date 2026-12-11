# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from typing import Any, Callable, Optional, Tuple
from collections import OrderedDict
import math

from ....streams.blocks.wan_dit import (
    FP32LayerNorm,
    WanDiTBlock,
    assemble_freqs_3d,
    assemble_freqs_action_fractional,
    modulate,
    rope_freqs_3d,
    sinusoidal_embedding,
)
from ....layout import SegmentRange, TokenLayout
from ....visibility.mask import AttentionPlan
from ....visibility.rules import (
    chunk_causal,
    frame_causal,
    label_edge,
    same_sample,
)
from .spec import SingleStreamSpec

try:
    from torch.nn.attention.flex_attention import flex_attention
except ImportError:
    flex_attention = None


class _TimeTextConditionEmbedder(nn.Module):
    def __init__(self, *, dim: int, freq_dim: int, text_dim: Optional[int] = None) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.time_embedder = nn.Module()
        self.time_embedder.linear_1 = nn.Linear(freq_dim, dim)
        self.time_embedder.linear_2 = nn.Linear(dim, dim)
        self.time_proj = nn.Linear(dim, dim * 6)
        if text_dim is not None:
            self.text_embedder = nn.Module()
            self.text_embedder.linear_1 = nn.Linear(text_dim, dim)
            self.text_embedder.linear_2 = nn.Linear(dim, dim)
        else:
            self.text_embedder = None

    def embed_time(self, timesteps: Tensor, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        batch, length = timesteps.shape
        projected = sinusoidal_embedding(self.freq_dim, timesteps.reshape(-1))
        projected = projected.to(dtype=self.time_embedder.linear_1.weight.dtype)
        temb = F.silu(self.time_embedder.linear_1(projected))
        temb = self.time_embedder.linear_2(temb).to(dtype=dtype)
        modulation = self.time_proj(F.silu(temb))
        return temb.reshape(batch, length, -1), modulation.reshape(batch, length, -1)

    def embed_text(self, text_emb: Tensor) -> Tensor:
        if self.text_embedder is None:
            raise RuntimeError("This condition embedder has no text_embedder")
        hidden = F.gelu(self.text_embedder.linear_1(text_emb), approximate="tanh")
        return self.text_embedder.linear_2(hidden)


class _SharedWanTrunk(nn.Module):
    def __init__(self, spec: SingleStreamSpec) -> None:
        super().__init__()
        self.spec = spec
        self.patch_size = spec.patch_size
        self.recompute_granularity = spec.recompute_granularity
        self._block_checkpoint_fn: Callable[..., Any] = torch_checkpoint

        inner_dim = spec.hidden_size
        patch_vol = math.prod(spec.patch_size)
        self.patch_embedding_mlp = nn.Linear(spec.latent_channels * patch_vol, inner_dim)
        self.action_embedder = nn.Linear(spec.action_dim, inner_dim)
        self.condition_embedder = _TimeTextConditionEmbedder(
            dim=inner_dim, freq_dim=spec.freq_dim, text_dim=spec.text_dim
        )
        self.condition_embedder_action = _TimeTextConditionEmbedder(
            dim=inner_dim, freq_dim=spec.freq_dim, text_dim=None
        )
        self.blocks = nn.ModuleList([
            WanDiTBlock(
                residual_width=inner_dim,
                num_heads=spec.num_heads,
                head_dim=spec.head_dim,
                ffn_width=spec.ffn_width,
                num_modulation_slots=6,
                cross_kv_slots=("text",),
                eps=spec.eps,
                qk_norm=True,
                cross_attn_norm=spec.cross_attn_norm,
            )
            for _ in range(spec.num_layers)
        ])
        self.norm_out = FP32LayerNorm(inner_dim, eps=spec.eps, elementwise_affine=False)
        self.output_modulation = nn.Parameter(
            torch.randn(1, 2, inner_dim) / inner_dim ** 0.5
        )
        with torch.device("cpu"):
            self._video_rope_parts = rope_freqs_3d(spec.head_dim, spec.rope_max_seq_len)
        self._rope_cache: OrderedDict[Any, Tensor] = OrderedDict()
        self._mask_cache: OrderedDict[Any, Any] = OrderedDict()

    def set_block_checkpoint_fn(self, checkpoint_fn: Callable[..., Any]) -> None:
        if not callable(checkpoint_fn):
            raise TypeError("block checkpoint implementation must be callable")
        self._block_checkpoint_fn = checkpoint_fn

    def _embed_video(self, latents: Tensor) -> Tensor:
        b, c, f, h, w = latents.shape
        pt, ph, pw = self.patch_size
        if f % pt or h % ph or w % pw:
            raise ValueError(
                f"Video latent grid {(f, h, w)} is not divisible by "
                f"patch_size={self.patch_size}"
            )
        nf, nh, nw = f // pt, h // ph, w // pw
        patches = (
            latents.reshape(b, c, nf, pt, nh, ph, nw, pw)
            .permute(0, 2, 4, 6, 1, 3, 5, 7)
            .reshape(b, nf * nh * nw, c * pt * ph * pw)
        )
        return self.patch_embedding_mlp(patches)

    def _embed_action(self, actions: Tensor) -> Tensor:
        b, c, f, h, w = actions.shape
        tokens = actions.permute(0, 2, 3, 4, 1).reshape(b, f * h * w, c)
        return self.action_embedder(tokens)

    def _time_embed(self, timesteps: Tensor, spatial_repeats: int,
                    dtype: torch.dtype, *, is_action: bool) -> Tuple[Tensor, Tensor]:
        embedder = (self.condition_embedder_action if is_action
                    else self.condition_embedder)
        temb, modulation = embedder.embed_time(timesteps, dtype)
        temb = torch.repeat_interleave(temb, spatial_repeats, dim=1)
        modulation = torch.repeat_interleave(modulation, spatial_repeats, dim=1)
        return temb, modulation.unflatten(2, (6, -1))

    def _rotary_freqs(
        self,
        batch_size: int,
        video_grid: Tuple[int, int, int],
        action_grid: Tuple[int, int, int],
        padded_length: int,
        device: torch.device,
    ) -> Tensor:
        key = (batch_size, video_grid, action_grid, padded_length, str(device))
        cached = self._rope_cache.get(key)
        if cached is not None:
            self._rope_cache.move_to_end(key)
            return cached
        video_one = assemble_freqs_3d(self._video_rope_parts, video_grid).to(device)
        action_one = assemble_freqs_action_fractional(
            self.spec.head_dim, action_grid[0], action_grid[1], action_grid[2],
            device=device,
        )
        video_batched = video_one.repeat(batch_size, 1, 1)
        action_batched = action_one.repeat(batch_size, 1, 1)
        parts = [video_batched, video_batched, action_batched, action_batched]
        if padded_length:
            parts.append(video_one.new_zeros((padded_length, 1, video_one.shape[-1])))
        freqs = torch.cat(parts, dim=0)
        if len(self._rope_cache) >= 64:
            self._rope_cache.popitem(last=False)
        self._rope_cache[key] = freqs
        return freqs

    def _token_layout(
        self,
        latent_shape: Tuple[int, ...],
        action_shape: Tuple[int, ...],
        padded_length: int,
        chunk_size: int,
        device: torch.device,
    ) -> TokenLayout:
        """Label/segment table for the 4-segment packed single-stream sequence."""
        batch, _, latent_frames, latent_height, latent_width = latent_shape
        _, _, action_frames, action_height, action_width = action_shape
        pt, ph, pw = self.patch_size
        latent_tokens = (
            (latent_frames // pt) * (latent_height // ph) * (latent_width // pw)
        )
        action_tokens = action_frames * action_height * action_width

        sample_ids = torch.cat(
            [torch.arange(batch).repeat_interleave(latent_tokens)] * 2
            + [torch.arange(batch).repeat_interleave(action_tokens)] * 2
        )
        latent_frame_ids = (
            torch.arange(latent_frames)
            .view(1, -1, 1, 1)
            .expand(batch, -1, latent_height // ph, latent_width // pw)
            .flatten()
        )
        action_frame_ids = (
            torch.arange(action_frames)
            .view(1, -1, 1, 1)
            .expand(batch, -1, action_height, action_width)
            .flatten()
        )
        # Video chunks are even, action chunks odd: the interleaved order the
        # chunk-causal / sliding-window rules read.
        chunk_ids = torch.cat(
            [latent_frame_ids.div(chunk_size, rounding_mode="floor") * 2] * 2
            + [action_frame_ids.div(chunk_size, rounding_mode="floor") * 2 + 1] * 2
        )
        noise_ids = torch.cat([
            torch.zeros_like(latent_frame_ids),
            torch.ones_like(latent_frame_ids),
            torch.zeros_like(action_frame_ids),
            torch.ones_like(action_frame_ids),
        ])
        if padded_length:
            sample_ids = F.pad(sample_ids, (0, padded_length), value=-1)
            chunk_ids = F.pad(chunk_ids, (0, padded_length), value=-1)
            noise_ids = F.pad(noise_ids, (0, padded_length), value=-1)

        lv = batch * latent_tokens
        la = batch * action_tokens
        segments = [
            SegmentRange("video_noisy", 0, lv),
            SegmentRange("video_cond", lv, 2 * lv),
            SegmentRange("action_noisy", 2 * lv, 2 * lv + la),
            SegmentRange("action_cond", 2 * lv + la, 2 * lv + 2 * la),
        ]
        if padded_length:
            segments.append(SegmentRange("pad", 2 * lv + 2 * la,
                                         2 * lv + 2 * la + padded_length))
        return TokenLayout(segments=tuple(segments), labels={
            "sample_id": sample_ids.to(device),
            "chunk": chunk_ids.to(device),
            "frame": chunk_ids.to(device),
            "noise": noise_ids.to(device),
        })

    def _self_mask(
        self,
        latent_shape: Tuple[int, ...],
        action_shape: Tuple[int, ...],
        padded_length: int,
        chunk_size: int,
        window_size: int,
        device: torch.device,
    ) -> Any:
        backend = self.spec.attention_backend
        key = (backend, latent_shape, action_shape, padded_length,
               chunk_size, window_size, str(device))
        cached = self._mask_cache.get(key)
        if cached is not None:
            self._mask_cache.move_to_end(key)
            return cached
        if backend == "flex" and flex_attention is None:
            raise RuntimeError(
                "attention_backend='flex' requires torch.nn.attention.flex_attention"
            )
        layout = self._token_layout(
            latent_shape, action_shape, padded_length, chunk_size, device,
        )
        clean_causal = label_edge("noise", [1], [1]) & chunk_causal()
        noise_to_clean = (label_edge("noise", [1], [0]) & chunk_causal()
                          & ~frame_causal(window=1))
        noise_self = label_edge("noise", [0], [0]) & frame_causal(window=1)
        window = frame_causal(window=window_size + 1)
        visibility = (
            same_sample() & (clean_causal | noise_to_clean | noise_self) & window
        )
        key_valid = (layout.labels_of("sample_id") >= 0).unsqueeze(0)
        plan = AttentionPlan.from_visibility(visibility, layout, key_valid=key_valid)
        if backend == "flex":
            result = plan.materialize("flex", block_size=64)
        else:
            result = plan.dense_bool()
        if len(self._mask_cache) >= 256:
            self._mask_cache.popitem(last=False)
        self._mask_cache[key] = result
        return result

    def _run_block(
        self,
        block: WanDiTBlock,
        hidden: Tensor,
        text_hidden: Tensor,
        modulation: Tensor,
        freqs: Tensor,
        self_mask: Any,
    ) -> Tensor:
        mod = block.combine_modulation(modulation)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            mod.unbind(dim=-2)
        )
        qkv = block.attention_io(
            hidden, shift_msa=shift_msa, scale_msa=scale_msa, freqs=freqs
        )
        q = qkv.q.transpose(1, 2)
        k = qkv.k.transpose(1, 2)
        v = qkv.v.transpose(1, 2)
        if self.spec.attention_backend == "flex":
            attn_out = flex_attention(q, k, v, block_mask=self_mask).transpose(1, 2)
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=self_mask
            ).transpose(1, 2)
            row_valid = self_mask[0, 0].any(dim=-1)
            if not bool(row_valid.all()):
                attn_out = attn_out.masked_fill(~row_valid[None, :, None, None], 0.0)
        return block.post_attention(
            hidden, attn_out,
            gate_msa=gate_msa, shift_mlp=shift_mlp,
            scale_mlp=scale_mlp, gate_mlp=gate_mlp,
            context={"text": text_hidden},
        )

    def forward(
        self,
        *,
        noisy_latent: Tensor,
        cond_latent: Tensor,
        noisy_action: Tensor,
        cond_action: Tensor,
        text_emb: Tensor,
        latent_timesteps: Tensor,
        latent_cond_timesteps: Tensor,
        action_timesteps: Tensor,
        action_cond_timesteps: Tensor,
        chunk_size: int,
        window_size: int,
    ) -> Tuple[Tensor, Tensor]:
        batch_size, _, frames, height, width = noisy_latent.shape
        _, _, a_frames, a_height, a_width = noisy_action.shape
        dtype = self.patch_embedding_mlp.weight.dtype
        pt, ph, pw = self.patch_size

        latent_pair = self._embed_video(
            torch.cat((noisy_latent.to(dtype), cond_latent.to(dtype)), dim=0)
        )
        latent_hidden, latent_cond = latent_pair.chunk(2, dim=0)
        latent_hidden = latent_hidden.flatten(0, 1)[None]
        latent_cond = latent_cond.flatten(0, 1)[None]

        action_pair = self._embed_action(
            torch.cat((noisy_action.to(dtype), cond_action.to(dtype)), dim=0)
        )
        action_hidden, action_cond = action_pair.chunk(2, dim=0)
        action_hidden = action_hidden.flatten(0, 1)[None]
        action_cond = action_cond.flatten(0, 1)[None]

        text_hidden = self.condition_embedder.embed_text(
            text_emb.to(dtype)
        ).flatten(0, 1)[None]

        hidden_parts = (latent_hidden, latent_cond, action_hidden, action_cond)
        total_length = sum(part.shape[1] for part in hidden_parts)
        padded_length = (-total_length) % self.spec.pad_multiple
        if padded_length:
            pad_zero = latent_hidden.new_zeros((1, padded_length, latent_hidden.shape[-1]))
            hidden_states = torch.cat(hidden_parts + (pad_zero,), dim=1)
        else:
            hidden_states = torch.cat(hidden_parts, dim=1)

        freqs = self._rotary_freqs(
            batch_size,
            (frames // pt, height // ph, width // pw),
            (a_frames, a_height, a_width),
            padded_length,
            hidden_states.device,
        )

        latent_steps = torch.cat((
            latent_timesteps.flatten(0, 1),
            latent_cond_timesteps.flatten(0, 1),
        ))[None]
        action_steps = torch.cat((
            action_timesteps.flatten(0, 1),
            action_cond_timesteps.flatten(0, 1),
        ))[None]
        latent_temb, latent_mod = self._time_embed(
            latent_steps, (height // ph) * (width // pw), dtype, is_action=False
        )
        action_temb, action_mod = self._time_embed(
            action_steps, a_height * a_width, dtype, is_action=True
        )
        if padded_length:
            temb = torch.cat((
                latent_temb,
                action_temb,
                latent_temb.new_zeros((1, padded_length, latent_temb.shape[-1])),
            ), dim=1)
            modulation = torch.cat((
                latent_mod,
                action_mod,
                latent_mod.new_zeros((1, padded_length, 6, latent_mod.shape[-1])),
            ), dim=1)
        else:
            temb = torch.cat((latent_temb, action_temb), dim=1)
            modulation = torch.cat((latent_mod, action_mod), dim=1)

        self_mask = self._self_mask(
            tuple(noisy_latent.shape),
            tuple(noisy_action.shape),
            padded_length,
            chunk_size,
            window_size,
            hidden_states.device,
        )

        for block in self.blocks:
            if self.training and self.recompute_granularity == "full":
                hidden_states = self._block_checkpoint_fn(
                    self._run_block,
                    block,
                    hidden_states,
                    text_hidden,
                    modulation,
                    freqs,
                    self_mask,
                    use_reentrant=False,
                )
            else:
                hidden_states = self._run_block(
                    block, hidden_states, text_hidden, modulation, freqs, self_mask
                )

        out_mod = self.output_modulation.to(dtype=dtype) + temb.unsqueeze(-2)
        shift_out, scale_out = out_mod.unbind(dim=-2)
        hidden_states = modulate(self.norm_out(hidden_states), shift_out, scale_out)

        split_sizes = [
            latent_hidden.shape[1],
            latent_cond.shape[1],
            action_hidden.shape[1],
            action_cond.shape[1],
            padded_length,
        ]
        latent_out, _, action_out, _, _ = torch.split(hidden_states, split_sizes, dim=1)
        return latent_out, action_out
