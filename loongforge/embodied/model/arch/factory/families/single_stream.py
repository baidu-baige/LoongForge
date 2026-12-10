# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``single_stream`` family: one shared Wan DiT trunk over multi-segment tokens.

Unlike ``dual_stream_wan`` (two separate DiT streams over fixed-grid pixels),
models in this family feed noisy and condition segments of multiple modalities
through **one shared transformer trunk** with:

* variable-length ``(F, H, W)`` offline latents and 5-D actions
  ``[B, action_dim, F, substeps, 1]``;
* batch flattening to ``B=1`` with 128-token tail padding and per-sample
  sequence isolation (``same_sequence``);
* interleaved chunk-causal + sliding-window attention across ``(video, action)``
  and ``(noisy, condition)`` segments;
* one shared output modulation (``norm_out + output_modulation``) applied
  before splitting out the modality heads;
* per-frame discrete flow-matching schedules, optional condition noising
  (``noisy_cond_prob``), and per-``(batch, frame)`` masked loss reduction.

The core implements ``ArchCore`` directly (``SingleStreamCore``) and reuses
``arch`` primitives (``WanDiTBlock``, ``rope_freqs_3d``, ``assemble_freqs_3d``,
``assemble_freqs_action_fractional``, ``rope_apply``, ``PerFrameMaskedReducer``,
``DiscreteFlowMatchTable``, and ``load_sharded_safetensors_remapped``).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from ...diffusion.schedule import DiscreteFlowMatchTable
from ...diffusion.loss import PerFrameMaskedReducer
from ...spec.core import get_provider
from ...streams.blocks.wan_dit import (
    FP32LayerNorm,
    WanDiTBlock,
    assemble_freqs_3d,
    assemble_freqs_action_fractional,
    modulate,
    rope_apply,
    rope_freqs_3d,
    sinusoidal_embedding,
)
from ..base import ArchModelBase, ArchModelConfig, RenameRules
from ..checkpoint import load_sharded_safetensors_remapped

__all__ = [
    "SingleStreamBase",
    "SingleStreamConfig",
    "SingleStreamCore",
    "SingleStreamSpec",
    "build_interleaved_chunk_mask",
]

try:
    from torch.nn.attention.flex_attention import (
        and_masks,
        create_block_mask,
        flex_attention,
        or_masks,
    )
except ImportError:
    and_masks = None
    create_block_mask = None
    flex_attention = None
    or_masks = None



@dataclass(frozen=True)
class SingleStreamSpec:
    """Validated structural spec for a single-trunk multi-segment Wan model.

    Attributes:
        model_type: Provider / model registry key.
        patch_size: 3-D video patch size ``(pt, ph, pw)``.
        latent_channels: Video latent channel count (entry and output).
        action_dim: Action channel count (entry and output).
        text_dim: Text embedding width fed to ``condition_embedder``.
        freq_dim: Sinusoidal timestep projection width.
        hidden_size: Shared trunk residual width (``num_heads * head_dim``).
        num_heads: Attention head count.
        head_dim: Per-head width.
        ffn_width: Shared FFN intermediate width.
        num_layers: Number of shared ``WanDiTBlock`` layers.
        eps: LayerNorm / RMSNorm epsilon.
        cross_attn_norm: Whether cross-attention norm is affine.
        rope_max_seq_len: Maximum per-axis RoPE table length.
        num_train_timesteps: Discrete flow-match grid size.
        video_shift: Video flow-match shift.
        action_shift: Action flow-match shift.
        sigma_min: Flow-match minimum sigma.
        extra_one_step: Whether to drop the final endpoint of the sigma grid.
        noisy_cond_prob: Probability of noising the video condition segment.
        action_noisy_cond_prob: Probability of noising the action condition.
        video_loss_weight: Scalar multiplier on video flow loss.
        action_loss_weight: Scalar multiplier on action flow loss.
        window_size: Maximum sliding-window radius (in interleaved chunk ids).
        chunk_size: Maximum chunk size in latent frames.
        random_window: Sample ``chunk_size`` in ``[1, chunk_size]`` and
            ``window_size`` in ``[4, window_size]`` per step when True; keep
            fixed ``(chunk_size, window_size)`` when False.
        attention_backend: ``"sdpa"`` (dense bool mask) or ``"flex"``.
        pad_multiple: Token sequence alignment multiple (128 for flex).
        recompute_granularity: ``"full"`` for per-block activation checkpointing.
    """

    model_type: str
    patch_size: Tuple[int, int, int] = (1, 2, 2)
    latent_channels: int = 48
    action_dim: int = 30
    text_dim: int = 4096
    freq_dim: int = 256
    hidden_size: int = 3072
    num_heads: int = 24
    head_dim: int = 128
    ffn_width: int = 14336
    num_layers: int = 30
    eps: float = 1e-6
    cross_attn_norm: bool = True
    rope_max_seq_len: int = 1024
    num_train_timesteps: int = 1000
    video_shift: float = 5.0
    action_shift: float = 1.0
    sigma_min: float = 0.0
    extra_one_step: bool = True
    noisy_cond_prob: float = 0.5
    action_noisy_cond_prob: float = 0.0
    video_loss_weight: float = 1.0
    action_loss_weight: float = 1.0
    window_size: int = 64
    chunk_size: int = 4
    random_window: bool = True
    attention_backend: str = "sdpa"
    pad_multiple: int = 128
    recompute_granularity: Optional[str] = None

    def __post_init__(self) -> None:
        if len(self.patch_size) != 3 or any(p <= 0 for p in self.patch_size):
            raise ValueError(
                f"SingleStreamSpec.patch_size must be 3 positive ints, "
                f"got {self.patch_size}"
            )
        if self.hidden_size != self.num_heads * self.head_dim:
            raise ValueError(
                f"SingleStreamSpec.hidden_size ({self.hidden_size}) != "
                f"num_heads * head_dim ({self.num_heads} * {self.head_dim})"
            )
        if self.attention_backend not in ("sdpa", "flex"):
            raise ValueError(
                f"SingleStreamSpec.attention_backend must be 'sdpa' or 'flex', "
                f"got {self.attention_backend!r}"
            )
        if self.chunk_size <= 0 or self.window_size <= 0:
            raise ValueError(
                f"chunk_size ({self.chunk_size}) and window_size "
                f"({self.window_size}) must be positive"
            )
        if self.pad_multiple <= 0:
            raise ValueError(f"pad_multiple must be positive, got {self.pad_multiple}")


@dataclass(frozen=True)
class SingleStreamConfig(ArchModelConfig):
    """Shared ``model:`` section for single-trunk offline-latent models.

    Inherits ``ArchModelConfig`` without adding frozen-tower weight paths
    (offline latent pipelines do not run a VAE during training). Overrides
    ``build_spec`` so providers returning ``SingleStreamSpec`` pass through
    without being forced into fixed-grid ``WorldModelSpec``.
    """

    requires_tokenizer: bool = False
    pretrained_checkpoint_path: Optional[str] = None

    def build_spec(self) -> SingleStreamSpec:
        """Build the ``SingleStreamSpec`` via the provider registry."""
        from .. import fastwam, internw0_delta, lingbot_va, vpp2  # noqa: F401

        if not self.model_type:
            raise ValueError("SingleStreamConfig.model_type must be set")
        provider = get_provider(self.model_type)
        kwargs: Dict[str, Any] = dict(self.provider_kwargs())
        if self.attention_backend is not None:
            kwargs["attention_backend"] = self.attention_backend
        spec = provider(**kwargs)
        if not isinstance(spec, SingleStreamSpec):
            raise TypeError(
                f"provider({self.model_type!r}) returned "
                f"{type(spec).__name__}, expected SingleStreamSpec"
            )
        return spec


class _TimeTextConditionEmbedder(nn.Module):
    """Sinusoidal timestep MLP + 6-slot projection + optional text MLP.

    Matches Diffusers ``WanTimeTextImageEmbedding`` submodule names
    (``time_embedder.linear_{1,2}``, ``time_proj``, ``text_embedder.linear_{1,2}``)
    for direct checkpoint remapping.
    """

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
        """Project ``[B, L]`` timesteps into ``(temb [B,L,D], mod [B,L,6*D])``."""
        batch, length = timesteps.shape
        projected = sinusoidal_embedding(self.freq_dim, timesteps.reshape(-1))
        projected = projected.to(dtype=self.time_embedder.linear_1.weight.dtype)
        temb = F.silu(self.time_embedder.linear_1(projected))
        temb = self.time_embedder.linear_2(temb).to(dtype=dtype)
        modulation = self.time_proj(F.silu(temb))
        return temb.reshape(batch, length, -1), modulation.reshape(batch, length, -1)

    def embed_text(self, text_emb: Tensor) -> Tensor:
        """Project ``[B, L_text, text_dim]`` text embeddings into ``[B, L_text, D]``."""
        if self.text_embedder is None:
            raise RuntimeError("This condition embedder has no text_embedder")
        hidden = F.gelu(self.text_embedder.linear_1(text_emb), approximate="tanh")
        return self.text_embedder.linear_2(hidden)


def _build_mask_metadata(
    latent_shape: Tuple[int, ...],
    action_shape: Tuple[int, ...],
    padded_length: int,
    chunk_size: int,
    patch_size: Tuple[int, int, int],
    device: torch.device,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Build ``(sequence_ids, frame_ids, noise_ids)`` for 4-segment + pad128."""
    batch, _, latent_frames, latent_height, latent_width = latent_shape
    _, _, action_frames, action_height, action_width = action_shape
    latent_tokens = (
        (latent_frames // patch_size[0])
        * (latent_height // patch_size[1])
        * (latent_width // patch_size[2])
    )
    action_tokens = action_frames * action_height * action_width

    sequence_ids = torch.cat(
        [torch.arange(batch).repeat_interleave(latent_tokens)] * 2
        + [torch.arange(batch).repeat_interleave(action_tokens)] * 2
    )
    latent_frame_ids = (
        torch.arange(latent_frames)
        .view(1, -1, 1, 1)
        .expand(batch, -1, latent_height // patch_size[1],
                latent_width // patch_size[2])
        .flatten()
    )
    action_frame_ids = (
        torch.arange(action_frames)
        .view(1, -1, 1, 1)
        .expand(batch, -1, action_height, action_width)
        .flatten()
    )
    frame_ids = torch.cat(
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
        sequence_ids = F.pad(sequence_ids, (0, padded_length), value=-1)
        frame_ids = F.pad(frame_ids, (0, padded_length), value=-1)
        noise_ids = F.pad(noise_ids, (0, padded_length), value=-1)
    return sequence_ids.to(device), frame_ids.to(device), noise_ids.to(device)


def build_interleaved_chunk_mask(
    latent_shape: Tuple[int, ...],
    action_shape: Tuple[int, ...],
    *,
    padded_length: int,
    chunk_size: int,
    window_size: int,
    patch_size: Tuple[int, int, int],
    device: torch.device,
) -> Tensor:
    """Build dense bool mask ``[1, 1, L, L]`` matching LingBot-VA semantics.

    Encodes video chunks as even ``2 * (f // chunk_size)`` and action chunks as
    odd ``2 * (f // chunk_size) + 1``, then combines:
      - ``same_sequence`` (isolating flattened batch items and tail padding);
      - ``clean_causal`` (``noise==1`` attends to ``noise==1`` with ``kv <= q``);
      - ``noise_to_clean`` (``noise==0`` attends to ``noise==1`` with ``kv < q``);
      - ``noise_self`` (``noise==0`` attends to ``noise==0`` with ``kv == q``);
      - ``in_window`` (``|q - kv| <= window_size``).
    """
    seq_ids, frame_ids, noise_ids = _build_mask_metadata(
        latent_shape, action_shape, padded_length, chunk_size, patch_size, device
    )
    q_seq, k_seq = seq_ids[:, None], seq_ids[None, :]
    q_f, k_f = frame_ids[:, None], frame_ids[None, :]
    q_n, k_n = noise_ids[:, None], noise_ids[None, :]

    same_seq = (q_seq == k_seq) & (q_seq >= 0)
    clean_causal = (q_n == 1) & (k_n == 1) & (k_f <= q_f)
    noise_to_clean = (q_n == 0) & (k_n == 1) & (k_f < q_f)
    noise_self = (q_n == 0) & (k_n == 0) & (k_f == q_f)
    in_window = (q_f - k_f).abs() <= window_size
    mask = same_seq & (clean_causal | noise_to_clean | noise_self) & in_window
    return mask.unsqueeze(0).unsqueeze(0)


class _SharedWanTrunk(nn.Module):
    """Single shared Wan transformer trunk for multi-segment inputs."""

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
        # Reused arch RoPE 3-axis tables for video (head_dim=128 -> 44/42/42).
        with torch.device("cpu"):
            self._video_rope_parts = rope_freqs_3d(spec.head_dim, spec.rope_max_seq_len)
        self._rope_cache: OrderedDict[Any, Tensor] = OrderedDict()
        self._mask_cache: OrderedDict[Any, Any] = OrderedDict()

    def set_block_checkpoint_fn(self, checkpoint_fn: Callable[..., Any]) -> None:
        """Override the activation checkpoint callable (e.g. TE FP8 checkpoint)."""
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
        if backend == "flex":
            if create_block_mask is None or flex_attention is None:
                raise RuntimeError(
                    "attention_backend='flex' requires torch.nn.attention.flex_attention"
                )
            seq_ids, frame_ids, noise_ids = _build_mask_metadata(
                latent_shape, action_shape, padded_length, chunk_size,
                self.patch_size, device,
            )

            def same_sequence(b, h, q_idx, kv_idx):
                del b, h
                return (seq_ids[q_idx] == seq_ids[kv_idx]) & (seq_ids[q_idx] >= 0)

            def clean_causal(b, h, q_idx, kv_idx):
                del b, h
                return ((noise_ids[q_idx] == 1) & (noise_ids[kv_idx] == 1)
                        & (frame_ids[kv_idx] <= frame_ids[q_idx]))

            def noise_to_clean(b, h, q_idx, kv_idx):
                del b, h
                return ((noise_ids[q_idx] == 0) & (noise_ids[kv_idx] == 1)
                        & (frame_ids[kv_idx] < frame_ids[q_idx]))

            def noise_self(b, h, q_idx, kv_idx):
                del b, h
                return ((noise_ids[q_idx] == 0) & (noise_ids[kv_idx] == 0)
                        & (frame_ids[kv_idx] == frame_ids[q_idx]))

            def in_window(b, h, q_idx, kv_idx, size):
                del b, h
                return (frame_ids[q_idx] - frame_ids[kv_idx]).abs() <= size

            mask_mod = and_masks(
                same_sequence,
                or_masks(clean_causal, noise_to_clean, noise_self),
                partial(in_window, size=window_size),
            )
            result = create_block_mask(
                mask_mod, B=None, H=None,
                Q_LEN=seq_ids.numel(), KV_LEN=seq_ids.numel(),
                device=device, BLOCK_SIZE=64,
            )
        else:
            result = build_interleaved_chunk_mask(
                latent_shape, action_shape,
                padded_length=padded_length,
                chunk_size=chunk_size,
                window_size=window_size,
                patch_size=self.patch_size,
                device=device,
            )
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
            # Handle rows that are all-False (tail padding) safely without NaN.
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=self_mask
            ).transpose(1, 2)
            # Zero out padded query rows where no key is visible (prevents NaN).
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
        """Run the shared trunk and return ``(latent_hidden, action_hidden)``."""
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

        # Shared output modulation across both modalities before splitting.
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


class SingleStreamCore(nn.Module):
    """``ArchCore`` implementation for single-trunk multi-segment Wan models.

    Parameter namespaces:
      * ``trunk.*`` -- shared Wan DiT blocks, input embedders, condition
        embedders, and shared ``norm_out`` / ``output_modulation``;
      * ``heads.video_flow.*`` -- video output projection;
      * ``heads.action_flow.*`` -- action output projection.
    """

    def __init__(self, spec: SingleStreamSpec) -> None:
        super().__init__()
        self.spec = spec
        self.trunk = _SharedWanTrunk(spec)
        patch_vol = math.prod(spec.patch_size)
        self.heads = nn.ModuleDict({
            "video_flow": nn.Linear(spec.hidden_size, spec.latent_channels * patch_vol),
            "action_flow": nn.Linear(spec.hidden_size, spec.action_dim),
        })
        self.video_schedule = DiscreteFlowMatchTable(
            num_train_timesteps=spec.num_train_timesteps,
            shift=spec.video_shift,
            sigma_min=spec.sigma_min,
            extra_one_step=spec.extra_one_step,
        )
        self.action_schedule = DiscreteFlowMatchTable(
            num_train_timesteps=spec.num_train_timesteps,
            shift=spec.action_shift,
            sigma_min=spec.sigma_min,
            extra_one_step=spec.extra_one_step,
        )
        self.reducer = PerFrameMaskedReducer(eps=1e-6)

    @classmethod
    def from_spec(cls, spec: SingleStreamSpec, **options: Any) -> "SingleStreamCore":
        """Build ``SingleStreamCore`` from a validated ``SingleStreamSpec``."""
        if options:
            raise ValueError(
                f"SingleStreamCore.from_spec got unknown options {sorted(options)}"
            )
        if not isinstance(spec, SingleStreamSpec):
            raise TypeError(
                f"SingleStreamCore expects SingleStreamSpec, got {type(spec).__name__}"
            )
        return cls(spec)

    def frozen_module_paths(self) -> Tuple[str, ...]:
        """All trunk and head modules are trainable by default."""
        return ()

    def _noise_stream(
        self,
        latent: Tensor,
        schedule: DiscreteFlowMatchTable,
        *,
        action_mask: Optional[Tensor] = None,
        noisy_cond_prob: float = 0.0,
        cpu_gen: Optional[torch.Generator] = None,
        cuda_gen: Optional[torch.Generator] = None,
    ) -> Dict[str, Tensor]:
        batch_size, _, frames, _, _ = latent.shape
        timestep_ids = schedule.sample_ids(frames, generator=cpu_gen)
        noise = torch.empty_like(latent).normal_(generator=cuda_gen)
        device_ids = timestep_ids.to(latent.device, non_blocking=latent.is_cuda)
        timesteps = schedule.timesteps_for_ids(device_ids)
        sigma = schedule.sigmas_for_ids(latent, device_ids, t_dim=2)
        noisy = (1.0 - sigma) * latent + sigma * noise
        targets = noise - latent

        if torch.rand(1, generator=cpu_gen).item() < noisy_cond_prob:
            cond_ids = schedule.sample_ids(
                frames, min_boundary=0.5, max_boundary=1.0, generator=cpu_gen
            )
            cond_noise = torch.empty_like(latent).normal_(generator=cuda_gen)
            device_cond_ids = cond_ids.to(latent.device, non_blocking=latent.is_cuda)
            cond_timesteps = schedule.timesteps_for_ids(device_cond_ids)
            cond_sigma = schedule.sigmas_for_ids(latent, device_cond_ids, t_dim=2)
            cond_latent = (1.0 - cond_sigma) * latent + cond_sigma * cond_noise
        else:
            cond_timesteps = torch.zeros_like(timesteps)
            cond_latent = latent

        if action_mask is not None:
            mask = action_mask.to(device=latent.device, dtype=latent.dtype)
            noisy = noisy * mask
            targets = targets * mask
            cond_latent = cond_latent * mask

        return {
            "noisy": noisy,
            "cond": cond_latent,
            "targets": targets,
            "timesteps": timesteps[None].repeat(batch_size, 1),
            "timestep_ids": device_ids[None].repeat(batch_size, 1),
            "cond_timesteps": cond_timesteps[None].repeat(batch_size, 1),
        }

    def predict_segments(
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
        """Deterministic forward for parity checks: ``(latent_pred, action_pred)``."""
        batch_size, _, frames, height, width = noisy_latent.shape
        pt, ph, pw = self.spec.patch_size
        latent_h, action_h = self.trunk(
            noisy_latent=noisy_latent,
            cond_latent=cond_latent,
            noisy_action=noisy_action,
            cond_action=cond_action,
            text_emb=text_emb,
            latent_timesteps=latent_timesteps,
            latent_cond_timesteps=latent_cond_timesteps,
            action_timesteps=action_timesteps,
            action_cond_timesteps=action_cond_timesteps,
            chunk_size=chunk_size,
            window_size=window_size,
        )
        nf, nh, nw = frames // pt, height // ph, width // pw
        latent_pred = (
            self.heads["video_flow"](latent_h)
            .reshape(batch_size, nf, nh, nw, pt, ph, pw, self.spec.latent_channels)
            .permute(0, 7, 1, 4, 2, 5, 3, 6)
            .reshape(batch_size, self.spec.latent_channels, frames, height, width)
        )
        action_pred = self.heads["action_flow"](action_h).reshape(
            batch_size, -1, self.spec.action_dim
        )
        return latent_pred, action_pred

    def forward(self, batch: Mapping[str, Any]) -> Tuple[Tensor, Dict[str, Any]]:
        """One training step: sample per-frame noise, run trunk, reduce losses."""
        latents = batch["latents"]
        actions = batch["actions"]
        actions_mask = batch["actions_mask"]
        text_emb = batch["text_emb"]
        cpu_gen = batch.get("cpu_gen")
        cuda_gen = batch.get("cuda_gen")

        video_state = self._noise_stream(
            latents, self.video_schedule,
            noisy_cond_prob=self.spec.noisy_cond_prob,
            cpu_gen=cpu_gen, cuda_gen=cuda_gen,
        )
        action_state = self._noise_stream(
            actions, self.action_schedule,
            action_mask=actions_mask,
            noisy_cond_prob=self.spec.action_noisy_cond_prob,
            cpu_gen=cpu_gen, cuda_gen=cuda_gen,
        )
        if self.spec.random_window:
            chunk_size = int(
                torch.randint(1, self.spec.chunk_size + 1, (1,),
                              generator=cpu_gen).item()
            )
            window_low = min(4, self.spec.window_size)
            window_size = int(
                torch.randint(window_low, self.spec.window_size + 1, (1,),
                              generator=cpu_gen).item()
            )
        else:
            chunk_size = self.spec.chunk_size
            window_size = self.spec.window_size

        latent_pred, action_pred_flat = self.predict_segments(
            noisy_latent=video_state["noisy"],
            cond_latent=video_state["cond"],
            noisy_action=action_state["noisy"],
            cond_action=action_state["cond"],
            text_emb=text_emb,
            latent_timesteps=video_state["timesteps"],
            latent_cond_timesteps=video_state["cond_timesteps"],
            action_timesteps=action_state["timesteps"],
            action_cond_timesteps=action_state["cond_timesteps"],
            chunk_size=chunk_size,
            window_size=window_size,
        )
        action_target = action_state["targets"]
        a_frames = action_target.shape[2]
        action_pred = (
            action_pred_flat
            .reshape(action_target.shape[0], a_frames, -1, self.spec.action_dim)
            .permute(0, 3, 1, 2)
            .unsqueeze(-1)
        )

        video_weights = self.video_schedule.weights_for_ids(
            video_state["timestep_ids"].flatten()
        ).reshape(video_state["timesteps"].shape)
        action_weights = self.action_schedule.weights_for_ids(
            action_state["timestep_ids"].flatten()
        ).reshape(action_state["timesteps"].shape)

        video_err = F.mse_loss(
            latent_pred.float(), video_state["targets"].float().detach(),
            reduction="none",
        )
        action_err = F.mse_loss(
            action_pred.float(), action_target.float().detach(),
            reduction="none",
        )
        video_loss = self.reducer(video_err, weight=video_weights)
        action_loss = self.reducer(
            action_err, weight=action_weights, valid=actions_mask
        )
        total = (
            self.spec.video_loss_weight * video_loss
            + self.spec.action_loss_weight * action_loss
        )
        return total, {
            "loss": total.detach(),
            "loss_video_flow": video_loss.detach(),
            "loss_action_flow": action_loss.detach(),
        }


class SingleStreamBase(ArchModelBase):
    """Trainer-facing shell for single-trunk offline-latent models.

    Subclasses supply ``config_cls``, ``transfer`` (or ``safetensors_rules`` +
    ``safetensors_drop`` / ``safetensors_optional_drop``), and the
    ``@register_model`` decorator.
    """

    core_cls: type = SingleStreamCore
    core_options: Mapping[str, Any] = {}
    tower_sources: Mapping[str, Any] = {}
    config_cls: type = SingleStreamConfig
    safetensors_rules: Optional[RenameRules] = None
    safetensors_drop: Tuple[str, ...] = ()
    safetensors_optional_drop: Tuple[str, ...] = ()

    @staticmethod
    def _sample_at_step(batch: Any, iteration: Optional[int]) -> Dict[str, Any]:
        """Support ``as_dict()`` (LingBotVAPreparedBatch), ``to_sample()``, or dict."""
        if hasattr(batch, "as_dict"):
            sample = dict(batch.as_dict())
        elif hasattr(batch, "to_sample"):
            sample = dict(batch.to_sample())
        else:
            sample = dict(batch)
        if iteration is not None:
            given = sample.get("global_step")
            if given is not None and int(given) != int(iteration):
                raise ValueError(
                    f"batch global_step={int(given)} disagrees with trainer "
                    f"iteration={int(iteration)}"
                )
            sample["global_step"] = int(iteration)
        return sample

    @classmethod
    def from_pretrained(cls, cfg: Any) -> "SingleStreamBase":
        """Build the model and optionally stream sharded safetensors weights."""
        model = super().from_pretrained(cfg)
        ckpt = getattr(cfg, "pretrained_checkpoint_path", None)
        if ckpt:
            model.load_pretrained(ckpt)
        return model

    def load_pretrained(self, path: str, device: Any = None) -> Optional[int]:
        """Load from a sharded safetensors directory or fall back to ``.pt``."""
        from pathlib import Path

        target = Path(path).expanduser()
        if target.is_dir() and self.safetensors_rules is not None:
            load_sharded_safetensors_remapped(
                self.core,
                str(target),
                self.safetensors_rules,
                drop=self.safetensors_drop,
                optional_drop=self.safetensors_optional_drop,
            )
            if device is not None:
                self.to(device)
            return None
        return super().load_pretrained(path, device=device)

    def stochastic_generators(
        self, latents: Tensor
    ) -> Tuple[Optional[torch.Generator], Optional[torch.Generator]]:
        """Return the generators that drive this step's stochastic inputs.

        The family default draws from the process-global streams, so each rank
        realises its own timesteps, noise, chunk and window sizes. A model that
        needs reproducible per-microbatch draws overrides this and returns explicit
        CPU/CUDA generators; ``forward`` then puts them on the encoded batch.
        """
        del latents
        return None, None

    def encode_batch(self, sample: Mapping[str, Any]) -> Dict[str, Any]:
        """Validate offline-latent batch shapes and cast floating tensors."""
        latents = self._require(sample, "latents")
        actions = self._require(sample, "actions")
        actions_mask = self._require(sample, "actions_mask")
        text_emb = self._require(sample, "text_emb")
        if latents.ndim != 5:
            raise ValueError(
                f"single_stream expects 5-D latents [B,C,F,H,W], "
                f"got {tuple(latents.shape)}"
            )
        if actions.ndim != 5:
            raise ValueError(
                f"single_stream expects 5-D actions [B,C,F,T,1], "
                f"got {tuple(actions.shape)}"
            )
        if latents.shape[1] != self.spec.latent_channels:
            raise ValueError(
                f"latents channels {latents.shape[1]} != "
                f"spec.latent_channels {self.spec.latent_channels}"
            )
        if actions.shape[1] != self.spec.action_dim:
            raise ValueError(
                f"actions channels {actions.shape[1]} != "
                f"spec.action_dim {self.spec.action_dim}"
            )
        device = latents.device
        encoded: Dict[str, Any] = {
            "latents": latents.to(dtype=self._dtype),
            "actions": actions.to(device=device, dtype=self._dtype),
            "actions_mask": actions_mask.to(device=device, dtype=torch.bool),
            "text_emb": text_emb.to(device=device, dtype=self._dtype),
        }
        for key in ("global_step", "cpu_gen", "cuda_gen"):
            if key in sample:
                encoded[key] = sample[key]
        self._run_batch_checks(encoded)
        return encoded

    def forward(self, batch: Any, iteration: Optional[int] = None
                ) -> Tuple[Tensor, Dict[str, Any]]:
        """Run one training step: ``(loss, metrics)``."""
        encoded = self.encode_batch(self._sample_at_step(batch, iteration))
        cpu_gen, cuda_gen = self.stochastic_generators(encoded["latents"])
        if cpu_gen is not None:
            encoded["cpu_gen"] = cpu_gen
        if cuda_gen is not None:
            encoded["cuda_gen"] = cuda_gen
        total, metrics = self.core(encoded)
        return total, self._publish_metrics(total, metrics)
