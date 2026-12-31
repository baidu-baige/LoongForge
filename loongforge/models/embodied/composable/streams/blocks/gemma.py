# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Gemma-family stream blocks (L2): adaRMS norms, SwiGLU, GQA RoPE, entries.

Numerics and submodule names follow the upstream Hugging Face implementations
(``modeling_gemma`` / ``modeling_siglip`` / ``modeling_paligemma``): RMSNorm
multiplies by ``1 + weight``, the adaptive norm chunks its projection as
``scale, shift, gate``, residuals are gated, the FFN is SwiGLU with
``gelu(tanh)``, and RoPE rotates q/k with a shared cos/sin table built from
``position_ids``. K/V may carry fewer heads than Q (GQA); the joint engine
detects that from the shapes.

Submodule names are load-bearing (INV-3): ``embed_tokens``,
``vision_tower.vision_model.{embeddings,encoder,post_layernorm}``,
``multi_modal_projector.linear``, ``blocks.<i>.{self_attn,mlp,
input_layernorm,post_attention_layernorm}``, ``norm``, ``action_in_proj``,
``time_mlp_in``, ``time_mlp_out``. A checkpoint transfer is then a pure
prefix move.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from ..spec import StreamSpec
from ..state import QKV, StreamState

if TYPE_CHECKING:          # typing only; keeps spec/arch out of runtime imports
    from ...geometry.spec import GeometrySpec
    from ...spec.arch import ArchSpec

__all__ = ["GemmaRMSNorm", "GemmaSwiGLU", "GemmaVlmStream", "SiglipVisionTower",
           "gated_residual", "sin_first_sinusoidal_embedding"]


def gated_residual(x: Tensor | None, y: Tensor | None,
                   gate: Tensor | None) -> Tensor | None:
    """Gated residual: ``x + y`` when gate is None, else ``x + y * gate``."""
    if x is None and y is None:
        return None
    if x is None or y is None:
        return x if x is not None else y
    if gate is None:
        return x + y
    return x + y * gate


def sin_first_sinusoidal_embedding(width: int, time: Tensor, *,
                                   min_period: float = 4e-3,
                                   max_period: float = 4.0) -> Tensor:
    """Sin-first, geometric-period timestep embedding, float64 inside.

    Differs from ``wan_dit.sinusoidal_embedding`` (cos first, log-spaced
    10000 base); the upstream Gemma ``create_sinusoidal_pos_embedding``
    concatenates ``[sin, cos]`` halves over periods spanning
    ``[min_period, max_period]`` geometrically, so the two are not
    interchangeable.

    Args:
        width: Embedding width; must equal the Linear input width.
        time: 1-D ``[B]`` timestep values.
        min_period: Fastest period.
        max_period: Slowest period.

    Returns:
        ``[B, width]`` embedding in float64 (or float32 on devices without
        float64 support).

    Raises:
        ValueError: If ``width`` is odd or ``time`` is not 1-D.
    """
    if width % 2 != 0:
        raise ValueError(
            f"sin_first_sinusoidal_embedding: width must be even, got {width}")
    if time.ndim != 1:
        raise ValueError(
            f"sin_first_sinusoidal_embedding: time must be 1-D, got "
            f"{tuple(time.shape)}")
    dtype = get_safe_dtype(torch.float64, time.device.type)
    fraction = torch.linspace(0.0, 1.0, width // 2, dtype=dtype,
                              device=time.device)
    period = min_period * (max_period / min_period) ** fraction
    scaling = 1.0 / period * 2 * math.pi
    sin_input = scaling[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def get_safe_dtype(target_dtype: torch.dtype, device_type: str) -> torch.dtype:
    """Float64 stays only where the device supports it; bf16 falls back to fp32."""
    if device_type == "mps" and target_dtype == torch.float64:
        return torch.float32
    if device_type == "cpu" and target_dtype == torch.bfloat16:
        return torch.float32
    return target_dtype


class GemmaRMSNorm(nn.Module):
    """RMSNorm with optional adaRMS conditioning, ``(output, gate)`` return.

    Unconditioned: parameter ``weight`` (zero-initialised), output
    ``normed * (1 + weight)``. Conditioned: ``dense = Linear(cond_dim,
    3*dim, bias=True)`` zero-initialised; its projection chunks as
    ``scale, shift, gate`` and the output is ``normed * (1 + scale) + shift``.
    Variance is computed in float32 and multiplied back onto the original
    dtype input, matching the reference numerics.
    """

    def __init__(self, dim: int, eps: float = 1e-6,
                 cond_dim: int | None = None) -> None:
        super().__init__()
        self.eps = eps
        self.dim = dim
        self.cond_dim = cond_dim
        if cond_dim is not None:
            self.dense = nn.Linear(cond_dim, dim * 3, bias=True)
            nn.init.zeros_(self.dense.weight)
        else:
            self.weight = nn.Parameter(torch.zeros(dim))
            self.dense = None

    def _norm(self, x: Tensor) -> Tensor:
        var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps)

    def forward(self, x: Tensor,
                cond: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        """Normalize ``x``, modulated by ``cond`` when both cond and dense exist."""
        dtype = x.dtype
        normed = self._norm(x)
        if cond is None or self.dense is None:
            normed = normed * (1.0 + self.weight.float())
            return normed.type_as(x), None
        if cond.shape[-1] != self.cond_dim:
            raise ValueError(
                f"Expected cond dim {self.cond_dim}, got {cond.shape[-1]}")
        modulation = self.dense(cond)
        if len(x.shape) == 3:
            modulation = modulation.unsqueeze(1)
        scale, shift, gate = modulation.chunk(3, dim=-1)
        normed = normed * (1 + scale.float()) + shift.float()
        return normed.to(dtype), gate.to(dtype)


class GemmaSwiGLU(nn.Module):
    """SwiGLU FFN with reference submodule names ``gate/up/down_proj``."""

    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """``down(gelu_tanh(gate(x)) * up(x))``."""
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh")
                              * self.up_proj(x))


class GemmaSelfAttention(nn.Module):
    """Q/K/V/O projections; K/V may be narrower than Q (GQA, INV-3 names)."""

    def __init__(self, hidden: int, num_heads: int, kv_heads: int,
                 head_dim: int) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.num_key_value_groups = num_heads // kv_heads
        self.scaling = head_dim ** -0.5
        self.q_proj = nn.Linear(hidden, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=False)

    def project(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Project to ``[B, L, heads, head_dim]`` triples for Q/K/V."""
        shape = (*hidden.shape[:-1], -1, self.head_dim)
        q = self.q_proj(hidden).view(shape)
        k = self.k_proj(hidden).view(shape)
        v = self.v_proj(hidden).view(shape)
        return q, k, v


class GemmaDecoderLayer(nn.Module):
    """One decoder layer: attention IO split around the engine's joint call."""

    def __init__(self, hidden: int, num_heads: int, kv_heads: int,
                 head_dim: int, intermediate: int, eps: float,
                 cond_dim: int | None) -> None:
        super().__init__()
        self.self_attn = GemmaSelfAttention(hidden, num_heads, kv_heads, head_dim)
        self.mlp = GemmaSwiGLU(hidden, intermediate)
        self.input_layernorm = GemmaRMSNorm(hidden, eps=eps, cond_dim=cond_dim)
        self.post_attention_layernorm = GemmaRMSNorm(hidden, eps=eps,
                                                     cond_dim=cond_dim)


class _SiglipAttention(nn.Module):
    """Portable SigLIP attention (full attention, no mask), INV-3 names."""

    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        """Bidirectional self-attention over all patch tokens."""
        b, length, _ = x.shape
        shape = (b, length, self.num_heads, self.head_dim)
        q = self.q_proj(x).view(shape).transpose(1, 2)
        k = self.k_proj(x).view(shape).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.out_proj(out.transpose(1, 2).reshape(b, length, -1).contiguous())


class _SiglipLayer(nn.Module):
    """Portable SigLIP encoder layer with ``layer_norm1/2``, ``mlp.fc1/2``."""

    def __init__(self, embed_dim: int, intermediate: int, num_heads: int,
                 eps: float) -> None:
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(embed_dim, eps=eps)
        self.self_attn = _SiglipAttention(embed_dim, num_heads)
        self.layer_norm2 = nn.LayerNorm(embed_dim, eps=eps)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(embed_dim, intermediate)
        self.mlp.fc2 = nn.Linear(intermediate, embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        """Pre-norm attention then pre-norm ``gelu_tanh`` MLP."""
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.layer_norm2(x)),
                                       approximate="tanh"))


class _SiglipVisionModel(nn.Module):
    """``vision_model`` container so checkpoint keys line up under the tower."""

    def __init__(self, embed_dim: int, intermediate: int, layers: int,
                 heads: int, patch_size: int, image_size: int, num_channels: int,
                 eps: float) -> None:
        super().__init__()
        self.embeddings = nn.Module()
        self.embeddings.patch_embedding = nn.Conv2d(
            num_channels, embed_dim, kernel_size=patch_size, stride=patch_size,
            padding="valid")
        num_positions = (image_size // patch_size) ** 2
        self.embeddings.position_embedding = nn.Embedding(num_positions,
                                                          embed_dim)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([
            _SiglipLayer(embed_dim, intermediate, heads, eps)
            for _ in range(layers)])
        self.post_layernorm = nn.LayerNorm(embed_dim, eps=eps)
        self._num_positions = num_positions

    def forward(self, pixel_values: Tensor) -> Tensor:
        """Patch-embed, add positions, run the encoder, apply final norm."""
        target_dtype = self.embeddings.patch_embedding.weight.dtype
        patch = self.embeddings.patch_embedding(pixel_values.to(target_dtype))
        tokens = patch.flatten(2).transpose(1, 2)
        ids = torch.arange(self._num_positions, device=tokens.device)
        pos = self.embeddings.position_embedding(ids).to(tokens.dtype)
        hidden = tokens + pos
        for layer in self.encoder.layers:
            hidden = layer(hidden)
        return self.post_layernorm(hidden)


class SiglipVisionTower(nn.Module):
    """Vision encoder named ``vision_tower.vision_model.*`` (INV-3)."""

    def __init__(self, embed_dim: int, intermediate: int, layers: int,
                 heads: int, patch_size: int, image_size: int,
                 num_channels: int = 3, eps: float = 1e-6) -> None:
        super().__init__()
        self.vision_model = _SiglipVisionModel(
            embed_dim, intermediate, layers, heads, patch_size, image_size,
            num_channels, eps)


class _Projector(nn.Module):
    """``multi_modal_projector.linear`` — the reference projector shape."""

    def __init__(self, in_width: int, out_width: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_width, out_width, bias=True)


def _rotate_half(x: Tensor) -> Tensor:
    """Swap-and-negate halves of the last axis for RoPE."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class GemmaVlmStream(nn.Module):
    """Gemma-style stream: prefix or suffix entry, adaRMS layers, 1-D RoPE.

    One instance carries every parameter of one stream and implements the
    four-stage ``StreamModule`` protocol. Which entry it owns follows the
    spec: a ``needs_timestep`` stream gets ``action_in_proj`` plus the two
    timestep Linears and adaRMS conditioning; a stream built with a vision
    tower embeds image patches and language tokens into one prefix; a stream
    with a vocab embeds tokens; anything else takes pre-embedded tokens.

    Attributes:
        spec: The stream spec this module was built from.
        geometry: Shared geometry, the single source of static shapes.
        world: World model spec; accepted for builder uniformity, unread.
    """

    def __init__(self, *, spec: StreamSpec,
                 geometry: GeometrySpec,
                 world: ArchSpec | None = None,
                 eps: float = 1e-6,
                 rope_theta: float = 10000.0,
                 vocab_size: int | None = None,
                 build_vision: bool = False,
                 vision_hidden_size: int = 1152,
                 vision_intermediate_size: int = 4304,
                 vision_layers: int = 27,
                 vision_heads: int = 16,
                 vision_patch_size: int = 14,
                 vision_image_size: int = 224,
                 projection_dim: int | None = None,
                 timestep_min_period: float = 4e-3,
                 timestep_max_period: float = 4.0,
                 images_key: str = "images",
                 position_ids_key: str | None = None,
                 pad_mask_key: str | None = None,
                 position_offset_key: str | None = None) -> None:
        """Build the stream from spec-declared widths and entry options.

        Args:
            spec: Stream spec: widths, heads, kv heads, layers, timestep need.
            geometry: Shared geometry; supplies the action width of the entry.
            world: World model spec, forwarded by the builder; unused.
            eps: RMSNorm epsilon.
            rope_theta: RoPE base of the shared cos/sin table.
            vocab_size: When set, build ``embed_tokens`` and embed raw ids.
            build_vision: When set, build the SigLIP tower and projector and
                assemble the image-then-language prefix in ``prepare``.
            vision_hidden_size: Tower width.
            vision_intermediate_size: Tower MLP width.
            vision_layers: Tower encoder depth.
            vision_heads: Tower attention heads.
            vision_patch_size: Tower patch side.
            vision_image_size: Tower square input side.
            projection_dim: Projector output width; defaults to the stream
                width when a tower is built.
            timestep_min_period: Fastest period of the timestep sinusoid.
            timestep_max_period: Slowest period of the timestep sinusoid.
            images_key: Sample key holding the image tensors for the prefix.
            position_ids_key: Sample key with explicit joint position ids for
                this stream's tokens; wins over ``pad_mask_key``.
            pad_mask_key: Sample key with a bool ``[B, L]`` pad mask; ids are
                ``cumsum(mask) - 1`` as in the reference.
            position_offset_key: Sample key with an int ``[B]`` offset added
                to the ids, for suffix streams continuing a prefix count.

        Raises:
            ValueError: If a timestep stream has no action width in geometry.
        """
        super().__init__()
        self.spec = spec
        self.geometry = geometry
        self.world = world
        width = spec.residual_width
        self._eps = eps
        self._rope_theta = rope_theta
        self._min_period = timestep_min_period
        self._max_period = timestep_max_period
        self._images_key = images_key
        self._position_ids_key = position_ids_key
        self._pad_mask_key = pad_mask_key
        self._position_offset_key = position_offset_key
        cond_dim = width if spec.needs_timestep else None
        if spec.needs_timestep:
            action_dim = geometry.action_dim
            if action_dim <= 0:
                raise ValueError(
                    f"stream {spec.name!r}: a timestep stream needs "
                    f"geometry.action_dim > 0, got {action_dim}")
            self.action_in_proj = nn.Linear(action_dim, width)
            self.time_mlp_in = nn.Linear(width, width)
            self.time_mlp_out = nn.Linear(width, width)
        else:
            self.action_in_proj = None
            self.time_mlp_in = None
            self.time_mlp_out = None
        if build_vision:
            self.vision_tower = SiglipVisionTower(
                vision_hidden_size, vision_intermediate_size, vision_layers,
                vision_heads, vision_patch_size, vision_image_size)
            self.multi_modal_projector = _Projector(
                vision_hidden_size, projection_dim or width)
        else:
            self.vision_tower = None
            self.multi_modal_projector = None
        self.embed_tokens = (None if vocab_size is None
                             else nn.Embedding(vocab_size, width))
        self.blocks = nn.ModuleList([
            GemmaDecoderLayer(
                hidden=width, num_heads=spec.num_heads,
                kv_heads=spec.kv_heads, head_dim=spec.head_dim,
                intermediate=spec.ffn_width or 4 * width, eps=eps,
                cond_dim=cond_dim)
            for _ in range(spec.num_layers)])
        self.norm = GemmaRMSNorm(width, eps=eps, cond_dim=cond_dim)
        # Follow model-wide dtype/device casts without adding a checkpoint key.
        self.register_buffer("_inv_freq", 1.0 / (rope_theta ** (
            torch.arange(0, spec.head_dim, 2, dtype=torch.float32)
            / spec.head_dim)), persistent=False)

    # ---- entry helpers ----

    def _embed_image(self, image: Tensor) -> Tensor:
        """Tower in fp32, projector, then the reference sqrt rescale pair."""
        out_dtype = image.dtype
        if image.dtype != torch.float32:
            image = image.to(torch.float32)
        hidden = self.vision_tower.vision_model(image)
        features = self.multi_modal_projector.linear(hidden)
        width = self.spec.residual_width
        features = features / (width ** 0.5)
        features = features * (width ** 0.5)
        return (features.to(out_dtype) if features.dtype != out_dtype
                else features)

    def _embed_prefix(self, x: Tensor, sample: Mapping[str, Any]) -> Tensor:
        """Concatenate image embeddings then ``sqrt(width)``-scaled tokens."""
        images = sample.get(self._images_key) if sample is not None else None
        embs: list[Tensor] = []
        if images is not None:
            for image in images:
                embs.append(self._embed_image(image))
        lang = self.embed_tokens(x)
        lang = lang * math.sqrt(lang.shape[-1])
        embs.append(lang)
        return torch.cat([e.to(torch.float32) for e in embs], dim=1)

    def _timestep_cond(self, timestep: Tensor) -> Tensor:
        """Sinusoid then the reference two-Linear SiLU stack."""
        width = self.spec.timestep_embed_width or self.spec.residual_width
        time_emb = sin_first_sinusoidal_embedding(
            width, timestep.reshape(-1),
            min_period=self._min_period, max_period=self._max_period)
        time_emb = time_emb.to(device=timestep.device,
                               dtype=self.time_mlp_in.weight.dtype)
        return F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(time_emb))))

    def _position_ids(self, sample: Mapping[str, Any] | None,
                      tokens: Tensor) -> Tensor:
        """Joint position ids for this stream's tokens (see ``__init__``)."""
        batch, length = tokens.shape[:2]
        if (self._position_ids_key is not None and sample is not None
                and sample.get(self._position_ids_key) is not None):
            ids = sample[self._position_ids_key]
        elif (self._pad_mask_key is not None and sample is not None
                and sample.get(self._pad_mask_key) is not None):
            ids = torch.cumsum(sample[self._pad_mask_key].to(torch.long),
                               dim=1) - 1
        else:
            ids = torch.arange(length, device=tokens.device
                               ).unsqueeze(0).expand(batch, -1)
        if (self._position_offset_key is not None and sample is not None
                and sample.get(self._position_offset_key) is not None):
            ids = ids + sample[self._position_offset_key].to(torch.long)[:, None]
        if tuple(ids.shape) != (batch, length):
            raise ValueError(
                f"stream {self.spec.name!r}: position ids have shape "
                f"{tuple(ids.shape)}, expected [{batch}, {length}]")
        return ids

    def _rope_tables(self, position_ids: Tensor, dtype: torch.dtype
                     ) -> tuple[Tensor, Tensor]:
        """Cos/sin ``[B, L, head_dim]`` in fp32 then cast, as upstream does."""
        inv = self._inv_freq.to(device=position_ids.device)[None, :, None].float()
        expanded = position_ids[:, None, :].float()
        freqs = (inv @ expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    # ---- the four-stage protocol ----

    def prepare(self, x: Tensor, *, timestep: Tensor | None = None,
                conditions: Any = None,
                sample: Mapping[str, Any] | None = None) -> StreamState:
        """Embed the entry, build the timestep condition and RoPE tables.

        Args:
            x: Raw stream input: action chunk ``[B, T, action_dim]`` for a
                timestep stream, token ids ``[B, L]`` otherwise.
            timestep: ``[B]`` timesteps; required iff ``needs_timestep``.
            conditions: Condition bus; unused by this stream family.
            sample: Whole batch of this step; the prefix entry reads the
                image list and the position-id / pad-mask / offset keys.

        Returns:
            A ``StreamState`` whose ``extras`` hold ``cond`` (the adaRMS
            condition, or None) and ``cos`` / ``sin`` RoPE tables.

        Raises:
            ValueError: If the timestep presence contradicts
                ``needs_timestep``, or the entry width differs from
                ``residual_width``.
        """
        if self.spec.needs_timestep:
            if timestep is None:
                raise ValueError(
                    f"stream {self.spec.name!r} has needs_timestep=True but "
                    "prepare received no timestep")
            cond = self._timestep_cond(timestep)
            noisy = x.to(dtype=self.action_in_proj.weight.dtype)
            tokens = self.action_in_proj(noisy)
        else:
            if timestep is not None:
                raise ValueError(
                    f"stream {self.spec.name!r} has needs_timestep=False but "
                    "received a timestep")
            cond = None
            if self.vision_tower is not None:
                tokens = self._embed_prefix(x, sample)
            elif self.embed_tokens is not None:
                tokens = self.embed_tokens(x) * (self.spec.residual_width ** 0.5)
            else:
                tokens = x
        if tokens.shape[-1] != self.spec.residual_width:
            raise ValueError(
                f"stream {self.spec.name!r}: the entry produced width "
                f"{tokens.shape[-1]} but "
                f"residual_width={self.spec.residual_width}")
        if (self.blocks and self.blocks[0].self_attn.q_proj.weight.dtype
                == torch.bfloat16):
            tokens = tokens.to(torch.bfloat16)
        cos, sin = self._rope_tables(self._position_ids(sample, tokens),
                                      tokens.dtype)
        extras: dict[str, Any] = {"cond": cond, "cos": cos, "sin": sin}
        return StreamState(stream=self.spec.name, hidden=tokens,
                           modulation=None, extras=extras)

    @staticmethod
    def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        """Rotate ``[B, L, H, D]`` with broadcast ``[B, L, D]`` tables."""
        c = cos.unsqueeze(2)
        s = sin.unsqueeze(2)
        return (x * c) + (_rotate_half(x) * s)

    def pre_attn(self, state: StreamState, *, local_layer_id: int) -> QKV:
        """Conditioned input norm, Q/K/V projection, RoPE on q and k."""
        block = self.blocks[local_layer_id]
        cond = state.extras.get("cond")
        normed, gate = block.input_layernorm(state.hidden, cond=cond)
        # post_attn for this layer consumes the pre-norm residual and gate.
        state.extras["residual"] = state.hidden
        state.extras["gate"] = gate
        q, k, v = block.self_attn.project(normed)
        cos, sin = state.extras["cos"], state.extras["sin"]
        return QKV(q=self._apply_rope(q, cos, sin),
                   k=self._apply_rope(k, cos, sin), v=v)

    def post_attn(self, state: StreamState, attn_out: Tensor, *,
                  local_layer_id: int) -> StreamState:
        """Output projection, gated residual, conditioned norm, SwiGLU, residual."""
        block = self.blocks[local_layer_id]
        cond = state.extras.get("cond")
        proj_weight = block.self_attn.o_proj.weight
        if attn_out.dtype != proj_weight.dtype:
            attn_out = attn_out.to(proj_weight.dtype)
        flat = attn_out.reshape(*attn_out.shape[:2], -1)
        out = block.self_attn.o_proj(flat)
        hidden = gated_residual(state.extras["residual"], out,
                                state.extras["gate"])
        after_first = hidden.clone()
        normed, gate = block.post_attention_layernorm(hidden, cond=cond)
        if block.mlp.up_proj.weight.dtype == torch.bfloat16:
            normed = normed.to(dtype=torch.bfloat16)
        hidden = gated_residual(after_first, block.mlp(normed), gate)
        return state.replace_hidden(hidden)

    def finalize(self, state: StreamState) -> StreamState:
        """Apply the final norm, conditioned for a timestep stream."""
        normed, _ = self.norm(state.hidden, state.extras.get("cond"))
        return state.replace_hidden(normed)
