# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""WAN-family DiT primitives and one block (Lane B, L2).

This module is a real algorithm implementation, not a forwarder to the
existing ``wan_video_dit.py``. Submodule names deliberately match the
existing ones (``self_attn.{q,k,v,o,norm_q,norm_k}`` / ``norm1`` / ``norm2``
/ ``norm3`` / ``ffn`` / ``modulation``), so an existing checkpoint only needs
a prefix move to load strictly.

The one structural difference from the existing code is on the
cross-attention KV side: KV is grouped by slot name into
``cross_attn.kv.<slot>.{k,v,norm_k}``, replacing the hardcoded ``k_img`` of
i2v and its convention that "the first 257 tokens are the image". A slot name
is a condition name on ``ConditionBus`` (§4.4), which is where "the Nth
condition input" stops being conflated with "the Nth output head".

A layer is split into ``attention_io`` and ``post_attention``, with the one
attention call in between performed across streams by ``StreamEngine``. That
split is what lets two streams enter the same joint attention (the
non-reorderable step in interfaces §7).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from ..state import QKV

__all__ = [
    "FP32LayerNorm", "RMSNorm", "SelfAttentionIO",
    "SlottedCrossAttention", "WanDiTBlock", "WanSharedTrunk",
    "assemble_freqs_3d", "build_context_projector", "modulate", "rope_apply",
    "rope_freqs_1d", "rope_freqs_3d", "rope_freqs_from_positions",
    "sinusoidal_embedding",
]


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    """Apply ``x * (1 + scale) + shift``.

    This is the only place in the tree that writes this formula. The order of
    ``shift`` and ``scale`` appears both ways in the existing code
    (``scale, shift = ...chunk(2)`` and ``shift, scale = ...``); a swap keeps
    the shapes valid and part of the numeric comparison still passes, so
    named parameters make the order readable at the call site.

    Args:
        x: Input activations.
        shift: Additive term, broadcastable to ``x``.
        scale: Multiplicative term applied as ``1 + scale``.

    Returns:
        The modulated tensor, same shape as ``x``.
    """
    return x * (1 + scale) + shift


def sinusoidal_embedding(width: int, position: Tensor, *,
                         precision: str = "float64") -> Tensor:
    """Build the sinusoidal timestep embedding.

    Args:
        width: Embedding width, i.e. ``StreamSpec.timestep_embed_width``
            (``freq_dim=256`` in the existing code). It is the input width of
            the ``time_embedding`` Linear and is unrelated to
            residual_width. Must be even.
        position: ``[B]`` timestep values.
        precision: ``"float64"`` keeps the existing Wan computation.
            ``"float32"`` is the Diffusers ``Timesteps`` one (LingBot-VA):
            float32 frequencies ``exp(-ln(10000) * i / half)`` and angles.

    Returns:
        ``[B, width]``, the concatenation of cos and sin halves. The float64
        intermediate is kept from the existing code: with t in [0, 1000] the
        float32 phase error is visible.

    Raises:
        ValueError: If ``width`` is odd, if ``position`` is not 1-D, or if
            ``precision`` is unknown.
    """
    if width % 2 != 0:
        raise ValueError(f"sinusoidal_embedding: width must be even, got {width}")
    if position.ndim != 1:
        raise ValueError(
            f"sinusoidal_embedding: position must be 1-D [B], "
            f"got {tuple(position.shape)}"
        )
    half = width // 2
    dtype = position.dtype if position.is_floating_point() else torch.float32
    if precision == "float32":
        exponent = -math.log(10000) * torch.arange(half, dtype=torch.float32, device=position.device)
        angles = position.float()[:, None] * torch.exp(exponent / half)[None, :]
        return torch.cat([angles.cos(), angles.sin()], dim=1).to(dtype)
    if precision != "float64":
        raise ValueError(f"sinusoidal_embedding: precision must be float64 or float32, got {precision!r}")
    scales = torch.pow(
        10000,
        -torch.arange(half, dtype=torch.float64,
                      device=position.device).div(half))
    sinusoid = torch.outer(position.to(torch.float64), scales)
    return torch.cat([sinusoid.cos(), sinusoid.sin()], dim=1).to(dtype)


def _rope_axis(dim: int, positions: Tensor, theta: float, base_dtype: torch.dtype) -> Tensor:
    """Quantize the inverse frequencies before computing the phase in float64."""
    if not base_dtype.is_floating_point:
        raise ValueError(f"RoPE base_dtype must be floating point, got {base_dtype}")
    if dim == 0:
        # Narrow heads allocate all pairs to the temporal axis.
        return positions.new_empty((positions.shape[0], 0), dtype=torch.complex128)
    exponents = torch.arange(0, dim, 2, dtype=torch.float64, device="cpu") / dim
    bases = 1.0 / (theta ** exponents)
    phase = torch.outer(positions.double(), bases.to(dtype=base_dtype, device=positions.device))
    return torch.polar(torch.ones_like(phase), phase)


def rope_freqs_1d(
    dim: int,
    end: int,
    theta: float = 10000.0,
    *,
    base_dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Build a 1-D RoPE frequency table.

    Args:
        dim: Width of the rotated axis. Must be positive and even.
        end: Number of integer positions ``[0, end)``.
        theta: Base of the geometric frequency progression.
        base_dtype: Quantization dtype for the frequency bases before phase
            multiplication (default ``float64``).

    Returns:
        ``[end, dim/2]`` complex tensor.

    Raises:
        ValueError: If ``dim`` is not positive and even.
    """
    if dim <= 0 or dim % 2 != 0:
        raise ValueError(f"rope_freqs_1d: dim must be positive and even, got {dim}")
    return _rope_axis(dim, torch.arange(end, dtype=torch.float64), theta, base_dtype)


def rope_freqs_3d(
    dim: int,
    end: int = 1024,
    theta: float = 10000.0,
    *,
    base_dtype: torch.dtype = torch.float64,
    temporal_positions: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build the three RoPE frequency tables (t, h, w) for 3-D positions.

    The split is kept from the existing code:
    ``dim - 4*(dim//6)`` / ``2*(dim//6)`` / ``2*(dim//6)``. With
    head_dim=128 that is 44 / 42 / 42 (22 + 21 + 21 = 64 on the complex
    side). An even three-way split is a different, non-equivalent weight
    semantics, so do not "fix" it in passing.

    Args:
        dim: Total width, equal to the sum of the three table widths.
        end: Number of integer positions per spatial axis and, by default, time.
        theta: Base of the geometric frequency progression.
        base_dtype: Dtype used to quantize the inverse-frequency base.
        temporal_positions: Optional 1-D time coordinates. All three tables
            are built on the device of these coordinates when supplied.

    Returns:
        The ``(t, h, w)`` tables, each complex.
    """
    if dim <= 0 or dim % 2:
        raise ValueError(f"rope_freqs_3d: dim must be positive and even, got {dim}")
    if temporal_positions is not None and temporal_positions.ndim != 1:
        raise ValueError(f"temporal_positions must be 1-D, got {tuple(temporal_positions.shape)}")
    device = None if temporal_positions is None else temporal_positions.device
    spatial = torch.arange(end, dtype=torch.float64, device=device)
    time = spatial if temporal_positions is None else temporal_positions
    spatial_dim = 2 * (dim // 6)
    temporal = _rope_axis(dim - 2 * spatial_dim, time, theta, base_dtype)
    rows = _rope_axis(spatial_dim, spatial, theta, base_dtype)
    # Keep the public row and column tables independently writable.
    return temporal, rows, rows.clone()


def assemble_freqs_3d(parts: Sequence[Tensor],
                      grid: tuple[int, int, int]) -> Tensor:
    """Expand the three tables over a patch grid into per-token frequencies.

    Args:
        parts: The ``(t, h, w)`` frequency tables.
        grid: Patch grid ``(t, h, w)``.

    Returns:
        ``[t*h*w, 1, dim/2]``. The flattening order is (t, h, w) in C order
        and must match the patchify flatten order and the frame/row/col
        order of ``GeometrySpec.build_labels``. Getting one axis out of step
        across the three does not change the shape, it just encodes a
        spatial position as a temporal one.

    Raises:
        ValueError: If any table has fewer rows than the grid needs. The
            table ``end`` must cover the largest side of
            ``GeometrySpec.patch_grid``.
    """
    t, h, w = grid
    for axis, (table, need) in enumerate(zip(parts, grid, strict=True)):
        if table.shape[0] < need:
            raise ValueError(
                f"assemble_freqs_3d: frequency table for axis {axis} has only "
                f"{table.shape[0]} rows, the grid needs {need}. The table "
                "`end` must cover the largest side of GeometrySpec.patch_grid"
            )
    return torch.cat([
        parts[0][:t].view(t, 1, 1, -1).expand(t, h, w, -1),
        parts[1][:h].view(1, h, 1, -1).expand(t, h, w, -1),
        parts[2][:w].view(1, 1, w, -1).expand(t, h, w, -1),
    ], dim=-1).reshape(t * h * w, 1, -1)


def rope_freqs_from_positions(dim: int, positions: Tensor, theta: float = 10000.0, *,
                              complex_dtype: torch.dtype = torch.complex128) -> Tensor:
    """Build per-token RoPE frequencies from explicit ``(t, h, w)`` coordinates.

    The axis split is the one ``rope_freqs_3d`` uses. Coordinates may be
    fractional or negative, which a lookup table indexed by integer position
    cannot express: LingBot-VA places action steps at ``f + (j + 1) / (T + 1)``
    on the time axis and at -1 on both spatial axes.

    Args:
        dim: Head width, the sum of the three axis widths.
        positions: ``[L, 3]`` coordinates. The phase is computed in float64.
        theta: Base of the geometric frequency progression.
        complex_dtype: ``complex128`` keeps the float64 phase;
            ``complex64`` rounds the phase to float32 before the polar form,
            which is what a float32 rotary kernel consumes.

    Returns:
        ``[L, 1, dim / 2]`` complex frequencies on ``positions``' device.

    Raises:
        ValueError: If ``dim`` is not positive and even, ``positions`` is not
            ``[L, 3]``, or ``complex_dtype`` is not complex.
    """
    if dim <= 0 or dim % 2:
        raise ValueError(f"rope_freqs_from_positions: dim must be positive and even, got {dim}")
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"rope_freqs_from_positions: positions must be [L, 3], got {tuple(positions.shape)}")
    if complex_dtype not in (torch.complex64, torch.complex128):
        raise ValueError(f"rope_freqs_from_positions: complex_dtype must be complex, got {complex_dtype}")
    spatial = 2 * (dim // 6)
    coords = positions.to(torch.float64)
    phases = []
    for axis, width in enumerate((dim - 2 * spatial, spatial, spatial)):
        exponents = torch.arange(0, width, 2, dtype=torch.float64, device=coords.device) / width
        phases.append(coords[:, axis, None] * (1.0 / theta ** exponents))
    phase = torch.cat(phases, dim=-1)
    if complex_dtype is torch.complex64:
        phase = phase.float()
    return torch.polar(torch.ones_like(phase), phase).unsqueeze(1)


def rope_apply(x: Tensor, freqs: Tensor) -> Tensor:
    """Apply RoPE to a 4-D activation tensor.

    The existing function of the same name takes ``[B, L, H*D]`` and
    rearranges internally; this one takes 4-D directly because ``QKV``
    already stores heads and head_dim on separate axes (required by the V3
    check). The numerics are identical.

    The rotation runs in the precision of ``freqs``: ``complex128`` tables
    rotate in float64 (the existing Wan path), ``complex64`` ones in float32.

    Args:
        x: ``[B, L, H, D]`` activations.
        freqs: ``[L, 1, D/2]`` complex frequency table.

    Returns:
        The rotated tensor, same shape and dtype as ``x``.

    Raises:
        ValueError: If ``x`` is not 4-D, or if the table covers fewer
            positions than the sequence length.
    """
    if x.ndim != 4:
        raise ValueError(
            f"rope_apply: x must be 4-D [B, L, H, D], got {tuple(x.shape)}")
    length = x.shape[1]
    if freqs.shape[0] < length:
        raise ValueError(
            f"rope_apply: frequency table covers only {freqs.shape[0]} "
            f"positions, but the sequence length is {length}"
        )
    real = torch.float32 if freqs.dtype == torch.complex64 else torch.float64
    pairs = torch.view_as_complex(
        x.to(real).reshape(*x.shape[:-1], -1, 2))
    rotated = torch.view_as_real(pairs * freqs[:length].to(x.device))
    return rotated.flatten(3).to(x.dtype)


class RMSNorm(nn.Module):
    """RMSNorm with a weight and no bias, with statistics taken in float32.

    It acts on the whole ``attn_width = num_heads * head_dim`` vector, not
    per head. That is the shape the existing ``norm_q`` / ``norm_k`` have;
    making it per head would leave the checkpoint's ``[attn_width]`` tensor
    with nowhere to go.

    Attributes:
        eps: Variance epsilon.
        weight: ``[width]`` learnable scale.
    """

    def __init__(self, width: int, *, eps: float = 1e-6,
                 weight_in_fp32: bool = False) -> None:
        """Create the norm.

        Args:
            width: Vector width, normally ``num_heads * head_dim``.
            eps: Variance epsilon.
            weight_in_fp32: Multiply by the weight in float32 before casting
                back, as TransformerEngine's ``RMSNorm`` does. The default
                casts first and multiplies in the input dtype.
        """
        super().__init__()
        self.eps = eps
        self.weight_in_fp32 = weight_in_fp32
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        """Normalize the last axis by its RMS and scale.

        Args:
            x: Input whose last axis has length ``width``.

        Returns:
            Tensor of the same shape and dtype as ``x``.
        """
        dtype = x.dtype
        x32 = x.float()
        normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.weight_in_fp32:
            return (normed * self.weight.float()).to(dtype)
        return normed.to(dtype) * self.weight


class FP32LayerNorm(nn.LayerNorm):
    """Apply the VPP2 LayerNorm precision policy.

    Compute in float32 with float32 affine parameters when provided, then
    cast the result back to the input dtype.
    """

    def __init__(self, width: int, *, eps: float = 1e-6,
                 elementwise_affine: bool = False) -> None:
        """Create the norm.

        Args:
            width: Normalized width.
            eps: Variance epsilon.
            elementwise_affine: Whether to allocate weight and bias.
        """
        super().__init__(width, eps=eps,
                         elementwise_affine=elementwise_affine)

    def forward(self, x: Tensor) -> Tensor:
        """Normalize in float32 and cast back to the input dtype.

        Args:
            x: Input whose last axis has length ``width``.

        Returns:
            Tensor of the same shape and dtype as ``x``.
        """
        weight = None if self.weight is None else self.weight.float()
        bias = None if self.bias is None else self.bias.float()
        return F.layer_norm(x.float(), self.normalized_shape, weight, bias,
                            self.eps).type_as(x)


NormFactory = Callable[..., nn.Module]
"""``fn(width, *, eps) -> module`` building one q/k RMSNorm."""


def _qk_norm(width: int, *, eps: float, enabled: bool, norm_cls: NormFactory | None) -> nn.Module:
    if not enabled:
        return nn.Identity()
    return (RMSNorm if norm_cls is None else norm_cls)(width, eps=eps)


class SelfAttentionIO(nn.Module):
    """The two halves of self-attention: QKV (``qkv``) and output projection.

    The attention call in between is deliberately absent; the engine does it
    once across streams. The three q/k/v Linears and the o Linear live in
    one class so their submodule names match the existing
    ``self_attn.{q,k,v,o}`` exactly.

    Attributes:
        num_heads: Number of heads.
        head_dim: Per-head width.
    """

    def __init__(self, *, residual_width: int, num_heads: int, head_dim: int,
                 eps: float = 1e-6, qk_norm: bool = True,
                 qk_norm_cls: NormFactory | None = None) -> None:
        """Build the projections and optional q/k norms.

        Args:
            residual_width: Block input and output width.
            num_heads: Number of heads.
            head_dim: Per-head width; attn_width is num_heads * head_dim.
            eps: Epsilon for the q/k RMSNorms.
            qk_norm: When False, ``norm_q`` / ``norm_k`` are Identity.
            qk_norm_cls: Factory for the q/k norms; ``RMSNorm`` by default.
        """
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        attn_width = num_heads * head_dim
        self.q = nn.Linear(residual_width, attn_width)
        self.k = nn.Linear(residual_width, attn_width)
        self.v = nn.Linear(residual_width, attn_width)
        self.o = nn.Linear(attn_width, residual_width)
        self.norm_q = _qk_norm(attn_width, eps=eps, enabled=qk_norm, norm_cls=qk_norm_cls)
        self.norm_k = _qk_norm(attn_width, eps=eps, enabled=qk_norm, norm_cls=qk_norm_cls)

    def _heads(self, flat: Tensor) -> Tensor:
        """Split an ``attn_width`` axis into ``(num_heads, head_dim)``."""
        return flat.unflatten(-1, (self.num_heads, self.head_dim))

    def qkv(self, x: Tensor, *, freqs: Tensor | None) -> QKV:
        """Project the residual into Q/K/V.

        The norms act on the unsplit vector, as in the existing code; head
        splitting and RoPE come after.

        Args:
            x: ``[B, L, residual_width]`` residual.
            freqs: RoPE frequency table, or None to add no positional
                encoding for this stream.

        Returns:
            A ``QKV`` triple, each ``[B, L, H, D]``.
        """
        q = self._heads(self.norm_q(self.q(x)))
        k = self._heads(self.norm_k(self.k(x)))
        v = self._heads(self.v(x))
        if freqs is not None:
            q = rope_apply(q, freqs)
            k = rope_apply(k, freqs)
        return QKV(q=q, k=k, v=v)

    def project(self, attn_out: Tensor) -> Tensor:
        """Project the attention output back to the residual width.

        Args:
            attn_out: ``[B, L, H, D]`` attention output.

        Returns:
            ``[B, L, residual_width]``.
        """
        return self.o(attn_out.flatten(2))


class _CrossKV(nn.Module):
    """KV side of one cross-attention slot.

    Submodule names match the existing ``k`` / ``v`` / ``norm_k``, so the
    i2v ``k_img`` simply becomes "the slot named clip_image".
    """

    def __init__(self, *, context_width: int, attn_width: int,
                 eps: float, qk_norm: bool,
                 qk_norm_cls: NormFactory | None = None) -> None:
        """Build the k/v projections and the optional key norm.

        Args:
            context_width: Width of the condition context tensor.
            attn_width: num_heads * head_dim.
            eps: Epsilon for ``norm_k``.
            qk_norm: When False, ``norm_k`` is Identity.
            qk_norm_cls: Factory for ``norm_k``; ``RMSNorm`` by default.
        """
        super().__init__()
        self.k = nn.Linear(context_width, attn_width)
        self.v = nn.Linear(context_width, attn_width)
        self.norm_k = _qk_norm(attn_width, eps=eps, enabled=qk_norm, norm_cls=qk_norm_cls)


class SlottedCrossAttention(nn.Module):
    """Cross-attention whose KV is grouped by slot name; one slot = one
    condition.

    The existing i2v code packs two conditions into one context tensor and
    splits it by "the first 257 tokens are the image"
    (``wan_video_dit.py:188-204``). That convention computes the wrong thing
    silently once the image token count changes, and the number 257 is
    written separately in three files. Here lookup is by name: a slot name is
    a condition name on ``ConditionBus``, and the length comes from the data.

    Each slot's attention output is summed first and passed through a single
    ``o`` afterwards, as in the existing code. Applying ``o`` per slot and
    then summing would add one bias per slot, which is a different weight
    semantics.

    Attributes:
        slots: Slot names, in the order they are summed.
        num_heads: Number of heads.
        head_dim: Per-head width.
    """

    def __init__(self, *, residual_width: int, num_heads: int, head_dim: int,
                 slots: Sequence[str], eps: float = 1e-6,
                 qk_norm: bool = True,
                 context_widths: Mapping[str, int] | None = None,
                 qk_norm_cls: NormFactory | None = None) -> None:
        """Build the query side and one KV group per slot.

        Args:
            residual_width: Block input and output width.
            num_heads: Number of heads.
            head_dim: Per-head width.
            slots: Slot names; must be non-empty.
            eps: Epsilon for the RMSNorms.
            qk_norm: When False, the q/k norms are Identity.
            context_widths: Per-slot input widths, defaulting to residual_width.
            qk_norm_cls: Factory for the q/k norms; ``RMSNorm`` by default.

        Raises:
            ValueError: If there are no slots, or a width override names
                an undeclared slot or is not a positive integer.
        """
        super().__init__()
        if not slots:
            raise ValueError(
                "SlottedCrossAttention needs at least one slot; a stream "
                "without cross-attention should leave "
                "StreamSpec.cross_kv_slots empty so the caller does not "
                "build this module"
            )
        self.slots = tuple(slots)
        widths = context_widths or {}
        unknown = set(widths) - set(self.slots)
        if unknown:
            raise ValueError(f"cross-attention input widths refer to undeclared slots {sorted(unknown)}")
        if any(type(width) is not int or width <= 0 for width in widths.values()):
            raise ValueError(f"cross-attention input widths must be positive integers, got {widths}")
        self.num_heads = num_heads
        self.head_dim = head_dim
        attn_width = num_heads * head_dim
        self.q = nn.Linear(residual_width, attn_width)
        self.o = nn.Linear(attn_width, residual_width)
        self.norm_q = _qk_norm(attn_width, eps=eps, enabled=qk_norm, norm_cls=qk_norm_cls)
        self.kv = nn.ModuleDict({
            slot: _CrossKV(context_width=widths.get(slot, residual_width),
                           attn_width=attn_width, eps=eps, qk_norm=qk_norm,
                           qk_norm_cls=qk_norm_cls)
            for slot in self.slots
        })

    def forward(self, x: Tensor, context: Mapping[str, Tensor],
                key_valid: Mapping[str, Tensor] | None = None) -> Tensor:
        """Attend from the residual to every condition slot and sum.

        Args:
            x: ``[B, L, W]`` residual providing the queries.
            context: Slot name to ``[B, Lc, slot_width]`` condition tensor. The key
                set must equal the slot set exactly: a missing slot means one
                weight group was not called this step (the loss still goes
                down and its grads are None), an extra key means a condition
                has nowhere to land.
            key_valid: Optional per-slot bool mask, shared ``[B, Lc]`` or
                per-query ``[B, L, Lc]``. True keeps a key. A slot absent from this
                mapping is attended without a mask, which is not the same as
                a mask of all True: the maskless call is the one the existing
                code makes, and keeping it maskless is what makes the
                no-padding case bit-identical.

        Returns:
            ``[B, L, W]`` to be added to the residual by the caller.

        Raises:
            KeyError: If a slot has no context, or if context has a slot this
                layer does not declare, or if ``key_valid`` names a slot this
                layer does not declare.
            ValueError: If a mask has the wrong dtype or shape.
        """
        missing = [slot for slot in self.slots if slot not in context]
        if missing:
            raise KeyError(
                f"SlottedCrossAttention: slots {missing} have no context; "
                f"this layer declares {list(self.slots)}, "
                f"received {sorted(context)}"
            )
        stray = sorted(set(context) - set(self.slots))
        if stray:
            raise KeyError(
                f"SlottedCrossAttention: context has extra slots {stray}; "
                f"this layer declares {list(self.slots)}"
            )
        masks = dict(key_valid or {})
        unknown = sorted(set(masks) - set(self.slots))
        if unknown:
            raise KeyError(
                f"SlottedCrossAttention: key_valid has slots {unknown} that "
                f"this layer does not declare; it declares {list(self.slots)}"
            )
        shape = (self.num_heads, self.head_dim)
        q = self.norm_q(self.q(x)).unflatten(-1, shape).transpose(1, 2)
        total: Tensor | None = None
        for slot in self.slots:
            kv = self.kv[slot]
            ctx = context[slot]
            k = kv.norm_k(kv.k(ctx)).unflatten(-1, shape).transpose(1, 2)
            v = kv.v(ctx).unflatten(-1, shape).transpose(1, 2)
            mask = self._slot_mask(slot, masks.get(slot), ctx, q.shape[-2])
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            total = out if total is None else total + out
        assert total is not None            # slots non-empty per __init__
        return self.o(total.transpose(1, 2).flatten(2))

    @staticmethod
    def _slot_mask(slot: str, mask: Tensor | None, ctx: Tensor, queries: int) -> Tensor | None:
        """View a slot's key mask with broadcast axes for SDPA."""
        if mask is None:
            return None
        batch, length = ctx.shape[:2]
        if mask.dtype != torch.bool:
            raise ValueError(f"SlottedCrossAttention: key_valid[{slot!r}] must be bool")
        if mask.shape == (batch, length):
            return mask[:, None, None, :]
        if mask.shape == (batch, queries, length):
            return mask[:, None, :, :]
        raise ValueError(
            f"SlottedCrossAttention: key_valid[{slot!r}] has shape {tuple(mask.shape)}, "
            f"expected the context's [{batch}, {length}] or [{batch}, {queries}, {length}]")


class _MLPProj(nn.Module):
    """``LayerNorm -> Linear -> GELU -> Linear -> LayerNorm``, held in ``proj``.

    The submodule names stay ``proj.{0,1,3,4}``: the existing CLIP projector
    (``MLPProj`` in ``wan_video_dit.py:301-311``) has exactly this shape, and
    renaming would stop checkpoints from matching.
    """

    def __init__(self, in_width: int, out_width: int) -> None:
        """Build the five-stage projector.

        Args:
            in_width: Input width.
            out_width: Output width.
        """
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_width),
            nn.Linear(in_width, in_width),
            nn.GELU(),
            nn.Linear(in_width, out_width),
            nn.LayerNorm(out_width),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


def build_context_projector(form: str, *, in_width: int,
                            out_width: int) -> nn.Module:
    """Build a condition projector from input width to slot width.

    The provider selects one of three projector forms per slot:
      - ``"mlp2"`` = ``Linear -> GELU(tanh) -> Linear``, the existing
        ``text_embedding`` (``wan_video_dit.py:373-377``);
      - ``"mlp_proj"`` = the five-stage form with two LayerNorms, the
        existing ``img_emb`` (``:398``, the CLIP path).
      - ``"identity"`` passes the condition at its declared width.

    The form lives in ``Spec.params["context_proj"]``. The stream uses the
    projector's output width for that slot's K/V projections in every layer.

    Args:
        form: ``"mlp2"``, ``"mlp_proj"`` or ``"identity"``.
        in_width: Condition width before projection.
        out_width: Width consumed by the cross-attention slot.

    Returns:
        The projector module.

    Raises:
        ValueError: If the projector form or its widths are incompatible.
    """
    if form == "identity":
        if in_width != out_width:
            raise ValueError(f"identity context projector requires matching widths, got {in_width} and {out_width}")
        return nn.Identity()
    if form == "mlp2":
        return nn.Sequential(
            nn.Linear(in_width, out_width),
            nn.GELU(approximate="tanh"),
            nn.Linear(out_width, out_width),
        )
    if form == "mlp_proj":
        return _MLPProj(in_width, out_width)
    raise ValueError(
        f"build_context_projector: unknown projector shape {form!r}; "
        "valid names are 'mlp2', 'mlp_proj' and 'identity'"
    )


class WanDiTBlock(nn.Module):
    """One WAN-family layer, split into ``attention_io`` and ``post_attention``.

    The one joint attention call **must** be inserted between the two halves.
    A single ``forward`` cannot express that, which is why the existing code
    interleaves both streams inside one MoT forward (``mot.py``'s
    ``_build_expert_attention_io`` / ``_mixed_attention`` /
    ``_apply_expert_post_block`` are the hand-written version of this split).

    Empty ``cross_kv_slots`` means ``cross_attn`` and ``norm3`` are not built
    at all, rather than built and never called: building them would put the
    weights in state_dict, consume memory, and make a strict load look
    correct.
    """

    def __init__(self, *, residual_width: int, num_heads: int, head_dim: int,
                 ffn_width: int, num_modulation_slots: int,
                 cross_kv_slots: Sequence[str] = (),
                 eps: float = 1e-6, qk_norm: bool = True,
                 cross_attn_norm: bool = True, cross_kv_widths: Mapping[str, int] | None = None,
                 norm_cls: type[nn.LayerNorm] | None = None,
                 qk_norm_cls: NormFactory | None = None) -> None:
        super().__init__()
        if cross_kv_widths and not cross_kv_slots:
            raise ValueError("WanDiTBlock received cross_kv_widths without cross_kv_slots")
        norm_cls = FP32LayerNorm if norm_cls is None else norm_cls
        self.self_attn = SelfAttentionIO(
            residual_width=residual_width, num_heads=num_heads,
            head_dim=head_dim, eps=eps, qk_norm=qk_norm, qk_norm_cls=qk_norm_cls)
        self.norm1 = norm_cls(residual_width, eps=eps, elementwise_affine=False)
        self.norm2 = norm_cls(residual_width, eps=eps, elementwise_affine=False)
        if cross_kv_slots:
            self.cross_attn = SlottedCrossAttention(
                residual_width=residual_width, num_heads=num_heads,
                head_dim=head_dim, slots=cross_kv_slots, eps=eps,
                qk_norm=qk_norm, context_widths=cross_kv_widths,
                qk_norm_cls=qk_norm_cls)
            self.norm3 = norm_cls(
                residual_width, eps=eps, elementwise_affine=cross_attn_norm)
        else:
            self.cross_attn = None
            self.norm3 = None
        self.ffn = nn.Sequential(
            nn.Linear(residual_width, ffn_width),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_width, residual_width),
        )
        self.modulation = nn.Parameter(
            torch.randn(1, num_modulation_slots, residual_width)
            / residual_width ** 0.5)

    def combine_modulation(self, packed: Tensor) -> Tensor:
        """Add this layer's learnable modulation to the timestep modulation.

        The addition happens once in **every** layer because ``modulation``
        is a per-layer parameter, so it cannot be hoisted into ``prepare``
        and cached once.

        Args:
            packed: ``[B, slots, W]`` timestep modulation for this step.

        Returns:
            ``[B, slots, W]`` sum of the per-layer parameter and ``packed``.

        Raises:
            ValueError: If the slot count of ``packed`` differs from this
                layer's ``modulation`` slot count.
        """
        if packed.shape[-2] != self.modulation.shape[1]:
            raise ValueError(
                f"WanDiTBlock.combine_modulation: timestep modulation has "
                f"{packed.shape[-2]} slots, this layer's learnable "
                f"modulation has {self.modulation.shape[1]}"
            )
        return self.modulation.to(dtype=packed.dtype,
                                  device=packed.device) + packed

    def attention_io(self, x: Tensor, *, shift_msa: Tensor, scale_msa: Tensor,
                     freqs: Tensor | None) -> QKV:
        """Run the first half: norm1, modulation, q/k/v with qk-norm and RoPE.

        No attention is performed here.

        Args:
            x: ``[B, L, W]`` residual.
            shift_msa: Additive modulation for the attention branch.
            scale_msa: Multiplicative modulation for the attention branch.
            freqs: RoPE table, or None for no positional encoding.

        Returns:
            A ``QKV`` triple, each ``[B, L, H, D]``.
        """
        return self.self_attn.qkv(
            modulate(self.norm1(x), shift_msa, scale_msa), freqs=freqs)

    def post_attention(self, x: Tensor, attn_out: Tensor, *,
                       gate_msa: Tensor, shift_mlp: Tensor,
                       scale_mlp: Tensor, gate_mlp: Tensor,
                       context: Mapping[str, Tensor],
                       context_key_valid: Mapping[str, Tensor] | None = None
                       ) -> Tensor:
        """Run the second half of the layer, after the joint attention call.

        The order is: o projection, gated residual, cross-attention, FFN,
        gated residual.

        Args:
            x: ``[B, L, W]`` residual **before** modulation (the
                ``residual_x`` of the existing ``_apply_expert_post_block``).
                Passing the post-modulation copy modulates the residual
                twice; the shapes stay valid and the loss still goes down,
                which makes it one of the hardest defects to spot.
            attn_out: ``[B, L, H, D]`` joint attention output for this stream.
            gate_msa: Gate on the attention branch.
            shift_mlp: Additive modulation for the FFN branch.
            scale_mlp: Multiplicative modulation for the FFN branch.
            gate_mlp: Gate on the FFN branch.
            context: Slot name to condition tensor for cross-attention.
            context_key_valid: Optional per-slot compact or prepared attention masks.

        Returns:
            ``[B, L, W]`` updated residual.

        Raises:
            ValueError: If this block has no ``cross_attn`` but ``context``
                is non-empty.
        """
        x = x + gate_msa * self.self_attn.project(attn_out)
        if self.cross_attn is None:
            if context:
                raise ValueError(
                    f"WanDiTBlock has no cross_attn (cross_kv_slots is "
                    f"empty) but received context slots {sorted(context)}"
                )
        else:
            assert self.norm3 is not None
            x = x + self.cross_attn(self.norm3(x), context,
                                    key_valid=context_key_valid)
        gated = self.ffn(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x + gate_mlp * gated


class WanSharedTrunk(nn.Module):
    """One stack of ``WanDiTBlock`` layers that every stream of a group runs through.

    The parameter namespace of an ``AttentionGroup`` declaring a ``TrunkSpec``:
    the streams keep only their entries (tokenizer, time embedding, RoPE) and
    the layers live here, under ``trunks.<group>.*``. ``SharedTrunkEngine``
    drives it; the trunk itself does no attention and holds no layout.

    Besides the layers it owns the two pieces the streams share once their
    tokens are concatenated:
      ``context_embedding.<slot>``  one projector per cross-attention slot,
                                    applied once per forward
      ``norm_out`` + ``output_modulation``  the shared output norm and its
                                    two-slot modulation (``shift``, ``scale``)
                                    driven by each token's timestep embedding

    Attributes:
        slots: The modulation slot table shared by every stream of the group.
    """

    def __init__(self, *, group: Any, geometry: Any, world: Any,
                 cross_kv_slots: Sequence[str] = (),
                 context_proj: Mapping[str, str] | None = None,
                 eps: float = 1e-6, qk_norm: bool = True,
                 cross_attn_norm: bool = True,
                 norm_cls: type[nn.LayerNorm] | None = None,
                 qk_norm_cls: NormFactory | None = None) -> None:
        """Build the shared layers from the group's (identical) stream shapes.

        Args:
            group: The ``AttentionGroup``; its streams agree on every width.
            geometry: Shared geometry (unused, part of the build context).
            world: The world model spec holding the condition widths.
            cross_kv_slots: The ``TrunkSpec`` slots every layer cross-attends.
            context_proj: Optional slot name to projector form (``mlp2``
                by default).
            eps: Norm epsilon.
            qk_norm: Whether to use RMSNorm on q and k.
            cross_attn_norm: Whether the cross-attention norm is affine.
            norm_cls: LayerNorm implementation for the residual norms.
            qk_norm_cls: Factory for the q/k norms.
        """
        super().__init__()
        del geometry
        spec = group.streams[0]
        width = spec.residual_width
        self.slots = spec.modulation_slots
        forms = dict(context_proj or {})
        unknown = sorted(set(forms) - set(cross_kv_slots))
        if unknown:
            raise ValueError(f"WanSharedTrunk: context_proj names slots {unknown} outside {list(cross_kv_slots)}")
        self.context_embedding = nn.ModuleDict({
            slot: build_context_projector(forms.get(slot, "mlp2"),
                                          in_width=_slot_width(world, slot), out_width=width)
            for slot in cross_kv_slots
        })
        self.blocks = nn.ModuleList([
            WanDiTBlock(residual_width=width, num_heads=spec.num_heads, head_dim=spec.head_dim,
                        ffn_width=spec.mlp_width, num_modulation_slots=self.slots.width,
                        cross_kv_slots=tuple(cross_kv_slots), eps=eps, qk_norm=qk_norm,
                        cross_attn_norm=cross_attn_norm, norm_cls=norm_cls, qk_norm_cls=qk_norm_cls)
            for _ in range(group.num_layers)
        ])
        norm_cls = FP32LayerNorm if norm_cls is None else norm_cls
        self.norm_out = norm_cls(width, eps=eps, elementwise_affine=False)
        self.output_modulation = nn.Parameter(torch.randn(1, 2, width) / width ** 0.5)

    def embed_context(self, conditions: Any) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Project each cross-attention slot once for every layer.

        Args:
            conditions: The step's ``ConditionBus``.

        Returns:
            Slot name to projected ``[B, Lc, W]`` context, and slot name to
            ``[B, Lc]`` key mask for the slots whose condition carries one.
        """
        context: dict[str, Tensor] = {}
        masks: dict[str, Tensor] = {}
        for slot, projector in self.context_embedding.items():
            condition = conditions.require(slot)
            context[slot] = projector(condition.value)
            if condition.key_valid is not None:
                masks[slot] = condition.key_valid
        return context, masks

    def layer_slots(self, layer_id: int, modulation: Tensor) -> dict[str, Tensor]:
        """Add one layer's learnable modulation to ``[B, L, slots, W]`` and unpack it."""
        block = self.blocks[layer_id]
        return self.slots.unpack(block.combine_modulation(modulation), slot_axis=-2)

    def finalize(self, hidden: Tensor, t_embed: Tensor) -> Tensor:
        """Shared output norm with per-token ``(shift, scale)`` from ``t_embed``.

        Args:
            hidden: ``[B, L, W]`` residual after the last layer.
            t_embed: ``[B, L, W]`` per-token timestep embedding.

        Returns:
            ``[B, L, W]`` ready for the per-stream output heads.
        """
        table = self.output_modulation.to(dtype=hidden.dtype) + t_embed.to(dtype=hidden.dtype).unsqueeze(-2)
        shift, scale = table.unbind(dim=-2)
        return modulate(self.norm_out(hidden), shift, scale)


def _slot_width(world: Any, slot: str) -> int:
    width = world.condition(slot).width
    if width is None:
        raise ValueError(f"condition {slot!r} feeds a trunk cross-attention slot but declares no width")
    return width
