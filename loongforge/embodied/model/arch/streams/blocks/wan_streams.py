# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``StreamModule`` implementations for the two WAN-family streams (Lane B, L2).

``WanDiTStream`` owns all parameters of one stream and implements the
four-stage protocol. ``WanVideoStream`` and ``ActionStream`` override only two
things, the **entry** and the **positional encoding**: the first uses a
``Conv3d`` patchify plus 3-D RoPE, the second a single ``Linear`` plus 1-D
RoPE. The in-layer algorithm of both streams is identical
(``WanDiTBlock``), which is why they can be packed into the same joint
attention, and that is the whole of MoT's "two parameter sets, one attention".

Every shape fact is read from the spec; this module contains no magic
numbers:
  - residual width / heads / head width / layer count / FFN width /
    modulation slots / cross-attention slots come from ``StreamSpec``;
  - entry channel count comes from
    ``geometry.latent_channels + world.concat_channels(name)``;
  - condition projector input width comes from ``world.condition(slot).width``;
  - token count comes from ``geometry.padded_seq_len`` /
    ``geometry.action_horizon``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from ...geometry import GeometrySpec
from ..conditions import ConditionBus, InjectionKind
from ..spec import StreamSpec
from ..state import QKV, StreamState
from .wan_dit import (
    WanDiTBlock,
    build_context_projector,
    rope_freqs_from_positions,
    assemble_freqs_3d,
    rope_freqs_1d,
    rope_freqs_3d,
    sinusoidal_embedding,
)

if TYPE_CHECKING:          # typing only; not imported at runtime so that
                           # spec and streams do not form an import cycle
    from ...spec.world import WorldModelSpec

__all__ = ["ActionStream", "WanDeltaVideoStream", "WanDiTStream",
           "WanTrunkActionEntry", "WanTrunkVideoEntry", "WanVideoStream",
           "build_context_projector", "pack_cross_kv"]


def pack_cross_kv(state: StreamState) -> StreamState:
    """Match the strides of a concatenated context sliced by slot.

    VPP2 projects image and text keys from views of the same batch storage.
    Independent contiguous tensors can change the projection's rounding.
    Leave incompatible slots separate to preserve their widths and dtypes.
    """
    context = state.extras["cross_kv"]
    if len(context) <= 1:
        return state
    if len({(value.shape[-1], value.dtype, value.device) for value in context.values()}) != 1:
        return state
    packed = torch.cat(tuple(context.values()), dim=1)
    sliced: dict[str, Tensor] = {}
    offset = 0
    for name, value in context.items():
        length = value.shape[1]
        sliced[name] = packed[:, offset:offset + length]
        offset += length
    return replace(state, extras={**state.extras, "cross_kv": sliced})


def _condition_width(world: WorldModelSpec, slot: str) -> int:
    """Return a condition's declared width, raising if it has none.

    ``ConditionSpec.width is None`` means "this condition enters no weight
    shape", yet the projector of a cross-attention slot needs exactly that
    width. When the two contradict each other it must fail at construction
    time; otherwise the width has to be inferred from the first batch during
    forward, which is what the existing engine does.

    Args:
        world: The world model spec holding the condition table.
        slot: Condition name.

    Returns:
        The condition width in features.

    Raises:
        ValueError: If the condition declares no ``width``.
    """
    width = world.condition(slot).width
    if width is None:
        raise ValueError(
            f"condition {slot!r} declares no width but it is a cross-attn "
            "slot of some stream; the cross-attn condition projector needs "
            "that width to build its Linear"
        )
    return width


class WanDiTStream(nn.Module):
    """All parameters of one WAN-family stream plus the four-stage protocol.

    The two subclasses override only the entry and the positional encoding.

    Parameter list (submodule names match the existing code, so a checkpoint
    only needs a prefix move):
      ``context_embedding.<slot>``  one condition projector per cross-attn slot
      ``time_embedding``            sinusoidal embedding to residual width
                                    (only when ``needs_timestep``)
      ``time_projection``           residual width to slots * residual width
                                    (same condition)
      ``blocks.<i>``                one ``WanDiTBlock`` per layer
    The entry (``patch_embedding`` / ``action_encoder``) is built in the
    subclass; it is the one parameter group where the two streams differ.

    ``world`` is required: condition widths (``ConditionSpec.width``) and the
    channel-concat channel count live only in ``WorldModelSpec``, and letting
    a stream walk the condition table itself would create a second
    implementation of "slot name to width".

    Attributes:
        spec: The stream spec this module was built from.
        geometry: Shared geometry, the single source of static shapes.
        world: The world model spec holding conditions.
    """

    def __init__(self, *, spec: StreamSpec, geometry: GeometrySpec,
                 world: WorldModelSpec, context_proj: Mapping[str, str] | None = None,
                 eps: float = 1e-6, qk_norm: bool = True,
                 cross_attn_norm: bool = True, norm_cls: type[nn.LayerNorm] | None = None,
                 cross_attn_contiguous_mask: bool = False,
                 timestep_first: bool = False,
                 rope_base_dtype: torch.dtype | None = None,
                 layers_in_trunk: bool = False,
                 timestep_precision: str = "float64",
                 qk_norm_cls: Any = None) -> None:
        """Build the per-stream parameters from the spec.

        Args:
            spec: Stream spec: widths, layer count, modulation and
                cross-attention slots.
            geometry: Shared geometry.
            world: World model spec holding the condition table.
            context_proj: Optional slot name to projector shape name; slots
                not listed default to ``"mlp2"``.
            eps: Epsilon for the norms inside each block.
            qk_norm: Whether to use RMSNorm on q and k.
            cross_attn_norm: Whether ``norm3`` is affine.
            norm_cls: LayerNorm implementation for the block residuals.
            cross_attn_contiguous_mask: Expand each key mask to a contiguous
                per-query mask once during stream preparation.
            timestep_first: Evaluate timestep embedding before token/context
                projections to preserve ZeRO bucket ordering.
            rope_base_dtype: Explicit inverse-frequency base precision for RoPE
                construction; ``None`` uses ``torch.float64``.
            layers_in_trunk: Build no layers: the stream's attention group
                declares a ``TrunkSpec`` whose shared layers run every stream.
                The module then holds only the entry, the timestep embedding
                and the positional encoding.
            timestep_precision: ``sinusoidal_embedding`` precision of the
                timestep features.
            qk_norm_cls: Factory for the q/k norms; ``RMSNorm`` by default.

        Raises:
            ValueError: If ``context_proj`` names a slot that is not in
                ``spec.cross_kv_slots``.
        """
        super().__init__()
        self.spec = spec
        self.geometry = geometry
        self.world = world
        self._timestep_first = timestep_first
        self._timestep_precision = timestep_precision
        if layers_in_trunk and spec.cross_kv_slots:
            raise ValueError(
                f"stream {spec.name!r}: layers_in_trunk moves cross-attention into the trunk, "
                f"so the stream must declare no cross_kv_slots, got {list(spec.cross_kv_slots)}")
        self._cross_attn_contiguous_mask = cross_attn_contiguous_mask
        self._rope_base_dtype = torch.float64 if rope_base_dtype is None else rope_base_dtype
        width = spec.residual_width
        forms = dict(context_proj or {})
        unknown = sorted(set(forms) - set(spec.cross_kv_slots))
        if unknown:
            raise ValueError(
                f"stream {spec.name!r}: params['context_proj'] gives "
                f"projector shapes for slots {unknown}, which are absent "
                f"from this stream's cross_kv_slots="
                f"{list(spec.cross_kv_slots)}"
            )
        self.context_embedding = nn.ModuleDict()
        kv_widths: dict[str, int] = {}
        for slot in spec.cross_kv_slots:
            form = forms.get(slot, "mlp2")
            in_width = _condition_width(world, slot)
            out_width = in_width if form == "identity" else width
            self.context_embedding[slot] = build_context_projector(
                form, in_width=in_width, out_width=out_width)
            if out_width != width:
                kv_widths[slot] = out_width
        if spec.needs_timestep:
            embed_width = spec.timestep_embed_width
            assert embed_width is not None      # guaranteed by __post_init__
            self.time_embedding = nn.Sequential(
                nn.Linear(embed_width, width), nn.SiLU(),
                nn.Linear(width, width))
            self.time_projection = nn.Sequential(
                nn.SiLU(),
                nn.Linear(width, width * spec.modulation_slots.width))
        else:
            self.time_embedding = None
            self.time_projection = None
        self.blocks = nn.ModuleList([] if layers_in_trunk else [
            WanDiTBlock(
                residual_width=width, num_heads=spec.num_heads,
                head_dim=spec.head_dim, ffn_width=spec.mlp_width,
                num_modulation_slots=spec.modulation_slots.width,
                cross_kv_slots=spec.cross_kv_slots, eps=eps,
                qk_norm=qk_norm, cross_attn_norm=cross_attn_norm,
                cross_kv_widths=kv_widths, norm_cls=norm_cls,
                qk_norm_cls=qk_norm_cls)
            for _ in range(spec.num_layers)
        ])
        # Per-token RoPE frequency table, ``[L, 1, head_dim/2]`` complex;
        # None means no rotation is applied. Subclasses fill it in their own
        # __init__. It is deliberately **not** a buffer: a complex tensor
        # cannot survive ``Module.to(dtype=bf16)``, and the existing
        # checkpoints have no such key, so registering a buffer would add an
        # unexpected key to a strict load.
        self._freqs: Tensor | None = None

    @property
    def rope_base_dtype(self) -> torch.dtype:
        """Inverse-frequency base precision used to construct RoPE tables."""
        return self._rope_base_dtype

    # ---- the two things a subclass must provide ----

    def _embed(self, x: Tensor, bus: ConditionBus | None) -> Tensor:
        """Turn the raw input tensor into ``[B, L, residual_width]``.

        The entry parameters live in the subclass.

        Args:
            x: Raw stream input.
            bus: Condition bus, or None when the stream needs no conditions.

        Returns:
            ``[B, L, residual_width]`` tokens.

        Raises:
            NotImplementedError: Always; subclasses override this.
        """
        raise NotImplementedError

    # ---- the four-stage protocol ----

    def prepare(self, x: Tensor, *, timestep: Tensor | None = None,
                conditions: ConditionBus | None = None) -> StreamState:
        """Tokenize, embed the timestep, and project the conditions in one go.

        Cross-attention conditions are projected **once** here and stored in
        ``extras["cross_kv"]``. The existing code re-projects them in every
        layer even though there is only one projector, which is pure waste.

        Args:
            x: Raw stream input for ``_embed``.
            timestep: ``[B]`` timesteps; required iff ``needs_timestep``. A
                stream declaring ``token_timestep`` also accepts the
                per-frame form its ``_expand_timestep`` documents.
            conditions: Condition bus; required if the stream declares
                cross-attention or channel-concat conditions.

        Returns:
            A ``StreamState`` with hidden tokens, optional modulation, and
            ``extras`` holding ``cross_kv`` and, when applicable,
            ``t_embed``. Each optional ``cross_kv_mask`` entry is a boolean
            key mask ``[B, Lc]`` or its contiguous expansion ``[B, L, Lc]``.
            Without ``token_timestep`` the modulation is
            ``[B, slots, W]`` and ``t_embed`` is ``[B, W]``; with it they
            gain a token axis. Modulation covers all stream tokens, while
            ``t_embed`` covers only the original positions used by the video
            output head, including alignment slots.

        Raises:
            ValueError: If the entry output width differs from
                ``residual_width``, if ``timestep`` is passed to a stream
                with ``needs_timestep=False``, or if it is missing for a
                stream with ``needs_timestep=True``.
        """
        self._ensure_freqs_device(x.device)
        if self._timestep_first:
            t_embed, modulation = self._embed_timestep(timestep)
            tokens = self._embed(x, conditions)
            context = self._embed_context(conditions)
        else:
            tokens = self._embed(x, conditions)
            context = self._embed_context(conditions)
            t_embed, modulation = self._embed_timestep(timestep)
        if tokens.shape[-1] != self.spec.residual_width:
            raise ValueError(
                f"stream {self.spec.name!r}: the entry produced width "
                f"{tokens.shape[-1]} but "
                f"residual_width={self.spec.residual_width}"
            )
        tokens, modulation = self._finalize_prepared(tokens, t_embed, modulation)
        return self._build_state(tokens, context, t_embed, modulation)

    def _ensure_freqs_device(self, device: torch.device) -> None:
        """Optional hook for subclasses that rebuild derived RoPE tables on ``device``."""

    def _finalize_prepared(
        self, tokens: Tensor, t_embed: Tensor | None, modulation: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        """Optional hook for subclasses that append static tokens after entry projections."""
        return tokens, modulation

    def _embed_timestep(self, timestep: Tensor | None) -> tuple[Tensor | None, Tensor | None]:
        if self.time_embedding is None:
            if timestep is not None:
                raise ValueError(
                    f"stream {self.spec.name!r} has needs_timestep=False "
                    "but received a timestep; it has no time_embedding to "
                    "consume it"
                )
            return None, None
        if timestep is None:
            raise ValueError(
                f"stream {self.spec.name!r} has needs_timestep=True but "
                "prepare received no timestep (V5 should have caught "
                "this at construction time)"
            )
        return self._project_timestep(self._expand_timestep(timestep))

    def _build_state(
        self, tokens: Tensor, context: tuple[dict[str, Tensor], dict[str, Tensor]],
        t_embed: Tensor | None, modulation: Tensor | None,
    ) -> StreamState:
        """Pack the outputs of the stream's entry projections."""
        cross_kv, context_key_valid = context
        # Share this forward's device-local RoPE table across all layers and Q/K.
        freqs = None if self._freqs is None else self._freqs[:tokens.shape[1]].to(device=tokens.device)
        extras: dict[str, Any] = {"cross_kv": cross_kv, "freqs": freqs}
        if context_key_valid:
            if self._cross_attn_contiguous_mask:
                # Query length is final only after appending auxiliary tokens.
                context_key_valid = {
                    slot: valid[:, None, :].expand(-1, tokens.shape[1], -1).contiguous()
                    for slot, valid in context_key_valid.items()
                }
            extras["cross_kv_mask"] = context_key_valid
        if t_embed is not None:
            extras["t_embed"] = t_embed
        return pack_cross_kv(StreamState(stream=self.spec.name, hidden=tokens,
                                         modulation=modulation, extras=extras))

    def _project_timestep(self, values: Tensor) -> tuple[Tensor, Tensor]:
        """Project timesteps already expanded to their stream positions."""
        assert self.spec.timestep_embed_width is not None
        assert self.time_embedding is not None
        assert self.time_projection is not None
        time_input = sinusoidal_embedding(
            self.spec.timestep_embed_width, values.reshape(-1),
            precision=self._timestep_precision)
        t_embed = self.time_embedding(
            time_input.to(dtype=self.time_embedding[0].weight.dtype))
        if self.spec.token_timestep is not None:
            t_embed = t_embed.unflatten(0, tuple(values.shape))
        modulation = self.time_projection(t_embed).unflatten(
            -1, (self.spec.modulation_slots.width, self.spec.residual_width))
        return t_embed, modulation

    def _block(self, local_layer_id: int) -> WanDiTBlock:
        if not self.blocks:
            raise RuntimeError(
                f"stream {self.spec.name!r} was built with layers_in_trunk=True; its layers run in "
                "the attention group's trunk (SharedTrunkEngine), not through pre_attn/post_attn")
        return self.blocks[local_layer_id]

    def pre_attn(self, state: StreamState, *, local_layer_id: int) -> QKV:
        block = self._block(local_layer_id)
        slots = self._modulation(block, state)
        return block.attention_io(state.hidden,
                                  shift_msa=slots["shift_msa"],
                                  scale_msa=slots["scale_msa"],
                                  freqs=state.extras["freqs"])

    def post_attn(self, state: StreamState, attn_out: Tensor, *,
                  local_layer_id: int) -> StreamState:
        block = self._block(local_layer_id)
        slots = self._modulation(block, state)
        hidden = block.post_attention(
            state.hidden, attn_out,
            gate_msa=slots["gate_msa"], shift_mlp=slots["shift_mlp"],
            scale_mlp=slots["scale_mlp"], gate_mlp=slots["gate_mlp"],
            context=state.extras.get("cross_kv", {}),
            context_key_valid=state.extras.get("cross_kv_mask"))
        return state.replace_hidden(hidden)

    def finalize(self, state: StreamState) -> StreamState:
        """Return the state unchanged.

        The final norm of the WAN family lives in the output head (L4), not
        in the stream.

        Args:
            state: The state after the last layer.

        Returns:
            The same state object.
        """
        return state

    # ---- internals ----

    def _expand_timestep(self, timestep: Tensor) -> Tensor:
        """Return the timestep values the modulation is built from.

        The base behaviour is the per-sample one: ``[B]`` passes through
        untouched. Per-token modulation needs a token axis to broadcast
        along, which only a concrete stream geometry can supply, so the
        stream implementation that has one overrides this.

        Args:
            timestep: The timestep as ``prepare`` received it.

        Returns:
            The values to embed, of any shape; ``prepare`` restores that
            shape after the flattened sinusoidal embedding.

        Raises:
            ValueError: If the spec declares ``token_timestep`` but this
                implementation only supports the per-sample form.
        """
        if self.spec.token_timestep is None:
            return timestep
        raise ValueError(
            f"stream {self.spec.name!r} declares token_timestep but its "
            f"implementation {type(self).__name__} supports only per-sample "
            "timestep modulation; per-token modulation needs an axis to "
            "broadcast the timestep along"
        )

    def _embed_context(
            self, bus: ConditionBus | None
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Fetch each cross-attn condition by slot name and project it once.

        An empty slot set returns two empty dicts without touching the bus.

        ``APPEND_TO_SLOT`` conditions are concatenated onto the tail of the
        host slot along the token axis (``torch.cat(..., dim=1)``) **before**
        projection, so they share the host's single ``k/v/norm_k`` group.
        Concatenating after projection would need one projection per piece,
        while the existing code has only one projector (the proprio tensor in
        ``vpp2.py:520-539`` is concatenated ahead of ``text_embedding``).

        Concatenation order comes from ``WorldModelSpec.appended_to``
        (declaration order), not from dictionary order or bus insertion
        order.

        The key padding masks are concatenated in that same order, so they
        cannot drift out of step with the context. A slot whose pieces all
        carry ``key_valid=None`` is **left out** of the mask dict rather than
        given a mask of all True: the maskless attention call is the one the
        existing code makes, and that is what keeps the no-padding case
        bit-identical.

        Args:
            bus: Condition bus, or None.

        Returns:
            A pair: slot name to ``[B, Lc, slot_width]`` projected
            condition, and slot name to ``[B, Lc]`` bool key padding mask
            holding only the slots that have one.

        Raises:
            ValueError: If the stream declares cross-attention slots but no
                bus was passed to ``prepare``.
        """
        if not self.spec.cross_kv_slots:
            return {}, {}
        if bus is None:
            raise ValueError(
                f"stream {self.spec.name!r} declares cross_kv_slots "
                f"{list(self.spec.cross_kv_slots)} but prepare received no "
                "condition bus"
            )
        out: dict[str, Tensor] = {}
        masks: dict[str, Tensor] = {}
        for slot in self.spec.cross_kv_slots:
            pieces = [bus.require(slot)]
            pieces.extend(bus.require(extra) for extra
                          in self.world.appended_to(slot, self.spec.name))
            values = [piece.value for piece in pieces]
            raw = values[0] if len(values) == 1 else torch.cat(values, dim=1)
            out[slot] = self.context_embedding[slot](raw)
            if any(piece.key_valid is not None for piece in pieces):
                masks[slot] = torch.cat(
                    [piece.key_valid if piece.key_valid is not None
                     else piece.value.new_ones(piece.value.shape[:2],
                                               dtype=torch.bool)
                     for piece in pieces], dim=1)
        return out, masks

    def _modulation(self, block: WanDiTBlock,
                    state: StreamState) -> dict[str, Tensor]:
        """Return this layer's modulation slots, each broadcastable over L.

        Each slot is ``[B, 1, W]``, or ``[1, 1, W]`` when the stream has no
        timestep modulation, or ``[B, L, W]`` when the spec declares
        ``token_timestep``.

        ``unpack`` uses ``unbind``, which **removes** the slot axis, so the
        broadcast axis has to be added back in the per-sample case. Skipping
        that step multiplies the residual by a ``[B, W]`` tensor as if it
        were ``[B, L]``, and the shapes happen to be valid. In the per-token
        case the axis is already there and adding another one would be the
        mirror-image defect.

        Which case applies is read from the spec, never from
        ``packed.ndim``. The pattern being replaced is
        ``has_seq = len(t_mod.shape) == 4`` (``fastwam/wan/dit.py:439``),
        which silently takes the wrong branch as soon as a shape changes.

        The slot axis itself is pinned to ``-2`` and so is the same in both
        cases: the slots sit immediately left of the width in every layout.

        ``state.modulation is None`` (a condition-only stream) falls back to
        zeros, so the formula degrades to "per-layer learnable modulation
        only" without an extra branch.

        Args:
            block: The layer whose learnable modulation is used.
            state: Current stream state.

        Returns:
            Slot name to broadcastable modulation tensor.
        """
        slots = self.spec.modulation_slots
        packed = state.modulation
        if packed is None:
            packed = block.modulation.new_zeros((1, slots.width, 1))
        unpacked = slots.unpack(block.combine_modulation(packed),
                                slot_axis=-2)
        if self.spec.token_timestep is not None:
            return unpacked
        return {name: tensor.unsqueeze(1)
                for name, tensor in unpacked.items()}


def _pad_tokens(tokens: Tensor, total: int) -> Tensor:
    """Zero-pad ``[B, L, W]`` up to ``total`` tokens.

    The alignment length comes from ``GeometrySpec.padded_seq_len``, the
    single source of static shapes (INV-2). Padded positions carry
    ``is_padding=True`` in the labels and visibility masks them out, so the padding
    value does not affect the result; zero is used so their grads are
    explicitly 0 instead of NaN.

    Args:
        tokens: ``[B, L, W]`` tokens.
        total: Target token count.

    Returns:
        ``[B, total, W]``.

    Raises:
        ValueError: If ``L`` already exceeds ``total``.
    """
    length = tokens.shape[1]
    if length == total:
        return tokens
    if length > total:
        raise ValueError(
            f"the entry produced {length} tokens, more than "
            f"padded_seq_len={total}"
        )
    pad = tokens.new_zeros((tokens.shape[0], total - length, tokens.shape[2]))
    return torch.cat([tokens, pad], dim=1)


def _pad_freqs(freqs: Tensor, geometry: GeometrySpec) -> Tensor:
    """Insert identity rotations between video patches and any appended tokens."""
    real = geometry.video_seq_len
    padding = geometry.padded_seq_len - real
    if not padding:
        return freqs
    ones = freqs.new_ones((padding, *freqs.shape[1:]))
    return torch.cat((freqs[:real], ones, freqs[real:]))


class WanVideoStream(WanDiTStream):
    """Video stream: ``Conv3d`` patchify entry plus 3-D RoPE.

    The entry channel count is **derived**: ``geometry.latent_channels``
    plus the summed width of all ``CHANNEL_CONCAT`` conditions
    (``world.concat_channels``). The existing ``in_dim=36`` is
    16 + 4 (mask) + 16 (condition-frame latent).

    Concatenation **order** follows the declaration order of the condition
    table. Changing the order changes the weight layout of the entry
    convolution, so it needs one single source rather than being left to
    dictionary order inside forward.
    """

    def __init__(self, *, spec: StreamSpec, geometry: GeometrySpec,
                 world: WorldModelSpec, rope_end: int = 1024,
                 **kwargs: Any) -> None:
        """Build the patchify entry and the 3-D RoPE table.

        Args:
            spec: Stream spec.
            geometry: Shared geometry; supplies latent channels, patch size,
                patch grid, and padded sequence length.
            world: World model spec; supplies the channel-concat conditions.
            rope_end: Number of positions tabulated per RoPE axis.
            **kwargs: Forwarded to ``WanDiTStream.__init__``.
        """
        super().__init__(spec=spec, geometry=geometry, world=world, **kwargs)
        self._concat_slots = tuple(
            cond.name for cond in world.conditions
            if cond.kind is InjectionKind.CHANNEL_CONCAT
            and spec.name in cond.targets
        )
        in_channels = geometry.latent_channels + world.concat_channels(spec.name)
        self.patch_embedding = nn.Conv3d(
            in_channels, spec.residual_width,
            kernel_size=geometry.patch_size, stride=geometry.patch_size)
        self._rope_end = rope_end
        # Derived, non-buffer data must remain real even during meta builds:
        # to_empty/load_state_dict only materialize parameters and buffers.
        self._freqs = self._init_rope_freqs(torch.device("cpu"))

    def _init_rope_freqs(self, device: torch.device) -> Tensor:
        with torch.device(device):
            parts = rope_freqs_3d(self.spec.head_dim, self._rope_end, base_dtype=self._rope_base_dtype)
        return _pad_freqs(assemble_freqs_3d(parts, self.geometry.patch_grid), self.geometry)

    def _embed(self, x: Tensor, bus: ConditionBus | None) -> Tensor:
        """Concatenate channel conditions, patchify, flatten, and pad.

        Args:
            x: ``[B, C, F, H, W]`` latent, with C = latent_channels.
            bus: Condition bus; required if this stream has channel-concat
                conditions.

        Returns:
            ``[B, padded_seq_len, residual_width]`` tokens.

        Raises:
            ValueError: If ``x`` is not 5-D, if its channel count differs
                from ``geometry.latent_channels``, or if channel-concat
                conditions are declared but no bus was passed.
        """
        if x.ndim != 5:
            raise ValueError(
                f"stream {self.spec.name!r}: the entry takes 5-D "
                f"[B, C, F, H, W], got {tuple(x.shape)}"
            )
        if x.shape[1] != self.geometry.latent_channels:
            raise ValueError(
                f"stream {self.spec.name!r}: the entry takes "
                f"{self.geometry.latent_channels} latent channels "
                f"(geometry.latent_channels), got {x.shape[1]}; "
                "channel-concat conditions are fetched from the bus by this "
                "method, do not concatenate them beforehand"
            )
        if self._concat_slots:
            if bus is None:
                raise ValueError(
                    f"stream {self.spec.name!r} has channel-concat "
                    f"conditions {list(self._concat_slots)} but prepare "
                    "received no condition bus"
                )
            x = torch.cat([x] + [bus.require(slot).value
                                 for slot in self._concat_slots], dim=1)
        tokens = self.patch_embedding(x).flatten(2).transpose(1, 2)
        return _pad_tokens(tokens, self.geometry.padded_seq_len)

    def _expand_timestep(self, timestep: Tensor) -> Tensor:
        """Broadcast the timestep over the frame axis, pinning a clean prefix.

        Only runs when the spec declares ``token_timestep``; without it the
        base per-sample path is kept, so VPP2 is untouched.

        Two input forms are accepted, matching the two existing call sites:
          - ``[B]``, one sampled timestep per sample, which every noised
            frame shares (fastwam ``wan/dit.py:762-779``, InternW0-Delta
            ``wan_video_dit.py:820-823``);
          - ``[B, F - clean_prefix]``, one timestep per noised frame, which
            an L3 ``BroadcastSpec(axes=("frame",))`` produces
            (InternW0-Delta ``wan_video_dit.py:824-825``).
        The clean prefix is **never** part of the input: its value is not
        sampled but fixed at 0, so accepting it would let a caller pass a
        value that is then discarded.

        Padding rows added by ``align_to`` get timestep 0. Those positions
        are masked out of attention and cut off before the head, so the
        value is unobservable; 0 is used because it is the one value already
        meaningful in this tensor.

        Args:
            timestep: ``[B]`` or ``[B, F - clean_prefix]`` timesteps.

        Returns:
            ``[B, padded_seq_len]`` per-token timesteps.

        Raises:
            ValueError: If ``timestep`` is neither of the two accepted
                shapes, or if ``clean_prefix`` is not smaller than the latent
                frame count.
        """
        scope = self.spec.token_timestep
        if scope is None:
            return timestep
        frames = self.geometry.patch_grid[0]
        noised = frames - scope.clean_prefix
        if noised <= 0:
            raise ValueError(
                f"stream {self.spec.name!r}: token_timestep.clean_prefix="
                f"{scope.clean_prefix} leaves no noised frame out of the "
                f"{frames} latent frames of geometry.patch_grid"
            )
        batch = timestep.shape[0]
        if timestep.ndim == 1:
            per_frame = timestep[:, None].expand(batch, noised)
        elif timestep.ndim == 2 and timestep.shape[1] == noised:
            per_frame = timestep
        else:
            raise ValueError(
                f"stream {self.spec.name!r} declares token_timestep, so its "
                f"timestep must be [B] or [B, {noised}] (the noised frames, "
                f"i.e. patch_grid[0]={frames} minus clean_prefix="
                f"{scope.clean_prefix}), got {tuple(timestep.shape)}"
            )
        if scope.clean_prefix:
            per_frame = torch.cat(
                [per_frame.new_zeros((batch, scope.clean_prefix)), per_frame],
                dim=1)
        tokens = per_frame[:, :, None].expand(
            batch, frames, self.geometry.tokens_per_frame).reshape(batch, -1)
        missing = self.geometry.padded_seq_len - tokens.shape[1]
        if missing:
            tokens = torch.cat([tokens, tokens.new_zeros((batch, missing))],
                               dim=1)
        return tokens


class WanDeltaVideoStream(WanVideoStream):
    """WAN video stream extended with one static spatial future-delta query map."""

    def __init__(self, *, spec: StreamSpec, geometry: GeometrySpec,
                 world: WorldModelSpec, **kwargs: Any) -> None:
        timestep = spec.token_timestep
        if timestep is None or timestep.clean_prefix < 1:
            raise ValueError(
                "WanDeltaVideoStream requires token_timestep with clean_prefix >= 1 "
                "so the future-delta query can locate the current frame"
            )
        super().__init__(spec=spec, geometry=geometry, world=world, **kwargs)
        num_tokens = geometry.tokens_per_frame
        reference = next(self.parameters())
        self.future_delta_queries = nn.Parameter(
            torch.randn(1, num_tokens, spec.residual_width,
                        device=reference.device, dtype=reference.dtype)
            / spec.residual_width**0.5
        )

    def _init_rope_freqs(self, device: torch.device) -> Tensor:
        frames, height, width = self.geometry.patch_grid
        time = torch.arange(frames + 1, device=device, dtype=torch.float64)
        time[-1] = self.spec.token_timestep.clean_prefix - 0.5
        parts = rope_freqs_3d(
            self.spec.head_dim, end=max(height, width),
            base_dtype=self._rope_base_dtype,
            temporal_positions=time,
        )
        freqs = assemble_freqs_3d(parts, (frames + 1, height, width))
        return _pad_freqs(freqs, self.geometry)

    def _ensure_freqs_device(self, device: torch.device) -> None:
        # Rebuild directly on ``device`` (rather than ``.to(device)``) to match
        # GPU float64 trigonometry bit-for-bit with the community reference.
        if self._freqs is None or self._freqs.device != device:
            self._freqs = self._init_rope_freqs(device)

    def _append_query_modulation(self, real: Tensor, real_modulation: Tensor) -> Tensor:
        """Project one zero timestep per sample and broadcast over query rows."""
        assert self.spec.timestep_embed_width is not None
        assert self.time_embedding is not None and self.time_projection is not None
        weight_dtype = self.time_embedding[0].weight.dtype
        slots = (self.spec.modulation_slots.width, self.spec.residual_width)
        query = self.time_embedding(sinusoidal_embedding(
            self.spec.timestep_embed_width, real.new_zeros(real.shape[0])).to(weight_dtype))
        query_mod = self.time_projection(query).unflatten(-1, slots)[:, None].expand(
            -1, self.geometry.tokens_per_frame, -1, -1)
        return torch.cat((real_modulation, query_mod), dim=1).contiguous()

    def _finalize_prepared(
        self, tokens: Tensor, t_embed: Tensor | None, modulation: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        assert t_embed is not None and modulation is not None
        queries = self.future_delta_queries.to(
            device=tokens.device, dtype=tokens.dtype).expand(tokens.shape[0], -1, -1)
        return (
            torch.cat((tokens, queries), dim=1),
            self._append_query_modulation(t_embed, modulation),
        )


class ActionStream(WanDiTStream):
    """Action stream: one ``Linear`` entry plus 1-D RoPE.

    The in-layer algorithm is identical to the video stream.

    The entry width is ``geometry.action_dim`` (the packed action width, 7
    for VPP2 libero) and the token count is ``geometry.action_horizon``,
    which is the same source the layout uses for this stream's segment
    length (``layout._resolve_token_counts``), so the two cannot drift
    apart.
    """

    def __init__(self, *, spec: StreamSpec, geometry: GeometrySpec,
                 world: WorldModelSpec, rope_end: int = 1024,
                 **kwargs: Any) -> None:
        """Build the Linear entry and the 1-D RoPE table.

        Args:
            spec: Stream spec.
            geometry: Shared geometry; supplies action_dim and
                action_horizon.
            world: World model spec.
            rope_end: Number of positions tabulated for RoPE.
            **kwargs: Forwarded to ``WanDiTStream.__init__``.

        Raises:
            ValueError: If ``geometry.action_dim`` is not positive, leaving
                the entry Linear without an input width.
        """
        super().__init__(spec=spec, geometry=geometry, world=world, **kwargs)
        if geometry.action_dim <= 0:
            raise ValueError(
                f"stream {spec.name!r} is an action stream but "
                f"geometry.action_dim={geometry.action_dim}; the entry "
                "Linear has no input width to use"
            )
        self.action_encoder = nn.Linear(geometry.action_dim,
                                        spec.residual_width)
        with torch.device("cpu"):
            self._freqs = rope_freqs_1d(
                spec.head_dim, rope_end, base_dtype=self._rope_base_dtype
            ).unsqueeze(1)

    def _embed(self, x: Tensor, bus: ConditionBus | None) -> Tensor:
        """Project packed actions to the residual width.

        Args:
            x: ``[B, action_horizon, action_dim]`` actions.
            bus: Unused; the action stream has no channel-concat conditions.

        Returns:
            ``[B, action_horizon, residual_width]`` tokens.

        Raises:
            ValueError: If ``x`` is not 3-D, or if its step count or width
                differ from ``geometry.action_horizon`` /
                ``geometry.action_dim``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"stream {self.spec.name!r}: the entry takes 3-D "
                f"[B, T, action_dim], got {tuple(x.shape)}"
            )
        if x.shape[1] != self.geometry.action_horizon:
            raise ValueError(
                f"stream {self.spec.name!r}: the entry takes "
                f"{self.geometry.action_horizon} steps "
                f"(geometry.action_horizon), got {x.shape[1]}"
            )
        if x.shape[2] != self.geometry.action_dim:
            raise ValueError(
                f"stream {self.spec.name!r}: the entry takes width "
                f"{self.geometry.action_dim} (geometry.action_dim), "
                f"got {x.shape[2]}"
            )
        return self.action_encoder(x)


class _TrunkEntry(WanDiTStream):
    """Entry of a stream whose layers are its group's shared trunk.

    ``prepare`` tokenizes, embeds one timestep per latent frame and repeats it
    over that frame's tokens, and builds RoPE from the coordinates of the
    actual input. Nothing here reads the latent frame count from the geometry,
    so it may change between batches (``GeometrySpec.dynamic_frames``). The
    layers run in ``WanSharedTrunk``, driven by ``SharedTrunkEngine``.

    The timestep is ``[B, F]`` (one per latent frame) or ``[B]`` (shared by
    every frame). The returned state carries the per-token ``modulation``
    ``[B, L, slots, W]``, ``extras["t_embed"]`` ``[B, L, W]`` for the shared
    output norm, and ``extras["freqs"]`` ``[L, 1, head_dim / 2]``.
    """

    def __init__(self, *, spec: StreamSpec, geometry: GeometrySpec,
                 world: WorldModelSpec, rope_dtype: torch.dtype = torch.complex128,
                 rope_theta: float = 10000.0, **kwargs: Any) -> None:
        """Build the timestep embedding; subclasses add the token entry.

        Args:
            spec: Stream spec; must declare a per-token ``token_timestep``
                without a clean prefix.
            geometry: Shared geometry; supplies the static spatial grid.
            world: World model spec.
            rope_dtype: Complex dtype of the RoPE table, which is also the
                rotation precision (``rope_apply``).
            rope_theta: RoPE frequency base.
            **kwargs: Forwarded to ``WanDiTStream.__init__``.
        """
        scope = spec.token_timestep
        if scope is None or scope.clean_prefix:
            raise ValueError(
                f"stream {spec.name!r}: a trunk entry modulates per token from per-frame "
                "timesteps, so it needs token_timestep=TokenTimestep() without a clean prefix")
        super().__init__(spec=spec, geometry=geometry, world=world, layers_in_trunk=True, **kwargs)
        self._rope_dtype = rope_dtype
        self._rope_theta = rope_theta
        self._freqs_cache: tuple[tuple[int, torch.device], Tensor] | None = None

    def _tokenize(self, x: Tensor) -> tuple[Tensor, int, int]:
        """Return ``([B, L, W] tokens, latent frames, tokens per frame)``."""
        raise NotImplementedError

    def _positions(self, frames: int, device: torch.device) -> Tensor:
        """Return the ``[L, 3]`` RoPE coordinates of ``frames`` latent frames."""
        raise NotImplementedError

    def prepare(self, x: Tensor, *, timestep: Tensor | None = None,
                conditions: ConditionBus | None = None) -> StreamState:
        del conditions
        tokens, frames, per_frame = self._tokenize(x)
        if timestep is None:
            raise ValueError(f"stream {self.spec.name!r} needs a timestep")
        batch = tokens.shape[0]
        if timestep.ndim == 1:
            timestep = timestep[:, None].expand(batch, frames)
        if tuple(timestep.shape) != (batch, frames):
            raise ValueError(
                f"stream {self.spec.name!r}: timestep must be [B] or [B, {frames}] "
                f"(one per latent frame), got {tuple(timestep.shape)}")
        # Embed once per frame, then repeat over the frame's tokens: the rows
        # are identical either way, and the projection runs on F rows, not L.
        t_embed, modulation = self._project_timestep(timestep)
        key = (frames, tokens.device)
        if self._freqs_cache is None or self._freqs_cache[0] != key:
            freqs = rope_freqs_from_positions(
                self.spec.head_dim, self._positions(frames, tokens.device),
                self._rope_theta, complex_dtype=self._rope_dtype)
            self._freqs_cache = (key, freqs)
        return StreamState(
            stream=self.spec.name, hidden=tokens,
            modulation=modulation.repeat_interleave(per_frame, dim=1),
            extras={"freqs": self._freqs_cache[1],
                    "t_embed": t_embed.repeat_interleave(per_frame, dim=1)})

    def finalize(self, state: StreamState) -> StreamState:
        return state


class WanTrunkVideoEntry(_TrunkEntry):
    """Video entry of a shared trunk: patchify, one ``Linear``, 3-D integer RoPE.

    The patch flattening is ``b c (f 1) (h ph) (w pw) -> b (f h w) (c ph pw)``,
    so ``patch_embedding.weight`` is the reshaped ``Conv3d`` kernel of the
    same patch size.
    """

    def __init__(self, *, spec: StreamSpec, geometry: GeometrySpec,
                 world: WorldModelSpec, **kwargs: Any) -> None:
        super().__init__(spec=spec, geometry=geometry, world=world, **kwargs)
        if geometry.patch_size[0] != 1:
            raise ValueError(f"stream {spec.name!r}: per-frame timesteps need temporal patch size 1")
        _, patch_h, patch_w = geometry.patch_size
        self.patch_embedding = nn.Linear(geometry.latent_channels * patch_h * patch_w,
                                         spec.residual_width)

    def _tokenize(self, x: Tensor) -> tuple[Tensor, int, int]:
        _, height, width = self.geometry.latent_grid
        if x.ndim != 5 or x.shape[1] != self.geometry.latent_channels or tuple(x.shape[3:]) != (height, width):
            raise ValueError(
                f"stream {self.spec.name!r}: the entry takes [B, "
                f"{self.geometry.latent_channels}, F, {height}, {width}], got {tuple(x.shape)}")
        batch, channels, frames = x.shape[:3]
        _, patch_h, patch_w = self.geometry.patch_size
        rows, cols = height // patch_h, width // patch_w
        patches = x.to(dtype=self.patch_embedding.weight.dtype).view(
            batch, channels, frames, rows, patch_h, cols, patch_w)
        patches = patches.permute(0, 2, 3, 5, 1, 4, 6).reshape(
            batch, frames * rows * cols, channels * patch_h * patch_w)
        return self.patch_embedding(patches), frames, rows * cols

    def _positions(self, frames: int, device: torch.device) -> Tensor:
        _, rows, cols = self.geometry.patch_grid
        grid = torch.meshgrid(torch.arange(frames, device=device), torch.arange(rows, device=device),
                              torch.arange(cols, device=device), indexing="ij")
        return torch.stack(grid, dim=-1).reshape(-1, 3).to(torch.float64)


class WanTrunkActionEntry(_TrunkEntry):
    """Action entry of a shared trunk: one ``Linear``, fractional-time RoPE.

    The input is token-major ``[B, F * T, action_dim]`` with
    ``T = geometry.action_video_freq_ratio`` steps per latent frame. Step ``j``
    of frame ``f`` sits at time ``f + (j + 1) / (T + 1)``, computed in float32
    as the reference does, and at -1 on both spatial axes.
    """

    def __init__(self, *, spec: StreamSpec, geometry: GeometrySpec,
                 world: WorldModelSpec, **kwargs: Any) -> None:
        super().__init__(spec=spec, geometry=geometry, world=world, **kwargs)
        if geometry.action_dim <= 0:
            raise ValueError(f"stream {spec.name!r} is an action stream but geometry.action_dim=0")
        self.action_encoder = nn.Linear(geometry.action_dim, spec.residual_width)

    def _tokenize(self, x: Tensor) -> tuple[Tensor, int, int]:
        steps = self.geometry.action_video_freq_ratio
        if x.ndim != 3 or x.shape[2] != self.geometry.action_dim or x.shape[1] % steps:
            raise ValueError(
                f"stream {self.spec.name!r}: the entry takes [B, F * {steps}, "
                f"{self.geometry.action_dim}], got {tuple(x.shape)}")
        tokens = self.action_encoder(x.to(dtype=self.action_encoder.weight.dtype))
        return tokens, x.shape[1] // steps, steps

    def _positions(self, frames: int, device: torch.device) -> Tensor:
        steps = self.geometry.action_video_freq_ratio
        offsets = torch.arange(1, steps + 1, device=device) / (steps + 1)
        time = (torch.arange(frames, device=device)[:, None] + offsets[None, :]).reshape(-1)
        rest = torch.full_like(time, -1.0)
        return torch.stack((time, rest, rest), dim=-1).to(torch.float64)
