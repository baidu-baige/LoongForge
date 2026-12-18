# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L2 joint attention engine: ``AttentionGroup`` / ``EngineOutput`` /
``StreamEngine``.

Signatures follow ``docs/design/mot_layer_interfaces.zh-CN.md`` §4.6.

Two hard conventions carry the properties of all of L2:

1. The engine is not an ``nn.Module``. It holds no parameters and never
   enters state_dict (INV-3). All parameters live in the stream modules. If
   the engine read parameters, the FSDP2 / ZeRO-3 all-gather would be
   triggered at the engine level, and the engine is not FSDP-wrapped.
2. A single stream is the N=1 degenerate case, not a special case. The
   engine must contain no ``if len(streams) == 1``. The degeneracy shows up
   only in two pieces of data: ``AttentionPlan.structural is None`` and
   ``routes == ()``.

Two engines implement the protocol. ``JointAttentionEngine`` runs groups whose
streams each own their layers and meet in one attention per layer.
``SharedTrunkEngine`` runs groups that declare a ``TrunkSpec``: the streams own
only their entries, and every layer is the trunk's, applied once to the
concatenated sequence. Its trunk is registered in ``WorldModel.trunks`` and
passed to ``run``, so convention 1 holds for both.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812
from torch.utils.checkpoint import checkpoint

from ..layout import SegmentRange, TokenLayout
from ..spec.core import Spec
from ..visibility.mask import AttentionPlan, LayerAttentionOverride
from .conditions import ConditionBus
from .routing import KVRoute
from .spec import LayerMapping, StreamSpec
from .state import QKV, StreamState

__all__ = [
    "AttentionGroup", "EngineOutput", "FrozenStreamAdapter",
    "FrozenStreamExecution", "JointAttentionEngine", "SharedTrunkEngine",
    "SplitStreamAttention", "StreamEngine", "TrunkSpec", "assert_shape_signature",
]


@dataclass(frozen=True)
class TrunkSpec:
    """One layer stack that every stream of an attention group runs through.

    A group with a trunk is a shared-trunk topology: the streams' tokens are
    concatenated once and each layer is applied to the whole sequence, so the
    streams own only their entries (tokenizer, timestep embedding, positions).
    ``WorldModel`` builds the trunk under ``trunks.<group index>``.

    Attributes:
        impl: Spec of the trunk module, built as
            ``build(impl, group=..., geometry=..., world=..., cross_kv_slots=...)``.
        cross_kv_slots: Cross-attention slots of the trunk's layers. They
            replace the streams' own slots, which must be empty.
    """

    impl: Spec
    cross_kv_slots: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(set(self.cross_kv_slots)) != len(self.cross_kv_slots):
            raise ValueError(f"TrunkSpec.cross_kv_slots has duplicates: {self.cross_kv_slots}")


@dataclass(frozen=True)
class AttentionGroup:
    """A set of streams sharing one joint attention, plus the layer count.

    Attributes:
        streams: Specs of the streams in this group, in token order.
        num_layers: Number of joint layers. It is unrelated to any single
            stream's ``num_layers``; this independent number is exactly what
            the relaxation of "all three num_layers equal" requires. Each
            stream lines up through
            ``StreamSpec.resolve_layer_index_map(num_layers)``.
        routes: Cross-stream KV routes inside this group.
        trunk: Shared layer stack, or None when each stream owns its layers.
    """

    streams: tuple[StreamSpec, ...]
    num_layers: int
    routes: tuple[KVRoute, ...] = ()
    trunk: TrunkSpec | None = None

    def __post_init__(self) -> None:
        if not self.streams:
            raise ValueError("AttentionGroup.streams must not be empty")
        if self.num_layers <= 0:
            raise ValueError(
                f"AttentionGroup.num_layers must be positive, got "
                f"{self.num_layers}"
            )
        names = [spec.name for spec in self.streams]
        if len(set(names)) != len(names):
            raise ValueError(
                f"AttentionGroup.streams has duplicate stream names: {names}"
            )
        # V3: joint streams must share head_dim. num_heads and
        # residual_width may differ. This is the only width constraint left
        # after relaxing the "all three num_layers equal" rule.
        head_dims = {spec.name: spec.head_dim for spec in self.streams}
        if len(set(head_dims.values())) != 1:
            raise ValueError(
                f"AttentionGroup streams must share head_dim (L2/V3), got "
                f"{head_dims}"
            )
        known = set(names)
        for route in self.routes:
            missing = {route.src, route.dst} - known
            if missing:
                raise ValueError(
                    f"KVRoute({route.src!r} -> {route.dst!r}) points at "
                    f"streams outside this group: {sorted(missing)}; group "
                    f"streams are {names}"
                )
            if max(route.dst_layers) >= self.spec_of(route.dst).num_layers:
                raise ValueError(
                    f"KVRoute({route.src!r} -> {route.dst!r}).dst_layers max "
                    f"layer index {max(route.dst_layers)} exceeds stream "
                    f"{route.dst!r} num_layers="
                    f"{self.spec_of(route.dst).num_layers}. Route layer "
                    "indices are **local** layer indices, not joint ones"
                )
        if self.trunk is not None:
            self._check_trunk()

    def _check_trunk(self) -> None:
        """Streams sharing one trunk must agree on every shape the layers read."""
        if self.routes:
            raise ValueError("an AttentionGroup with a trunk has one sequence and no KV routes")
        shapes = {spec.name: (spec.residual_width, spec.num_heads, spec.head_dim,
                              spec.mlp_width, spec.modulation_slots)
                  for spec in self.streams}
        if len(set(shapes.values())) != 1:
            raise ValueError(
                "streams of a shared trunk must agree on residual_width, num_heads, head_dim, "
                f"ffn width and modulation slots, got {shapes}")
        for spec in self.streams:
            if spec.layer_mapping is not LayerMapping.ONE_TO_ONE or spec.num_layers != self.num_layers:
                raise ValueError(
                    f"stream {spec.name!r} of a shared trunk must map one-to-one onto all "
                    f"{self.num_layers} layers, got {spec.layer_mapping.value} with {spec.num_layers}")
            if spec.cross_kv_slots:
                raise ValueError(
                    f"stream {spec.name!r} of a shared trunk declares cross_kv_slots "
                    f"{list(spec.cross_kv_slots)}; declare them on the TrunkSpec")

    @property
    def head_dim(self) -> int:
        """Shared head_dim of the group.

        Returns:
            The first stream's ``head_dim``; ``__post_init__`` has already
            checked that all streams agree.
        """
        return self.streams[0].head_dim

    @property
    def stream_names(self) -> tuple[str, ...]:
        """Stream names, in stream order."""
        return tuple(spec.name for spec in self.streams)

    def spec_of(self, name: str) -> StreamSpec:
        """Look up one stream's spec.

        Args:
            name: Stream name.

        Returns:
            That stream's ``StreamSpec``.

        Raises:
            KeyError: If the stream is not a member of this group.
        """
        for spec in self.streams:
            if spec.name == name:
                return spec
        raise KeyError(
            f"AttentionGroup has no stream {name!r}; streams are "
            f"{list(self.stream_names)}"
        )

    def layer_index_maps(self) -> dict[str, dict[int, int]]:
        """Build every stream's joint-to-local layer index map.

        Returns:
            Stream name to {joint layer index: local layer index}. Computed
            once at construction time; the forward pass only reads it.
        """
        return {spec.name: spec.resolve_layer_index_map(self.num_layers)
                for spec in self.streams}

    def routes_into(self, dst: str) -> tuple[KVRoute, ...]:
        """Collect the routes ending at one stream.

        Args:
            dst: Destination stream name.

        Returns:
            Matching routes. An empty tuple is normal and is always the case
            for a single-stream model.
        """
        return tuple(route for route in self.routes if route.dst == dst)


@dataclass
class EngineOutput:
    """What the engine produces after running one group.

    This is the carrier of interface **I3** (Lane B to Lane C).

    Attributes:
        states: Stream name to final ``StreamState``.
        captured: Keyed by ``(stream name, joint layer index)``, holding
            intermediate hidden states for L3/L4 to read through
            ``HiddenStateRef``. The request side is
            ``captures: Mapping[str, tuple[int, ...]]``, i.e. which joint
            layers each stream should capture. The layer index is part of the
            key because the current code takes intermediate layers through a
            hook plus a global variable, which scatters layer indices across
            call sites. An explicit key makes "which layer was captured"
            visible in the type, and lets validator V8 check at construction
            time that the requested layer exists.
    """

    states: dict[str, StreamState]
    captured: dict[tuple[str, int], Tensor] = field(default_factory=dict)

    def require(self, stream: str) -> StreamState:
        """Fetch one stream's final state.

        Args:
            stream: Stream name.

        Returns:
            That stream's ``StreamState``.

        Raises:
            KeyError: If absent; the message lists the available streams.
        """
        try:
            return self.states[stream]
        except KeyError:
            raise KeyError(
                f"EngineOutput has no state for stream {stream!r}; "
                f"available: {sorted(self.states)}"
            ) from None

    def require_capture(self, stream: str, layer_id: int) -> Tensor:
        """Fetch one capture point.

        Args:
            stream: Stream name.
            layer_id: Joint layer index.

        Returns:
            The captured hidden state tensor.

        Raises:
            KeyError: If absent; the message lists every captured key.
        """
        key = (stream, layer_id)
        try:
            return self.captured[key]
        except KeyError:
            raise KeyError(
                f"EngineOutput has no capture point {key}; "
                f"captured: {sorted(self.captured)}"
            ) from None


class StreamEngine(Protocol):
    """Protocol of the joint attention engine. ``run`` is all of L2's entry.

    Call order (interfaces §7; these three steps must not be reordered):
      1. ``prepare`` on every stream, taking each stream's raw input tensor
         (patchify happens inside this step);
      2. per joint layer: ``pre_attn`` on every participating stream, then
         exactly one joint attention, then ``post_attn`` on each stream;
      3. ``finalize`` on every stream.
    "All streams compute QKV before attention runs" is the part of step 2
    that cannot be reordered.

    Attributes:
        SUPPORTED_BACKENDS: Backend names this implementation accepts in its
            constructor. It is part of the protocol because the model family
            is validated against it (``WorldModel.from_spec``) before the
            engine is constructed.
        SUPPORTS_TRUNK: Whether the engine runs groups declaring a
            ``TrunkSpec``; read only for specs that declare one.
    """

    SUPPORTED_BACKENDS: tuple[str, ...]
    SUPPORTS_TRUNK: bool

    def run(self, group: AttentionGroup,
            inputs: Mapping[str, Tensor],
            modules: Mapping[str, Any],
            plan: AttentionPlan,
            layout: TokenLayout,
            *,
            conditions: ConditionBus,
            timesteps: Mapping[str, Tensor | None],
            captures: Mapping[str, Sequence[int]] | None = None,
            override: LayerAttentionOverride | None = None,
            frozen_streams: Collection[str] = (),
            query_valid: Mapping[str, Tensor] | None = None) -> EngineOutput:
        """Run every joint layer of one attention group.

        Args:
            group: Streams and joint layer count.
            inputs: Stream name to its untokenized raw tensor (video
                ``[B, C, F, H, W]``, actions ``[B, T, D]``). Tokenization is
                done by each stream's ``prepare``; the engine recognizes no
                modality's raw shape.
            modules: Stream name to ``StreamModule``.
            plan: Visibility plan for the joint sequence.
            layout: Token layout whose segment order equals the member order.
            conditions: The whole condition bus, passed to every stream.
            timesteps: Stream name to timestep; None for streams with
                ``needs_timestep=False``.
            captures: Stream name to the joint layers to capture.
            override: When not None, the layers it takes over skip the
                concat-plus-single-attention path, which also makes them
                ineligible for CUDA graph capture.
            frozen_streams: Streams executed without autograd whose attention
                queries are isolated from trainable streams.
            query_valid: Optional per-stream bool [B, L] masks. False rows are zeroed
                after prepare, each residual update and finalize.

        Returns:
            An ``EngineOutput`` with the final states and the captures.
        """
        ...


def _assert_prepared_against_layout(live: Mapping[str, StreamState],
                                    layout: TokenLayout) -> None:
    """Check each prepared token count against the layout segment length.

    This check replaces the old "token count unchanged across prepare" rule:
    ``prepare`` now takes a raw tensor and is supposed to change the token
    count (patchify turns ``[B, C, F, H, W]`` into ``[B, L, W]``), so the
    layout is the only thing left to reconcile against. The segment lengths
    ultimately come from ``GeometrySpec.padded_seq_len``, the single source
    of static shapes (INV-2). A failure here means geometry and patchify
    disagree; continuing would raise a shape error at the concat site, far
    from the cause.

    Args:
        live: Stream name to the state returned by ``prepare``.
        layout: Token layout for the joint sequence.

    Raises:
        ValueError: If any stream's token count differs from its segment
            length.
    """
    for name, state in live.items():
        want = layout.range_of(name).length
        if state.num_tokens != want:
            raise ValueError(
                f"stream {name!r} prepare produced {state.num_tokens} "
                f"tokens, but the layout gives it a segment length of "
                f"{want}. Segment lengths come from "
                "GeometrySpec.padded_seq_len (the single source of static "
                "shapes), so a mismatch means geometry and patchify disagree"
            )


def assert_shape_signature(before: Mapping[str, StreamState],
                           after: Mapping[str, StreamState]) -> None:
    """Check C8 / C9 across one layer.

    C8: the set of streams must be identical before and after the layer.
    C9: each stream's token count must be unchanged.

    This lives at module level rather than inside the engine so that the
    Lane B implementation and its tests share one copy of the decision.

    Args:
        before: Stream name to state before the layer.
        after: Stream name to state after the layer.

    Raises:
        ValueError: If the stream set changed (C8) or any token count
            changed (C9).
    """
    if set(before) != set(after):
        raise ValueError(
            f"stream set changed across the layer: before {sorted(before)}, "
            f"after {sorted(after)} (C8)"
        )
    for name, state in before.items():
        got = after[name].num_tokens
        if got != state.num_tokens:
            raise ValueError(
                f"stream {name!r} token count went from {state.num_tokens} "
                f"to {got}; a layer must not change a stream's token count "
                "(C9)"
            )


def restrict_to_streams(layout: TokenLayout, plan: AttentionPlan,
                        names: tuple[str, ...]
                        ) -> tuple[TokenLayout, AttentionPlan]:
    """Restrict a layout and a plan to the streams active at one layer.

    Streams that do not participate are cut out whole, and the remaining
    segments are renumbered contiguously because ``TokenLayout`` requires
    the segments to cover ``[0, total)``. Both plan channels are
    index_select'ed with the same index table, so after the cut the rows and
    columns of ``structural``, the columns of ``key_valid``, and the
    frame/chunk/stream labels still refer to the same token.

    Args:
        layout: Full joint token layout.
        plan: Full visibility plan.
        names: Stream names to keep, in layout order.

    Returns:
        The restricted ``(layout, plan)`` pair. When
        ``names == layout.stream_names`` the inputs are returned unchanged;
        that is the normal case for the first two models (two equal-depth
        streams participating at every layer), which should not pay for an
        index_select.

    Raises:
        KeyError: If ``names`` contains a stream absent from the layout.
    """
    if names == layout.stream_names:
        return layout, plan
    stray = sorted(set(names) - set(layout.stream_names))
    if stray:
        raise KeyError(
            f"restrict_to_streams: the layout has no streams {stray}; "
            f"it has {list(layout.stream_names)}"
        )
    keep = [seg for seg in layout.segments if seg.stream in names]
    index = torch.cat([torch.arange(seg.start, seg.stop, dtype=torch.long)
                       for seg in keep])
    segments: list[SegmentRange] = []
    cursor = 0
    for seg in keep:
        segments.append(SegmentRange(stream=seg.stream, start=cursor,
                                     stop=cursor + seg.length))
        cursor += seg.length
    sub_layout = TokenLayout(
        segments=tuple(segments),
        labels=tuple((key, value[index]) for key, value in layout.labels),
    )
    structural = plan.structural
    if structural is not None:
        idx = index.to(structural.device)
        structural = structural.index_select(0, idx).index_select(1, idx)
    key_valid = plan.key_valid
    if key_valid is not None:
        key_valid = key_valid.index_select(1, index.to(key_valid.device))
    return sub_layout, AttentionPlan(structural=structural, key_valid=key_valid, layout=sub_layout)


_COMPILED_FLEX_ATTENTION: Callable[..., Tensor] | None = None


def _get_compiled_flex_attention() -> Callable[..., Tensor]:
    """Lazily build and reuse one module-level compiled ``flex_attention`` kernel."""
    global _COMPILED_FLEX_ATTENTION
    if _COMPILED_FLEX_ATTENTION is None:
        from torch.nn.attention.flex_attention import flex_attention

        _COMPILED_FLEX_ATTENTION = torch.compile(flex_attention, dynamic=True, fullgraph=True)
    return _COMPILED_FLEX_ATTENTION


def _joint_attention(packed: QKV, mask: Any, *, backend: str,
                     flex_kernel: Callable[..., Tensor] | None = None) -> Tensor:
    """Run one joint attention call.

    Args:
        packed: Concatenated Q/K/V, each ``[B, L, num_heads, head_dim]``.
        mask: Backend-specific mask: a ``BlockMask`` for flex, a boolean
            tensor for dense, or a floating-point bias for sdpa.
        backend: One of ``"flex"``, ``"dense"``, ``"sdpa"``.
        flex_kernel: Optional override for the FlexAttention call.

    Returns:
        ``[B, L, num_heads, head_dim]``. ``QKV`` stores heads and head_dim
        on separate axes while both kernels want
        ``[B, num_heads, L, head_dim]``, so the transpose appears only in
        this function. A transpose scattered across call sites raises
        nothing when one is missed; it just treats heads as tokens.

    Raises:
        ValueError: If the backend is unknown. varlen needs the segment
            table from ``CompiledMask.as_segments`` wired up first, which is
            rule R3 (cosmos3).
    """
    q = packed.q.transpose(1, 2)
    k = packed.k.transpose(1, 2)
    v = packed.v.transpose(1, 2)
    if backend == "flex":
        if flex_kernel is None:
            from torch.nn.attention.flex_attention import flex_attention

            flex_kernel = flex_attention
        out = flex_kernel(q, k, v, block_mask=mask)
    elif backend in ("dense", "sdpa"):
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    else:
        raise ValueError(
            f"_joint_attention: backend {backend!r} is not implemented. "
            "varlen needs the segment table from CompiledMask.as_segments "
            "wired up first, which is rule R3 (cosmos3)"
        )
    return out.transpose(1, 2)


class FrozenStreamAdapter:
    """Run an existing stream without grad, optionally transforming its state.

    Never subclasses ``nn.Module`` or registers submodules, so parameter
    identities and checkpoint namespaces remain untouched.
    """

    def __init__(self, module: Any,
                 transform: Callable[[StreamState], StreamState] | None = None
                 ) -> None:
        self.module = module
        self.transform = transform

    @torch.no_grad()
    def prepare(self, *args: Any, **kwargs: Any) -> StreamState:
        state = self.module.prepare(*args, **kwargs)
        return state if self.transform is None else self.transform(state)

    @torch.no_grad()
    def pre_attn(self, *args: Any, **kwargs: Any) -> QKV:
        return self.module.pre_attn(*args, **kwargs)

    @torch.no_grad()
    def post_attn(self, *args: Any, **kwargs: Any) -> StreamState:
        return self.module.post_attn(*args, **kwargs)

    @torch.no_grad()
    def finalize(self, *args: Any, **kwargs: Any) -> StreamState:
        return self.module.finalize(*args, **kwargs)


class SplitStreamAttention:
    """Separate query calls so frozen streams have no attention backward graph.

    Each instance belongs to one engine run. Masks are reused across layers;
    changing the plan or layout invalidates the cache.
    """

    def __init__(self, frozen: Collection[str] = ("video",)) -> None:
        self.frozen = tuple(frozen)
        self._plan: AttentionPlan | None = None
        self._layout: TokenLayout | None = None
        self._masks: dict[tuple[tuple[str, ...], torch.device],
                          tuple[TokenLayout, Tensor]] = {}

    def handles_layer(self, layer_id: int) -> bool:
        """Every joint layer; ``layer_id`` is unused."""
        return True

    def _prepare_mask(self, active: tuple[str, ...], plan: AttentionPlan,
                      layout: TokenLayout, device: torch.device
                      ) -> tuple[TokenLayout, Tensor]:
        if plan is not self._plan or layout is not self._layout:
            self._masks.clear()
            self._plan, self._layout = plan, layout
        key = (active, device)
        if key not in self._masks:
            sub_layout, sub_plan = restrict_to_streams(layout, plan, active)
            structural = sub_plan.structural
            # Padding must not hide an illegal frozen-to-trainable edge.
            cpu = None if structural is None else structural.to("cpu")
            for name in active:
                if name not in self.frozen:
                    continue
                segment = sub_layout.range_of(name)
                if cpu is None:
                    outside = segment.length != sub_layout.total
                else:
                    rows = cpu[segment.start:segment.stop]
                    outside = bool(rows[:, :segment.start].any()
                                   or rows[:, segment.stop:].any())
                if outside:
                    raise ValueError(
                        f"frozen stream {name!r} must not attend other streams")
            device_plan = replace(
                sub_plan,
                structural=None if structural is None else structural.to(device),
                key_valid=None if sub_plan.key_valid is None
                else sub_plan.key_valid.to(device))
            self._masks[key] = (sub_layout, device_plan.dense_bool().to(device))
        return self._masks[key]

    def run_attention(self, layer_id: int, qkvs: Mapping[str, QKV],
                      plan: AttentionPlan, layout: TokenLayout
                      ) -> dict[str, Tensor]:
        """Attend each active stream's queries; ``layer_id`` is unused."""
        active = tuple(n for n in layout.stream_names if n in qkvs)
        first = qkvs[active[0]].q
        if len({b.q.shape[2] for b in qkvs.values()}) != 1:
            raise ValueError("split attention requires matching head counts")
        sub_layout, mask = self._prepare_mask(
            active, plan, layout, first.device)
        outputs: dict[str, Tensor] = {}
        for name in active:
            segment = sub_layout.range_of(name)
            rows = mask[..., segment.start:segment.stop, :]
            bundle = qkvs[name]
            if name in self.frozen:
                k, v = bundle.k, bundle.v
                rows = rows[..., segment.start:segment.stop]
            else:
                k = torch.cat([qkvs[n].k for n in active], dim=1)
                v = torch.cat([qkvs[n].v for n in active], dim=1)
            with torch.set_grad_enabled(
                    torch.is_grad_enabled() and name not in self.frozen):
                out = F.scaled_dot_product_attention(
                    bundle.q.transpose(1, 2), k.transpose(1, 2),
                    v.transpose(1, 2), attn_mask=rows)
                outputs[name] = out.transpose(1, 2).contiguous()
        return outputs


@dataclass(frozen=True)
class FrozenStreamExecution:
    """Compose stream adapters and split attention without owning parameters."""

    streams: tuple[str, ...]
    transforms: Mapping[str, Callable[[StreamState], StreamState]] | None = None

    def modules(self, blocks: Mapping[str, Any],
                names: Sequence[str]) -> dict[str, Any]:
        transforms = self.transforms or {}
        return {
            name: (FrozenStreamAdapter(blocks[name], transforms.get(name))
                   if name in self.streams
                   and not isinstance(blocks[name], FrozenStreamAdapter)
                   else blocks[name])
            for name in names
        }

    def set_eval(self, blocks: Mapping[str, Any]) -> None:
        """Restore frozen stream eval mode after a model-wide train call."""
        for name in self.streams:
            if name in blocks:
                blocks[name].eval()

    def attention_override(self) -> SplitStreamAttention:
        """Use one mask cache for the layers of this engine invocation."""
        return SplitStreamAttention(self.streams)


_MaskCache = dict[tuple[tuple[str, ...], torch.device, torch.dtype | None], tuple[TokenLayout, str, Any]]


class JointAttentionEngine:
    """``StreamEngine`` implementation: concat, one joint attention, split.

    Not an ``nn.Module`` (convention 1 at the top of this module): it holds
    no parameters and never enters state_dict. It contains no
    ``if len(streams) == 1`` (convention 2): a single stream takes the same
    path, with one-item concat/split and ``plan.structural`` set to None.

    Each run caches masks by active streams and device. SDPA biases also
    depend on query dtype. Keeping the cache local prevents padding from one
    batch affecting the next.

    Attributes:
        SUPPORTED_BACKENDS: The backend names this engine implements. Read by
            ``WorldModel.from_spec`` so that a model family answers
            "can this backend run here" with the engine it actually uses,
            instead of a whitelist sitting next to the spec that no engine
            consults.
        backend: ``"dense"``, ``"sdpa"`` or ``"flex"``.
        block_size: BlockMask block size, required by the flex backend.
    """

    SUPPORTED_BACKENDS: tuple[str, ...] = ("dense", "sdpa", "flex")
    SUPPORTS_TRUNK: bool = False

    def __init__(self, *, backend: str = "dense",
                 block_size: int | None = None,
                 compiled_flex: bool = False,
                 flex_dense_fallback: bool = False,
                 checkpoint_mixed_attn: bool = False) -> None:
        """Configure the attention backend and optional execution policies.

        Args:
            backend: ``"dense"``, ``"sdpa"`` or ``"flex"``.
            block_size: BlockMask block size. Required when
                ``backend == "flex"`` because it changes the BlockMask shape
                and the BlockMask is captured by ``torch.compile``.
            compiled_flex: Wrap ``flex_attention`` in ``torch.compile`` on CUDA.
            flex_dense_fallback: Lower plans carrying per-sample key masks
                to dense SDPA. Mask builders may omit all-valid masks.
            checkpoint_mixed_attn: Apply non-reentrant activation checkpointing
                to joint attention and per-stream ``post_attn``.

        Raises:
            ValueError: If the backend is unsupported, or if flex is chosen
                without a ``block_size``.
        """
        if backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"JointAttentionEngine: backend {backend!r} is not "
                f"supported; choose one of "
                f"{list(self.SUPPORTED_BACKENDS)}"
            )
        if backend == "flex" and block_size is None:
            raise ValueError(
                "JointAttentionEngine(backend='flex') requires block_size; "
                "it changes the BlockMask shape and the BlockMask is "
                "captured by torch.compile"
            )
        self.backend = backend
        self.block_size = block_size
        self.flex_dense_fallback = flex_dense_fallback
        self._checkpoint_mixed_attn = bool(checkpoint_mixed_attn)
        self._compiled_flex = _get_compiled_flex_attention() if (backend == "flex" and compiled_flex) else None

    @property
    def checkpoint_mixed_attn(self) -> bool:
        """Whether joint attention and per-stream ``post_attn`` use activation checkpointing."""
        return self._checkpoint_mixed_attn

    def run(self, group: AttentionGroup,
            inputs: Mapping[str, Tensor],
            modules: Mapping[str, Any],
            plan: AttentionPlan,
            layout: TokenLayout,
            *,
            conditions: ConditionBus,
            timesteps: Mapping[str, Tensor | None],
            captures: Mapping[str, Sequence[int]] | None = None,
            override: LayerAttentionOverride | None = None,
            frozen_streams: Collection[str] = (),
            query_valid: Mapping[str, Tensor] | None = None) -> EngineOutput:
        """Run every joint layer of one attention group.

        See ``StreamEngine.run`` for the argument contract and the fixed
        three-step call order.

        Args:
            group: Streams and joint layer count.
            inputs: Stream name to its untokenized raw tensor.
            modules: Stream name to ``StreamModule``.
            plan: Visibility plan for the joint sequence.
            layout: Token layout; its segment order must equal the member
                order (C8).
            conditions: The whole condition bus.
            timesteps: Stream name to timestep, or None per stream.
            captures: Stream name to the joint layers to capture.
            override: Optional per-layer attention override.
            frozen_streams: Streams executed without autograd whose attention
                queries are isolated from trainable streams.
            query_valid: Optional per-stream bool [B, L] masks. False rows are zeroed
                after prepare, each residual update and finalize.

        Returns:
            An ``EngineOutput`` with the finalized states and the captures.

        Raises:
            ValueError: If the input or module stream sets differ from the
                group streams, if ``frozen_streams`` names an unknown stream,
                if the layout segment order differs, if a joint layer has no
                participating stream, or if an override returns the wrong
                stream set.
        """

        names = group.stream_names
        for label, got in (("inputs", set(inputs)), ("modules", set(modules))):
            if got != set(names):
                raise ValueError(
                    f"JointAttentionEngine.run: {label} stream set "
                    f"{sorted(got)} != group streams {list(names)}"
                )
        if layout.stream_names != names:
            raise ValueError(
                f"JointAttentionEngine.run: layout segment order "
                f"{list(layout.stream_names)} != group member order "
                f"{list(names)} (C8)"
            )
        frozen = tuple(frozen_streams)
        if frozen:
            unknown = sorted(set(frozen) - set(names))
            if unknown:
                raise ValueError(
                    f"JointAttentionEngine.run: frozen_streams {unknown} "
                    f"not in group streams {list(names)}"
                )
            execution = FrozenStreamExecution(frozen)
            modules = execution.modules(modules, names)
            if override is None:
                override = execution.attention_override()
        index_maps = group.layer_index_maps()
        wanted = _resolve_captures(captures, index_maps)

        # Step 1: prepare every stream; each takes its raw tensor and
        # tokenizes it itself.
        # The whole condition bus goes to the stream module, which picks the
        # conditions it wants by name (§4.4): the engine interprets no
        # condition's semantics but must pass the bus down, otherwise
        # cross-attention KV and channel-concat conditions would have no
        # path into L2 at all.
        live = {name: modules[name].prepare(inputs[name],
                                            timestep=timesteps.get(name),
                                            conditions=conditions)
                for name in names}
        _assert_prepared_against_layout(live, layout)
        if plan.key_valid is not None:
            batch_size = live[names[0]].hidden.shape[0]
            if plan.key_valid.dtype != torch.bool or plan.key_valid.shape != (batch_size, layout.total):
                raise ValueError(f"key_valid must be bool with shape [{batch_size},{layout.total}]")
        query_masks = _resolve_query_valid(query_valid, live)
        for name, mask in query_masks.items():
            live[name] = _mask_query_state(live[name], mask)

        # Step 2: per joint layer, pre_attn on all participating streams,
        # one joint attention, then post_attn on each stream.
        masks: _MaskCache = {}
        captured: dict[tuple[str, int], Tensor] = {}
        for layer_id in range(group.num_layers):
            active = tuple(name for name in names
                           if layer_id in index_maps[name])
            if not active:
                raise ValueError(
                    f"joint layer {layer_id} has no participating stream, "
                    f"which makes it a dead layer. Participating layers per "
                    f"stream: "
                    f"{ {n: sorted(m) for n, m in index_maps.items()} }"
                )
            qkvs = {
                name: modules[name].pre_attn(
                    live[name], local_layer_id=index_maps[name][layer_id])
                for name in active
            }
            if override is not None and override.handles_layer(layer_id):
                outs = override.run_attention(layer_id, qkvs, plan, layout)
                if set(outs) != set(active):
                    raise ValueError(
                        f"LayerAttentionOverride returned stream set "
                        f"{sorted(outs)} at layer {layer_id} != "
                        f"participating streams {list(active)}"
                    )
            else:
                outs = self._attend(active, qkvs, plan, layout, masks)
            before = dict(live)
            for name in active:
                updated = self._post_attn(
                    modules[name], live[name], outs[name],
                    local_layer_id=index_maps[name][layer_id])
                live[name] = _mask_query_state(updated, query_masks.get(name))
            assert_shape_signature(before, live)
            for name in active:
                if layer_id in wanted.get(name, ()):
                    captured[(name, layer_id)] = live[name].hidden

        # Step 3: finalize every stream
        final = {
            name: _mask_query_state(modules[name].finalize(live[name]), query_masks.get(name))
            for name in names
        }
        assert_shape_signature(live, final)
        return EngineOutput(states=final, captured=captured)

    def _materialize_attention_mask(
        self, plan: AttentionPlan, *, query_dtype: torch.dtype,
    ) -> tuple[str, Any]:
        """Lower a scoped attention plan and return ``(effective_backend, mask)``."""
        if self.backend == "flex" and self.flex_dense_fallback and plan.key_valid is not None:
            return "dense", plan.dense_bool()
        mask = plan.materialize(self.backend, block_size=self.block_size)
        if self.backend == "sdpa" and mask is not None:
            # Fused SDPA may require matching dtypes outside autocast.
            mask = mask.to(dtype=query_dtype)
        return self.backend, mask

    def _execute_attention(self, packed: QKV, mask: Any, backend: str) -> Tensor:
        if backend == "flex" and self._compiled_flex is not None and packed.q.device.type == "cuda":
            return _joint_attention(packed, mask, backend=backend, flex_kernel=self._compiled_flex)
        return _joint_attention(packed, mask, backend=backend)

    def _joint_attention(self, packed: QKV, mask: Any, backend: str) -> Tensor:
        if self._checkpoint_mixed_attn and torch.is_grad_enabled():
            return checkpoint(self._execute_attention, packed, mask, backend, use_reentrant=False)
        return self._execute_attention(packed, mask, backend)

    def _post_attn(self, module, state: StreamState, attention: Tensor, *, local_layer_id: int) -> StreamState:
        if (self._checkpoint_mixed_attn and torch.is_grad_enabled()
                and not isinstance(module, FrozenStreamAdapter)):
            return checkpoint(module.post_attn, state, attention, local_layer_id=local_layer_id, use_reentrant=False)
        return module.post_attn(state, attention, local_layer_id=local_layer_id)

    def _attend(self, active: tuple[str, ...],
                qkvs: Mapping[str, QKV],
                plan: AttentionPlan,
                layout: TokenLayout,
                masks: _MaskCache
                ) -> dict[str, Tensor]:
        """Concat QKV, run one masked attention, split back per stream.

        Args:
            active: Stream names participating at this layer, in layout
                order.
            qkvs: Per-stream ``QKV`` from ``pre_attn``.
            plan: Full visibility plan.
            layout: Full joint token layout.
            masks: Per-run cache of restricted layouts, effective backends and masks.

        Returns:
            Stream name to its slice of the attention output,
            ``[B, L_self, num_heads, head_dim]``.

        Raises:
            ValueError: If the participating streams disagree on
                ``num_heads``, or if the concatenated token count differs
                from the restricted layout total.
        """

        heads = {name: int(qkvs[name].q.shape[2]) for name in active}
        if len(set(heads.values())) != 1:
            raise ValueError(
                f"joint attention requires participating streams to share "
                f"num_heads (otherwise they cannot be concatenated along the "
                f"token axis), got {heads}. V3 only constrains head_dim; a "
                "topology with unequal num_heads needs per-stream separate "
                "attention, not one joint mask"
            )
        q = torch.cat([qkvs[name].q for name in active], dim=1)
        k = torch.cat([qkvs[name].k for name in active], dim=1)
        v = torch.cat([qkvs[name].v for name in active], dim=1)
        key = (active, q.device, q.dtype if self.backend == "sdpa" else None)
        if key not in masks:
            sub_layout, sub_plan = restrict_to_streams(layout, plan, active)
            updates: dict[str, Any] = {}
            if sub_plan.structural is not None and sub_plan.structural.device != q.device:
                updates["structural"] = sub_plan.structural.to(q.device)
            if sub_plan.key_valid is not None and sub_plan.key_valid.device != q.device:
                updates["key_valid"] = sub_plan.key_valid.to(q.device)
            if updates:
                sub_plan = replace(sub_plan, **updates)
            effective_backend, mask = self._materialize_attention_mask(sub_plan, query_dtype=q.dtype)
            masks[key] = (sub_layout, effective_backend, mask)
        sub_layout, effective_backend, mask = masks[key]
        if q.shape[1] != sub_layout.total:
            raise ValueError(
                f"token count after concat {q.shape[1]} != layout total "
                f"{sub_layout.total}; segment lengths of participating "
                f"streams {list(active)} are "
                f"{[(s.stream, s.length) for s in sub_layout.segments]}"
            )
        out = self._joint_attention(QKV(q=q, k=k, v=v), mask, effective_backend)
        return sub_layout.split(out, dim=1)


class SharedTrunkEngine:
    """``StreamEngine`` for groups whose streams share one ``TrunkSpec`` layer stack.

    Each stream contributes only its entry: ``prepare`` turns its raw input
    into tokens, a per-token modulation, RoPE frequencies and a per-token
    timestep embedding. The engine concatenates the streams in layout order,
    runs every trunk layer once on the whole sequence (``attention_io``, one
    masked attention, ``post_attention``), applies the trunk's shared output
    norm and splits the result back per stream.

    A stream may also carry a **context copy** (``contexts``): a second input,
    such as the clean or lightly noised version of its target used for
    teacher forcing. The copy goes through the same entry and follows the
    stream's own tokens in its layout segment (``TokenLayout.with_context_copies``
    labels it ``noise_level=1``). It is attended to and dropped again before
    the heads, so ``EngineOutput`` holds only the stream's own tokens.

    Not an ``nn.Module`` and parameter free: the trunk arrives through ``run``.

    Attributes:
        SUPPORTED_BACKENDS: Backend names this engine implements.
        SUPPORTS_TRUNK: Read by ``WorldModel.from_spec`` before allocation.
        backend: ``"dense"`` or ``"flex"``.
        block_size: BlockMask block size, required by ``"flex"``.
    """

    SUPPORTED_BACKENDS: tuple[str, ...] = ("dense", "flex")
    SUPPORTS_TRUNK: bool = True

    def __init__(self, *, backend: str = "dense", block_size: int | None = None,
                 compiled_flex: bool = False, checkpoint_layers: bool = False) -> None:
        """Configure the attention backend and layer recomputation.

        Args:
            backend: ``"dense"`` (boolean-masked SDPA) or ``"flex"``.
            block_size: BlockMask block size; required for ``"flex"``.
            compiled_flex: Wrap ``flex_attention`` in ``torch.compile`` on CUDA.
            checkpoint_layers: Recompute each trunk layer in backward
                (non-reentrant activation checkpointing).

        Raises:
            ValueError: An unsupported backend, or flex without a block size.
        """
        if backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"SharedTrunkEngine: backend {backend!r} is not supported; choose one of "
                f"{list(self.SUPPORTED_BACKENDS)}")
        if backend == "flex" and block_size is None:
            raise ValueError("SharedTrunkEngine(backend='flex') requires block_size")
        self.backend = backend
        self.block_size = block_size
        self.checkpoint_layers = bool(checkpoint_layers)
        self._compiled_flex = _get_compiled_flex_attention() if (backend == "flex" and compiled_flex) else None

    def run(self, group: AttentionGroup,
            inputs: Mapping[str, Tensor],
            modules: Mapping[str, Any],
            plan: AttentionPlan,
            layout: TokenLayout,
            *,
            conditions: ConditionBus,
            timesteps: Mapping[str, Tensor | None],
            captures: Mapping[str, Sequence[int]] | None = None,
            override: LayerAttentionOverride | None = None,
            frozen_streams: Collection[str] = (),
            query_valid: Mapping[str, Tensor] | None = None,
            trunk: Any = None,
            contexts: Mapping[str, tuple[Tensor, Tensor | None]] | None = None) -> EngineOutput:
        """Run every trunk layer of one group. See ``StreamEngine.run``.

        Args:
            group: Streams, layer count and the ``TrunkSpec``.
            inputs: Stream name to its raw input.
            modules: Stream name to its entry module.
            plan: Visibility plan over ``layout``, context tokens included.
            layout: The batch's token layout; each stream's segment holds its
                own tokens followed by its context copy, if any.
            conditions: The condition bus; the trunk reads its slots from it.
            timesteps: Stream name to its timestep.
            captures: Unsupported; must be empty.
            override: Unsupported; must be None.
            frozen_streams: Unsupported; must be empty.
            query_valid: Unsupported; must be empty.
            trunk: The group's ``WanSharedTrunk`` from ``WorldModel.trunks``.
            contexts: Stream name to ``(context input, context timestep)``.

        Returns:
            ``EngineOutput`` whose states hold each stream's own tokens after
            the shared output norm, with ``extras["t_embed"]``.

        Raises:
            ValueError: A missing trunk, mismatched stream sets or token
                counts, or an unsupported argument.
        """
        if trunk is None or group.trunk is None:
            raise ValueError("SharedTrunkEngine runs only groups that declare a TrunkSpec, with its trunk passed")
        unsupported = [name for name, value in (("captures", captures), ("override", override),
                                                ("frozen_streams", frozen_streams),
                                                ("query_valid", query_valid)) if value]
        if unsupported:
            raise NotImplementedError(f"SharedTrunkEngine does not support {unsupported}")
        names = group.stream_names
        for label, got in (("inputs", set(inputs)), ("modules", set(modules))):
            if got != set(names):
                raise ValueError(
                    f"SharedTrunkEngine.run: {label} stream set {sorted(got)} != group streams {list(names)}")
        if layout.stream_names != names:
            raise ValueError(f"SharedTrunkEngine.run: layout order {list(layout.stream_names)} != {list(names)}")
        contexts = dict(contexts or {})
        stray = sorted(set(contexts) - set(names))
        if stray:
            raise ValueError(f"SharedTrunkEngine.run: contexts for unknown streams {stray}")

        own: dict[str, int] = {}
        pieces: list[StreamState] = []
        for name in names:
            state = modules[name].prepare(inputs[name], timestep=timesteps.get(name), conditions=conditions)
            own[name] = state.num_tokens
            pieces.append(state)
            if name in contexts:
                value, context_t = contexts[name]
                pieces.append(modules[name].prepare(value, timestep=context_t, conditions=conditions))
            want = layout.range_of(name).length
            got = sum(piece.num_tokens for piece in pieces if piece.stream == name)
            if got != want:
                raise ValueError(
                    f"stream {name!r} prepared {got} tokens (own and context), but its layout "
                    f"segment has {want}; the layout and the batch disagree on the frame count")
        hidden = torch.cat([piece.hidden for piece in pieces], dim=1)
        modulation = torch.cat([piece.modulation for piece in pieces], dim=1)
        t_embed = torch.cat([piece.extras["t_embed"] for piece in pieces], dim=1)
        freqs = torch.cat([piece.extras["freqs"] for piece in pieces], dim=0)

        mask = self._materialize(plan, hidden.device)
        context, context_masks = trunk.embed_context(conditions)
        for layer_id in range(group.num_layers):
            if self.checkpoint_layers and torch.is_grad_enabled():
                hidden = checkpoint(self._layer, trunk, layer_id, hidden, modulation, freqs,
                                    context, context_masks, mask, use_reentrant=False)
            else:
                hidden = self._layer(trunk, layer_id, hidden, modulation, freqs, context, context_masks, mask)
        hidden = trunk.finalize(hidden, t_embed)

        states: dict[str, StreamState] = {}
        for name in names:
            segment = layout.range_of(name)
            stop = segment.start + own[name]
            states[name] = StreamState(stream=name, hidden=hidden[:, segment.start:stop],
                                       extras={"t_embed": t_embed[:, segment.start:stop]})
        return EngineOutput(states=states)

    def _materialize(self, plan: AttentionPlan, device: torch.device) -> tuple[str, Any]:
        """Lower the plan once per run; flex without structure falls back to dense."""
        updates: dict[str, Any] = {}
        if plan.structural is not None and plan.structural.device != device:
            updates["structural"] = plan.structural.to(device)
        if plan.key_valid is not None and plan.key_valid.device != device:
            updates["key_valid"] = plan.key_valid.to(device)
        if updates:
            plan = replace(plan, **updates)
        backend = "dense" if self.backend == "flex" and plan.structural is None else self.backend
        return backend, plan.materialize(backend, block_size=self.block_size)

    def _layer(self, trunk: Any, layer_id: int, hidden: Tensor, modulation: Tensor, freqs: Tensor,
               context: Mapping[str, Tensor], context_masks: Mapping[str, Tensor],
               mask: tuple[str, Any]) -> Tensor:
        block = trunk.blocks[layer_id]
        slots = trunk.layer_slots(layer_id, modulation)
        qkv = block.attention_io(hidden, shift_msa=slots["shift_msa"], scale_msa=slots["scale_msa"], freqs=freqs)
        backend, attention_mask = mask
        flex = self._compiled_flex if backend == "flex" and hidden.device.type == "cuda" else None
        out = _joint_attention(qkv, attention_mask, backend=backend, flex_kernel=flex)
        return block.post_attention(
            hidden, out, gate_msa=slots["gate_msa"], shift_mlp=slots["shift_mlp"],
            scale_mlp=slots["scale_mlp"], gate_mlp=slots["gate_mlp"],
            context=context, context_key_valid=context_masks or None)


def _mask_query_state(state: StreamState, mask: Tensor | None) -> StreamState:
    """Zero invalid query rows on ``state.hidden`` when ``mask`` is present."""
    if mask is None:
        return state
    return state.replace_hidden(state.hidden.masked_fill(~mask, 0.0))


def _resolve_query_valid(
    query_valid: Mapping[str, Tensor] | None,
    live: Mapping[str, StreamState],
) -> dict[str, Tensor]:
    """Validate optional per-stream ``[B, L]`` residual-zeroing masks once at stream entry."""
    if not query_valid:
        return {}
    resolved: dict[str, Tensor] = {}
    for name, value in query_valid.items():
        if name not in live:
            raise ValueError(f"query_valid references unknown stream {name!r}")
        hidden = live[name].hidden
        batch_size, token_count = hidden.shape[:2]
        if not isinstance(value, Tensor) or value.dtype != torch.bool:
            raise ValueError(f"stream {name!r} query_valid must be bool")
        if tuple(value.shape) != (batch_size, token_count):
            raise ValueError(
                f"stream {name!r} query_valid must have shape "
                f"[B,{token_count}], got {tuple(value.shape)}"
            )
        resolved[name] = value.to(device=hidden.device, dtype=torch.bool).unsqueeze(-1)
    return resolved


def _resolve_captures(captures: Mapping[str, Sequence[int]] | None,
                      index_maps: Mapping[str, Mapping[int, int]]
                      ) -> dict[str, tuple[int, ...]]:
    """Validate capture requests and normalize them.

    Args:
        captures: Stream name to the joint layers to capture, or None.
        index_maps: Stream name to its joint-to-local layer index map.

    Returns:
        Stream name to a tuple of joint layer indices. An empty dict when
        ``captures`` is falsy.

    Raises:
        KeyError: If a requested stream is not in the group.
        ValueError: If a requested joint layer is one the stream does not
            participate in. Raising beats skipping silently: the symptom of
            a silent skip is a KeyError from
            ``EngineOutput.require_capture`` over in L4, far from where the
            request was declared (validator V8 is meant to stop it at
            construction time).
    """
    if not captures:
        return {}
    stray = sorted(set(captures) - set(index_maps))
    if stray:
        raise KeyError(
            f"captures requested streams outside this group: {stray}; "
            f"group streams are {sorted(index_maps)}"
        )
    resolved: dict[str, tuple[int, ...]] = {}
    for name, layer_ids in captures.items():
        for layer_id in layer_ids:
            if layer_id not in index_maps[name]:
                raise ValueError(
                    f"captures asked to capture joint layer {layer_id} of "
                    f"stream {name!r}, but that stream does not participate "
                    f"in this layer; it participates in joint layers "
                    f"{sorted(index_maps[name])}"
                )
        resolved[name] = tuple(layer_ids)
    return resolved
