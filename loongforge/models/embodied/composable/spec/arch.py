# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``ArchSpec``, its construction-time checks, and ``build_arch_spec``.

Signatures follow ``docs/design/mot_spec_config.zh-CN.md`` §3.2 / §3.8.

The nine checks are grouped by the layer they belong to, one method per layer:
``_validate_visibility_layer`` (L1), ``_validate_stream_layer`` (L2),
``_validate_diffusion_layer`` (L3) and ``_validate_head_layer`` (L4). L0
(geometry and layout) has nothing to check here, so it has no method.

This file closes the config chain: once an ``ArchSpec`` is constructed
successfully, every layer check has passed and ``StreamCore.__init__`` no
longer has to validate any shape.

**Every check raises ``ValueError``; there is not a single ``assert``.**
``python -O`` strips asserts, and these checks are exactly the ones production
needs most.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, Protocol

import torch
from torch import Tensor

from ..diffusion.spec import DiffusionSpec
from ..geometry.layout import TokenLayout
from ..geometry.spec import GeometrySpec
from ..heads.hidden_ref import HiddenStateRef, captures_from_refs
from ..heads.spec import HeadSpec
from ..losses.loss import LossSpec, WeightRamp
from ..losses.protocols import LossMaskBuilder, SpecCheckable, _check_loss_mask
from ..streams.conditions import ConditionSpec, InjectionKind
from ..streams.engine import AttentionGroup
from ..streams.spec import StreamSpec
from ..visibility.combine import Visibility
from ..visibility.mask import ATTENTION_KEYS_VALID, AttentionMaskBuilder, AttentionPlan
from .batch_inputs import BatchInputs, DeclaresBatchInputs
from .core import get_provider
from .pairs import check_pairs, keys_of, value_of

__all__ = ["ArchConfigProtocol", "ArchSpec", "build_arch_spec"]

LabelProducer = Callable[[TokenLayout], Mapping[str, Tensor]]
"""Builds extra per-token labels from the geometry-derived layout."""

LayoutTransform = Callable[[TokenLayout], TokenLayout]
"""Optional post-processing transform applied to the built ``TokenLayout``."""


class StepLayout(Protocol):
    """Per-step token layout and attention plans, for models whose layout changes every step."""

    def __call__(self, spec: ArchSpec, raw: Mapping[str, Tensor]
                 ) -> tuple[TokenLayout, tuple[AttentionPlan, ...]]:
        """Draw this step's layout parameters and build the layout.

        Called by ``StreamCore.draw`` after every stream's noise and timesteps
        are drawn, so host-side draws made here follow them.

        Args:
            spec: The model spec.
            raw: Stream name to raw stream tensor of this step.

        Returns:
            The step's layout and one attention plan per attention group.
        """
        ...


@dataclass(frozen=True)
class ArchSpec:
    """Complete declaration of a model architecture.

    The return type of a provider and the model-declaration input consumed by
    ``StreamCore``. Runtime construction also receives the engine and token layout.

    ``attention_groups`` is a **tuple of attention groups**, not a flat list of streams:
    in EWAM the VL stream and the video stream do not share one joint
    attention, and that fact has to be visible in the type. A monolithic model
    is one group holding one stream (N=1 degenerates, it is not a special
    case).

    Attributes:
        model_type: Provider registry key for this model.
        geometry: Token geometry shared by all streams.
        attention_groups: Attention groups; each group is one joint attention.
        diffusion: Timestep samplers, schedule and stream noising policies.
        heads: Output head declarations.
        losses: Supervision targets, objectives and reductions.
        loss_masks: Ordered (stream name, mask builder) pairs. True units or cells count toward the loss.
        conditions: Condition declarations (channel concat, cross-attention,
            append-to-slot).
        visibility: ``(stream name, visibility)`` pairs, the visibility on
            that stream's query side; read through ``visibility_of``. A stream
            with no pair is fully bidirectional (``structural=None``), which
            is what monolithic models and the existing motus code do.
        token_labels: Optional producer of extra per-token labels, called with
            the layout built from ``geometry`` and merged into it by
            ``build_layout``. Labels a provider's visibility needs but
            ``GeometrySpec.build_labels`` does not produce (``phase``) live
            here, so the label and the rules that read it stay in one file.
        layout_transform: Optional post-processing transform applied to the
            built ``TokenLayout``.
        step_layout: Optional per-step layout. When set, the layout built from
            ``geometry`` only serves construction checks, and each step runs on
            the layout and plans this returns.
        attention_masks: Optional builder called by ``StreamCore.add_noise``.
            True in ``key_valid`` [B, total] permits a key. True in per-stream
            ``query_valid`` [B, L] keeps the query's residual.
        symmetric_padding: Also mask queries with key validity, without zeroing residuals.
            False retains key-only padding.
        attention_backend: Concrete backend resolved from YAML; ``"auto"`` is
            rejected by the L1 check.
        attention_block_size: Only meaningful for ``backend="flex"``; it must
            equal the ``Scenario.block_size`` used during negotiation.
        flex_kernel: Optional replacement for the FlexAttention call, handed
            to the engine as ``flex_kernel`` (C9). Only meaningful for
            ``backend="flex"``; ``None`` keeps the engine's own call.
        batch_inputs: Dtype policies for masks and extra hook inputs. The shell
            forwards values unchanged when the declared dtype is None.
        target_keys: Explicit loss targets, cast according to the shell's
            model dtype for floating-point values.
    """

    model_type: str
    geometry: GeometrySpec
    attention_groups: tuple[AttentionGroup, ...]
    diffusion: DiffusionSpec | None = None
    heads: tuple[HeadSpec, ...] = ()
    losses: tuple[LossSpec, ...] = ()
    conditions: tuple[ConditionSpec, ...] = ()
    visibility: tuple[tuple[str, Visibility], ...] = ()
    loss_masks: tuple[tuple[str, LossMaskBuilder], ...] = ()
    token_labels: LabelProducer | None = None
    attention_backend: str = "dense"    # [YAML] resolved backend, not "auto"
    attention_block_size: int | None = None
    # Only meaningful for backend="flex"; must match Scenario.block_size.
    layout_transform: LayoutTransform | None = None
    attention_masks: AttentionMaskBuilder | None = None
    symmetric_padding: bool = False
    # Also exclude padded queries from attention, retaining their residual states.
    step_layout: StepLayout | None = None
    flex_kernel: Callable[..., Tensor] | None = None

    def __post_init__(self) -> None:
        check_pairs("ArchSpec.visibility", self.visibility, Visibility)
        check_pairs("ArchSpec.loss_masks", self.loss_masks)
        for name, hook in (
            ("token_labels", self.token_labels),
            ("layout_transform", self.layout_transform),
            ("attention_masks", self.attention_masks),
            ("step_layout", self.step_layout),
            ("flex_kernel", self.flex_kernel),
        ):
            if hook is not None and not callable(hook):
                raise ValueError(f"ArchSpec.{name} must be callable, got {type(hook).__name__}")
        self._validate_stream_layer()
        self._validate_diffusion_layer()
        self._validate_head_layer()
        self._validate_loss_layer()
        self._validate_visibility_layer()
        # Resolve now so invalid declarations fail before model allocation.
        _ = self._batch_declarations

    @property
    def batch_inputs(self) -> BatchInputs:
        return self._batch_declarations[0]

    @property
    def target_keys(self) -> tuple[str, ...]:
        return self._batch_declarations[1]

    @cached_property
    def _batch_declarations(self) -> tuple[BatchInputs, tuple[str, ...]]:
        """Resolve forwarding policies once, preserving declaration order within each group."""
        reserved = {"global_step": "the trainer step"}
        for stream in self.streams:
            reserved.setdefault(stream.batch_key, f"stream {stream.name!r}")
        for cond in self.conditions:
            if cond.enabled:
                reserved.setdefault(cond.source_key, f"condition {cond.name!r}")
        targets = {loss.target_key: loss.name for loss in self.losses if loss.target_key is not None}
        for key, name in targets.items():
            if key in reserved:
                raise ValueError(f"target_key {key!r} of loss {name!r} is reserved for {reserved[key]}")
            reserved[key] = f"target_key of loss {name!r}"

        # Keep the first declaration for diagnostics, including explicit passthrough (None).
        declared: dict[str, tuple[torch.dtype | None, str]] = {}

        def add(key: str, dtype: torch.dtype | None, source: str) -> None:
            if not isinstance(key, str) or not key:
                raise ValueError(f"{source} declares invalid batch input key {key!r}")
            if key in reserved:
                raise ValueError(f"batch input {key!r} declared by {source} is reserved for {reserved[key]}")
            if dtype is not None and not isinstance(dtype, torch.dtype):
                raise ValueError(f"{source} declares invalid dtype {dtype!r} for batch input {key!r}")
            previous, owner = declared.setdefault(key, (dtype, source))
            if previous != dtype:
                raise ValueError(
                    f"batch input {key!r} has conflicting dtype policies: "
                    f"{owner} declares {previous}, {source} declares {dtype}"
                )

        def add_mask(keys: tuple[str, ...], source: str) -> None:
            for key in keys:
                # Legacy masks may read an explicit target, which keeps its target dtype.
                if key not in targets:
                    add(key, torch.bool, source)

        def add_hook(hook: object, source: str) -> None:
            if isinstance(hook, DeclaresBatchInputs):
                for key, dtype in hook.batch_inputs:
                    add(key, dtype, source)

        for stream, mask in self.loss_masks:
            add_mask(mask.batch_keys, f"loss_masks for stream {stream!r}")
        for loss in self.losses:
            source = f"loss {loss.name!r}"
            if loss.loss_mask is not None:
                add_mask(loss.loss_mask.batch_keys, f"{source}.loss_mask")
            if loss.gate is not None:
                add_mask(loss.gate.batch_keys, f"{source}.gate")
            add_hook(loss.reducer, f"{source}.reducer")
            add_hook(loss.target_fn, f"{source}.target_fn")
        for cond in self.conditions:
            if cond.enabled and cond.mask_key is not None:
                add_mask((cond.mask_key,), f"condition {cond.name!r}.mask_key")
        add_hook(self.attention_masks, "attention_masks")
        if self.attention_masks is not None and self.attention_backend == "flex":
            add(ATTENTION_KEYS_VALID, None, "flex attention_masks")
        if self.diffusion is not None:
            for stream, policy in self.diffusion.stream_noising:
                add_hook(policy.value_mask, f"stream_noising[{stream!r}].value_mask")
        return tuple((key, dtype) for key, (dtype, _) in declared.items()), tuple(targets)

    # ---- queries ----

    @property
    def streams(self) -> tuple[StreamSpec, ...]:
        """All streams, ordered by group then by position inside the group.

        Returns:
            A stable ordering, which is what optimizer parameter grouping
            relies on.
        """
        return tuple(spec for group in self.attention_groups for spec in group.streams)

    @property
    def stream_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.streams)

    def stream(self, name: str) -> StreamSpec:
        for spec in self.streams:
            if spec.name == name:
                return spec
        raise KeyError(
            f"model {self.model_type!r} has no stream {name!r}; "
            f"it has {list(self.stream_names)}"
        )

    @cached_property
    def _layout(self) -> TokenLayout:
        """Materialize the shared static labels once, even during meta-device initialization."""
        with torch.device("cpu"):
            layout = TokenLayout.from_geometry(self.geometry, self.streams)
            if self.token_labels is not None:
                layout = layout.with_labels(**dict(self.token_labels(layout)))
            return self.layout_transform(layout) if self.layout_transform is not None else layout

    def build_layout(self) -> TokenLayout:
        """Return the provider-extended layout used by this spec's construction checks."""
        return self._layout

    def resolve_ref(self, ref: HiddenStateRef, layout: TokenLayout | None = None) -> HiddenStateRef:
        """Replace a ``phase`` selection with the stream-local token range it labels.

        ``layout`` is a per-step layout (``step_layout``); None means the built layout.
        """
        if ref.phase is None:
            return ref
        token_range = (self._layout if layout is None else layout).phase_range(ref.stream, ref.phase)
        if token_range is None:
            raise ValueError(f"stream {ref.stream!r} has no tokens with phase {ref.phase!r}")
        return replace(ref, phase=None, token_range=token_range)

    def group_of(self, stream: str) -> AttentionGroup:
        """Find the attention group holding ``stream``.

        A stream never spans two attention groups: ``_check_stream_identity`` makes
        stream names globally unique.

        Args:
            stream: Stream name.

        Returns:
            The group whose streams include ``stream``.

        Raises:
            KeyError: No stream by that name; the message lists the existing
                names.
        """
        for group in self.attention_groups:
            if stream in group.stream_names:
                return group
        raise KeyError(
            f"model {self.model_type!r} has no stream {stream!r}; "
            f"it has {list(self.stream_names)}"
        )

    def head(self, name: str) -> HeadSpec:
        for spec in self.heads:
            if spec.name == name:
                return spec
        raise KeyError(
            f"model {self.model_type!r} has no output head {name!r}; "
            f"it has {[h.name for h in self.heads]}"
        )

    def losses_of(self, *, stream: str | None = None,
                  head: str | None = None) -> tuple[LossSpec, ...]:
        """Filter ``losses`` by source stream or head; neither returns all."""
        if stream is not None and head is not None:
            raise ValueError("losses_of: stream and head must not both be given")
        if stream is None and head is None:
            return self.losses
        return tuple(loss for loss in self.losses
                     if (loss.stream == stream if stream is not None
                         else loss.head == head))

    def condition(self, name: str) -> ConditionSpec:
        """Look up one condition declaration by name.

        The consumers (a stream module building its cross-attention condition
        projector, an input convolution counting channels) need
        ``ConditionSpec.width``, and the condition table is held only by this
        class. Letting stream modules scan ``conditions`` themselves would
        give the "slot name -> width" mapping a second implementation.

        Args:
            name: Condition name.

        Returns:
            The matching ``ConditionSpec``.

        Raises:
            KeyError: No condition by that name; the message lists the
                existing names.
        """
        for spec in self.conditions:
            if spec.name == name:
                return spec
        raise KeyError(
            f"model {self.model_type!r} has no condition {name!r}; "
            f"it has {[c.name for c in self.conditions]}"
        )

    def _hidden_refs(self) -> tuple[HiddenStateRef, ...]:
        return tuple(head.source for head in self.heads) + tuple(
            loss.target_ref for loss in self.losses if loss.target_ref is not None
        )

    def captures(self) -> dict[str, tuple[int, ...]]:
        """Derive the engine's capture requests from the head and self-distill tables.

        This is the request side of interface I3: declaration to request,
        derived in exactly one place.

        Returns:
            ``{stream_name: (joint_layer_id, ...)}`` with layer ids sorted.
        """
        return captures_from_refs(self._hidden_refs())

    def appended_to(self, slot: str, stream: str) -> tuple[str, ...]:
        """Condition names appended to slot ``slot`` for stream ``stream``.

        The order is the **declaration order** written by the provider, which
        is also the concatenation order along the token axis. It therefore
        needs a single source: relying on lexicographic order or on dict
        insertion order shows up as "renaming a condition moved the KV that
        attention reads" while every shape stays identical.

        Entries with ``enabled=False`` are skipped. That is the opposite of
        ``concat_channels``: here turning one off really removes a token, and
        a cross-attention KV length is data-dependent anyway, so it enters no
        weight shape.

        Args:
            slot: Host cross-attention slot name.
            stream: Target stream name.

        Returns:
            The appended condition names in declaration order.

        Raises:
            KeyError: ``stream`` is not a stream of this model.
        """
        self.stream(stream)
        return tuple(
            cond.name for cond in self.conditions
            if cond.kind is InjectionKind.APPEND_TO_SLOT
            and cond.enabled and cond.append_to == slot
            and stream in cond.targets
        )

    def concat_channels(self, stream: str) -> int:
        """Sum of condition channels concatenated onto ``stream``'s channels.

        This is where the existing ``in_dim=36`` comes from:
        ``wan_video_dit.py:484`` does ``torch.cat([x, y], dim=1)`` where ``y``
        is itself ``torch.cat([mask, y], dim=1)`` at ``:418``. So
        36 = 16 stream channels + 4 mask + 16 condition-frame latent. It is a
        **derived quantity** and does not deserve a field.

        It lives on ``ArchSpec`` rather than ``StreamSpec`` because the
        sum needs the stream name and the condition table at the same time,
        and only this class holds both. Conditions with ``enabled=False``
        still count: turning a condition off changes its value, not the shape
        of the input convolution. If it could change the shape, one YAML
        switch would make the same checkpoint fail to load.

        Args:
            stream: Target stream name.

        Returns:
            Total extra channel count, 0 when nothing concatenates.

        Raises:
            KeyError: ``stream`` is not a stream of this model.
        """
        self.stream(stream)             # raises and lists the existing names
        return sum(
            condition.width or 0
            for condition in self.conditions
            if condition.kind is InjectionKind.CHANNEL_CONCAT
            and stream in condition.targets
        )

    # ---- Per-layer checks. All raise ValueError; not a single assert ----
    # Message tags read (L<layer>/V<check>), so an error still points back at
    # the numbered check in the design doc.

    def _validate_stream_layer(self) -> None:
        """L2: stream identity, attention groups, joint widths, routes and conditions."""
        self._check_stream_identity()
        self._check_layer_mapping()
        self._check_joint_head_dim()
        self._check_joint_kv_heads()
        self._check_kv_routes()
        self._check_condition_slots()
        self._check_appended_slots()

    def _check_stream_identity(self) -> None:
        """Stream names are non-empty and globally unique.

        Globally unique rather than unique within a group: a stream name is
        at the same time a ``TokenLayout`` label value, a capture hook key,
        and an optimizer grouping key. Those three share one namespace.

        Raises:
            ValueError: ``attention_groups`` is empty, a name is the empty string, or
                two streams share a name.
        """
        if not self.attention_groups:
            raise ValueError(
                f"ArchSpec({self.model_type!r}).attention_groups must not be "
                f"empty (L2/V1)"
            )
        names = [spec.name for spec in self.streams]
        if any(not name for name in names):
            raise ValueError(
                f"stream names must not be the empty string (L2/V1): {names}"
            )
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(
                f"stream names must be globally unique (L2/V1), duplicates "
                f"are {duplicates}. A stream name is at once a layout label "
                "value, a capture key and an optimizer grouping key"
            )
        if self.layout_transform is not None:
            if not isinstance(self._layout, TokenLayout):
                raise ValueError(f"layout_transform must return TokenLayout, got {type(self._layout).__name__}")
            if self._layout.stream_names != tuple(names):
                raise ValueError(f"layout_transform must preserve stream order {names} (L2/V1)")

    def _check_layer_mapping(self) -> None:
        """Every stream's layer mapping resolves under its group's depth.

        ``resolve_layer_index_map`` already validates that the number of
        resolved participating layers equals the stream's ``num_layers``, so
        calling it once per stream covers the boundary conditions of the
        STRIDED and AT_LAYERS mapping modes.

        Raises:
            ValueError: A stream's layer mapping cannot be resolved against
                its group's joint layer count.
        """
        for group in self.attention_groups:
            for spec in group.streams:
                spec.resolve_layer_index_map(group.num_layers)

    def _check_joint_head_dim(self) -> None:
        """Joint streams share one ``head_dim``.

        ``num_heads`` and the residual width may differ between streams; only
        ``head_dim`` has to match, because the streams' queries and keys meet
        in one attention.

        ``AttentionGroup.__post_init__`` checks this already. Re-checking here
        is **deliberate**: a provider may hand-build an ``AttentionGroup`` or
        receive one from elsewhere, and checking again at the spec layer puts
        ``model_type`` in the error message.

        Raises:
            ValueError: Streams in one group disagree on ``head_dim``.
        """
        for group in self.attention_groups:
            head_dims = {spec.name: spec.head_dim for spec in group.streams}
            if len(set(head_dims.values())) != 1:
                raise ValueError(
                    f"model {self.model_type!r}: attention group "
                    f"{list(group.stream_names)} has unequal head_dim "
                    f"(L2/V3): {head_dims}"
                )

    def _check_joint_kv_heads(self) -> None:
        """Joint streams share one kv head count.

        Keys and values are concatenated along the token axis in one joint
        attention, so the kv head count has to match across the streams of a
        group even when ``num_heads`` differs (GQA).

        Raises:
            ValueError: Streams in one group disagree on their kv head count.
        """
        for group in self.attention_groups:
            # Resolved kv counts default to num_heads; unequal num_heads is the
            # engine's runtime check, not this one.
            if len({spec.num_heads for spec in group.streams}) != 1:
                continue
            kv_heads = {spec.name: spec.kv_heads for spec in group.streams}
            if len(set(kv_heads.values())) != 1:
                raise ValueError(
                    f"model {self.model_type!r}: attention group "
                    f"{list(group.stream_names)} has unequal num_kv_heads "
                    f"(L2/V3): {kv_heads}"
                )

    def _check_kv_routes(self) -> None:
        """KV route endpoints are in one group with in-range layer ids.

        Cross-group routing is rejected: each group owns its own joint
        attention, so taking KV across groups couples two attentions in a way
        that visibility (L1) cannot see.

        ``AttentionGroup.__post_init__`` already checks that both endpoints
        belong to the group; what is re-checked here are the layer ids on both
        sides. Route layer ids are **local** to each stream (the ``KVRoute``
        convention), and mixing them up with joint layer ids is the easiest
        mistake to make here.

        Raises:
            ValueError: A ``src_layers`` or ``dst_layers`` entry is >= that
                stream's ``num_layers``.
        """
        for group in self.attention_groups:
            for route in group.routes:
                src_spec = group.spec_of(route.src)
                dst_spec = group.spec_of(route.dst)
                for side, layers, spec in (
                        ("src_layers", route.src_layers, src_spec),
                        ("dst_layers", route.dst_layers, dst_spec)):
                    bad = [layer for layer in layers
                           if layer >= spec.num_layers]
                    if bad:
                        raise ValueError(
                            f"KVRoute({route.src!r} → {route.dst!r}).{side} "
                            f"contains {bad}, out of range for stream "
                            f"{spec.name!r} with num_layers="
                            f"{spec.num_layers} (L2/V4)"
                        )

    def _check_condition_slots(self) -> None:
        """Reconcile the condition table against each stream's slots.

        Both directions are checked:

          - a condition's ``targets`` must be real stream names;
          - a CROSS_ATTENTION condition's name must appear in the target
            stream's ``cross_kv_slots``, and conversely every slot a stream
            declares must be filled by some condition.

        This is the reconciliation point created by separating "the Nth
        condition input" from "the Nth output head". The existing code aligns
        them by index, so adding one condition silently shifts the rest onto
        the wrong slots.

        Raises:
            ValueError: Duplicate condition names, a target naming a
                non-existent stream, a declared slot with no condition, or a
                condition injecting a slot the stream never declared.
        """
        known = set(self.stream_names)
        names = [spec.name for spec in self.conditions]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(
                f"duplicate ConditionSpec names (L2/V7): {duplicates}"
            )
        cross_by_stream: dict[str, set[str]] = {
            name: set() for name in known
        }
        for cond in self.conditions:
            if cond.enabled and cond.source_encoder_stream is not None:
                source = cond.source_encoder_stream
                if source not in known or self.stream(source).source_encoder is None:
                    raise ValueError(
                        f"ConditionSpec({cond.name!r}) needs a source_encoder on stream {source!r} (L2/V7)"
                    )
            missing = sorted(set(cond.targets) - known)
            if missing:
                raise ValueError(
                    f"ConditionSpec({cond.name!r}).targets names streams that "
                    f"do not exist: {missing}; this model has "
                    f"{sorted(known)} (L2/V7)"
                )
            if cond.kind is InjectionKind.CROSS_ATTENTION and cond.enabled:
                for target in cond.targets:
                    cross_by_stream[target].add(cond.name)
        for spec in self.streams:
            declared = set(spec.cross_kv_slots)
            filled = cross_by_stream[spec.name]
            unfilled = sorted(declared - filled)
            if unfilled:
                raise ValueError(
                    f"stream {spec.name!r} declares cross_kv_slots "
                    f"{unfilled}, but no CROSS_ATTENTION condition injects "
                    "them (L2/V7)"
                )
            unused = sorted(filled - declared)
            if unused:
                raise ValueError(
                    f"conditions {unused} inject stream {spec.name!r} as "
                    f"CROSS_ATTENTION, but its "
                    f"cross_kv_slots={list(spec.cross_kv_slots)} "
                    "does not contain those slots (L2/V7)"
                )

    def _check_appended_slots(self) -> None:
        """The four checks on ``APPEND_TO_SLOT``.

        This kind of condition creates no KV weights of its own; it rides on a
        host slot. So what has to be checked is whether the ride exists and
        whether there is room on it:

          1. the host slot must be a real condition that uses
             CROSS_ATTENTION. Appending onto a channel-concat condition is
             meaningless, and the symptom would be a dimension mismatch in a
             ``cat`` during forward;
          2. the two ``width`` values must be equal, since both go through the
             same condition projector;
          3. ``targets`` must be a subset of the host's ``targets``, otherwise
             some stream receives a span of context it has no projector for;
          4. if the host is disabled, this condition must be disabled too:
             with no host there is nowhere to append.

        Raises:
            ValueError: Any of the four checks fails.
        """
        by_name = {cond.name: cond for cond in self.conditions}
        for cond in self.conditions:
            if cond.kind is not InjectionKind.APPEND_TO_SLOT:
                continue
            host = by_name.get(str(cond.append_to))
            if host is None:
                raise ValueError(
                    f"condition {cond.name!r} appends to slot "
                    f"{cond.append_to!r}, but this model has no such "
                    f"condition; it has {sorted(by_name)} (L2/V7)"
                )
            if host.kind is not InjectionKind.CROSS_ATTENTION:
                raise ValueError(
                    f"condition {cond.name!r} appends to {host.name!r}, whose "
                    f"kind={host.kind.value!r}; only a CROSS_ATTENTION slot "
                    "has a tail to append to (L2/V7)"
                )
            if cond.width != host.width:
                raise ValueError(
                    f"condition {cond.name!r} has width={cond.width} while "
                    f"host slot {host.name!r} has width={host.width} "
                    f"(L2/V7); "
                    "both go through the same condition projector, so "
                    "different widths cannot be concatenated"
                )
            outside = sorted(set(cond.targets) - set(host.targets))
            if outside:
                raise ValueError(
                    f"condition {cond.name!r} injects streams {outside}, but "
                    f"host slot {host.name!r} does not inject them (targets="
                    f"{list(host.targets)}); those streams have no projector "
                    "for that span of context (L2/V7)"
                )
            if cond.enabled and not host.enabled:
                raise ValueError(
                    f"condition {cond.name!r} is enabled, but its host slot "
                    f"{host.name!r} is disabled; the append has nowhere to go "
                    "(L2/V7)"
                )

    def _validate_diffusion_layer(self) -> None:
        """L3: validate timestep wiring and sampler broadcast axes (V5)."""
        if self.diffusion is None:
            needs = sorted(spec.name for spec in self.streams if spec.needs_timestep)
            if needs:
                raise ValueError(
                    f"streams {needs} declare needs_timestep=True, but "
                    "ArchSpec.diffusion is None (L3/V5)")
        else:
            self.diffusion.validate_against(
                self.streams,
                latent_frames=self.geometry.latent_grid[0] if self.geometry.has_video else None)
            for _, sampler in self.diffusion.timesteps:
                sampler.broadcast.validate(self._layout)

    def _check_hidden_ref(
        self,
        ref: HiddenStateRef,
        *,
        owner: str,
        known_streams: set[str],
        tag: str,
    ) -> None:
        """Check the source stream, final token range and participating joint layer."""
        if ref.stream not in known_streams:
            raise ValueError(
                f"{owner} points at unknown stream {ref.stream!r}; "
                f"streams are {sorted(known_streams)} ({tag})"
            )
        ref = self.resolve_ref(ref)
        if ref.token_range is not None:
            length = self._layout.range_of(ref.stream).length
            if ref.token_range[1] > length:
                raise ValueError(
                    f"{owner} on stream {ref.stream!r} has token_range={ref.token_range} "
                    f"that exceeds the stream's {length} tokens ({tag})"
                )
        if ref.layer is None:
            return
        group = self.group_of(ref.stream)
        index_map = group.layer_index_maps()[ref.stream]
        if ref.layer not in index_map:
            raise ValueError(
                f"{owner} captures joint layer {ref.layer} of stream {ref.stream!r}, "
                f"but that stream does not participate at that layer; "
                f"capturable layers are {sorted(index_map)} ({tag})"
            )

    def visibility_of(self, stream: str) -> Visibility | None:
        """``stream``'s query-side visibility; ``None`` means bidirectional."""
        return value_of(self.visibility, stream)

    def loss_mask_of(self, stream: str) -> LossMaskBuilder | None:
        """Return the mask declared on the stream, if any."""
        return value_of(self.loss_masks, stream)

    def effective_loss_mask(self, loss: LossSpec, *, is_stream_target: bool | None = None) -> LossMaskBuilder | None:
        """Return the mask builder used to validate and compute ``loss``.

        Resolution matches ``StreamCore._loss_value``:
          1. Explicit per-term ``loss.loss_mask`` always wins.
          2. Otherwise, stream-level ``self.loss_mask_of(stream)`` applies when
             ``loss`` supervises the stream flow target (``is_stream_target``) or
             an explicit ``target_key`` on a non-diffusion stream.
        """
        if loss.loss_mask is not None:
            return loss.loss_mask
        stream = (
            loss.stream if loss.stream is not None
            else self.head(str(loss.head)).source_stream
        )
        if is_stream_target is None:
            is_stream_target = loss.uses_stream_target
        timesteps = self.diffusion.timestep_streams if self.diffusion is not None else ()
        if is_stream_target or (loss.target_key is not None and stream not in timesteps):
            return self.loss_mask_of(stream)
        return None

    def _validate_loss_layer(self) -> None:
        """L3: loss terms are non-empty, unique, and bound to valid sources (V6)."""
        if not self.losses:
            raise ValueError(
                "ArchSpec.losses must not be empty: a model with no loss "
                "cannot train (L3/V6)"
            )
        names = [loss.name for loss in self.losses]
        if len(set(names)) != len(names):
            raise ValueError(f"ArchSpec.losses has duplicate names: {names} (L3/V6)")
        known_streams = set(self.stream_names)
        if not all(isinstance(name, str) for name, _ in self.loss_masks):
            raise TypeError("ArchSpec.loss_masks requires string stream names")
        unknown_masks = sorted(set(keys_of(self.loss_masks)) - known_streams)
        if unknown_masks:
            raise ValueError(
                f"loss_masks names unknown streams {unknown_masks}; "
                f"streams are {sorted(known_streams)} (L3/V6)")
        for stream, mask in self.loss_masks:
            try:
                _check_loss_mask(mask, f"loss_masks for stream {stream!r}")
            except TypeError as exc:
                raise ValueError(f"{exc} (L3/V6)") from exc

        sources = {spec.name: spec.source_stream for spec in self.heads}
        timesteps = self.diffusion.timestep_streams if self.diffusion is not None else ()
        for loss in self.losses:
            if loss.stream is not None and loss.stream not in known_streams:
                raise ValueError(
                    f"LossSpec({loss.name!r}).stream={loss.stream!r} is not a "
                    f"stream of this model; this model's streams are "
                    f"{sorted(known_streams)} (L3/V6)"
                )
            if loss.head is not None and loss.head not in sources:
                raise ValueError(
                    f"LossSpec({loss.name!r}).head={loss.head!r} is not a "
                    f"head of this model; its heads are "
                    f"{sorted(sources)} (L3/V6)"
                )
            stream = loss.stream if loss.stream is not None else sources[loss.head]
            loss.broadcast.validate(self._layout)
            if loss.weight_of is not None:
                if self.diffusion is None or stream not in timesteps:
                    raise ValueError(
                        f"LossSpec({loss.name!r}).weight_of={type(loss.weight_of).__name__} "
                        f"weights by the source stream's timestep, but stream {stream!r} "
                        "draws none; leave weight_of as None (L3/V6)")
                sampler = self.diffusion.sampler_for(stream)
                loss.weight_of.check(sampler, loss=loss.name)
                if loss.weight_of.preserves_timestep_axes and loss.broadcast.axes != sampler.broadcast.axes:
                    raise ValueError(
                        f"LossSpec({loss.name!r}).broadcast={loss.broadcast.axes} does not match "
                        f"the timestep axes {sampler.broadcast.axes} used by {type(loss.weight_of).__name__} (L3/V6)"
                    )
            if loss.target_ref is not None:
                self._check_hidden_ref(
                    loss.target_ref,
                    owner=f"LossSpec({loss.name!r}).target_ref",
                    known_streams=known_streams,
                    tag="L3/V6",
                )
            for hook in (loss.target_fn, loss.gate):
                if isinstance(hook, SpecCheckable) and callable(hook.check):
                    hook.check(self, loss=loss.name)
            mask = self.effective_loss_mask(loss)
            loss.reducer.check_mask(loss, mask, stream=stream)
            if mask is not None and loss.uses_stream_target:
                raw_ndim = self.stream(stream).raw_ndim
                if raw_ndim is not None:
                    loss.reducer.check_raw_mask(loss, mask, raw_ndim=raw_ndim)

    def _validate_head_layer(self) -> None:
        """L4: head names are unique and every head's source is reachable.

        Check unique names, enabled conditions, ``HeadSpec.weight`` equal to 1.0
        (the coefficient lives on ``LossSpec``), a known source stream, and when
        a head reads an intermediate layer, that joint layer id is one the
        stream actually participates in.

        The last one is the easiest to get wrong today: intermediate layers
        are taken with a hook, the layer id is written at the call site, and
        whether the stream participates in that layer can only be known by
        reading ``layer_mapping``. Once this passes, the requests derived by
        ``captures()`` are necessarily satisfiable.

        Raises:
            ValueError: Duplicate head names, a ``HeadSpec.weight`` other than
                1.0, an unknown ``source_stream``, or a capture layer the
                stream does not participate in.
        """
        names = [spec.name for spec in self.heads]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(
                f"duplicate output head names (L4/V8): {duplicates}"
            )
        known = set(self.stream_names)
        enabled = {cond.name for cond in self.conditions if cond.enabled}
        for spec in self.heads:
            missing = sorted(set(spec.conditions) - enabled)
            if missing:
                raise ValueError(
                    f"HeadSpec({spec.name!r}).conditions names {missing} that are not enabled conditions; "
                    f"enabled: {sorted(enabled)} (L4/V8)")
            if spec.weight != 1.0:
                raise ValueError(
                    f"HeadSpec({spec.name!r}).weight={spec.weight}: loss "
                    "coefficients live on LossSpec (YAML heads."
                    f"{spec.name}.weight writes LossSpec.weight), so "
                    "HeadSpec.weight must stay 1.0; a weight in two places "
                    "with only one taking effect is a silent reweighting (L4/V8)"
                )
            self._check_hidden_ref(
                spec.source,
                owner=f"HeadSpec({spec.name!r}).source",
                known_streams=known,
                tag="L4/V8",
            )
            if (self.geometry.has_video
                    and spec.needs_timestep_embedding
                    and self.stream(spec.source_stream).token_timestep is not None):
                region = self.resolve_ref(spec.source).token_range
                stop = self._layout.range_of(spec.source_stream).length if region is None else region[1]
                if stop > self.geometry.padded_seq_len:
                    raise ValueError(
                        f"HeadSpec({spec.name!r}) requests timestep embeddings beyond the "
                        f"{self.geometry.padded_seq_len} video positions covered by TokenTimestep (L4/V8)")

    def _validate_visibility_layer(self) -> None:
        """L1: the backend is resolved, and ``flex`` carries a block size.

        **Whether an engine implements the named backend is not checked here.**
        That question belongs to the engine, and the engine is chosen by the
        model family (``core_options["engine_cls"]`` on the family shell),
        which does not exist at spec-construction time.
        ``StreamCore.from_spec`` asks it, before any parameter is allocated. A name whitelist at this layer would be a
        second list that no engine consults, and the two drift: a backend in
        the list with no implementation passes here and raises in the engine
        constructor, while a backend an engine does implement is rejected
        before it is ever asked.

        What stays here is the pair of checks that hold for *every* engine,
        because they are about the field pair rather than about any kernel.
        The full form of the engine-side check is the three-way negotiation
        ``CompiledMask.supports(vis, scenario)``, run once for training and
        once for inference; that belongs to Lane A and ships with S4.

        Raises:
            ValueError: ``attention_backend`` is ``"auto"``, ``"flex"``
                without a positive ``attention_block_size``, or a block size
                or a ``flex_kernel`` given for a non-flex backend.
        """
        if self.flex_kernel is not None and self.attention_backend != "flex":
            raise ValueError(
                f"model {self.model_type!r}: flex_kernel is only meaningful when "
                f"backend='flex'; current backend={self.attention_backend!r}"
            )
        if self.attention_backend == "auto":
            raise ValueError(
                f"model {self.model_type!r}: attention_backend does not "
                "accept 'auto'; it must already be resolved to a concrete "
                "backend at build time (L1/V9)"
            )
        if self.attention_backend == "flex":
            if self.attention_block_size is None \
                    or self.attention_block_size <= 0:
                raise ValueError(
                    "attention_backend='flex' requires a positive "
                    f"attention_block_size (L1/V9), got "
                    f"{self.attention_block_size}. "
                    "It must equal the Scenario.block_size used during "
                    "negotiation: a different value is a different mask, and "
                    "the BlockMask gets captured by torch.compile"
                )
        elif self.attention_block_size is not None:
            raise ValueError(
                f"attention_block_size is only meaningful when "
                f"backend='flex'; current "
                f"backend={self.attention_backend!r} (L1/V9)"
            )


class ArchConfigProtocol(Protocol):
    """What ``build_arch_spec`` reads off a model config.

    Every composable model shares these; nothing here names a model or a topology
    (rule R5). A per-model config adds only *provider keyword arguments* on
    top, which is what ``provider_kwargs()`` returns. ``ArchModelConfig``
    satisfies this protocol; it is declared here because the spec layer must
    not import the shell layer that defines it.
    """

    model_type: str
    geometry: Mapping[str, Any]
    streams: Mapping[str, Any]
    diffusion: Mapping[str, Any]
    heads: Mapping[str, Any]
    attention_backend: str | None
    attention_block_size: int | None

    def provider_kwargs(self) -> dict[str, Any]:
        """The per-model provider keyword arguments."""

_HEAD_KNOBS: frozenset[str] = frozenset({"weight", "warmup_steps", "enabled"})
"""Keys a YAML ``heads.<name>:`` block may carry.

All three land on the ``LossSpec`` that consumes the head, never on the
``HeadSpec``: weight ownership is defined in exactly one place, and a head that
also carried a weight would let two numbers disagree silently
(``_validate_head_layer`` rejects a ``HeadSpec.weight`` other than 1.0).
"""


def _plain(value: Any) -> dict[str, Any]:
    """Shallow-convert a config section to a plain ``dict``.

    OmegaConf hands back ``DictConfig`` objects, which are ``MutableMapping``
    but are not ``dict`` and resolve interpolations lazily. One level of
    ``dict()`` per nesting level keeps the spec layer free of an OmegaConf
    import while still accepting both plain dicts and ``DictConfig``.

    Args:
        value: A mapping section, or ``None`` / an empty mapping.

    Returns:
        A plain ``dict``; empty when ``value`` is falsy.

    Raises:
        TypeError: ``value`` is neither falsy nor a mapping.
    """
    if not value:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(
            f"a config section must be a mapping, got "
            f"{type(value).__name__}; geometry / streams / diffusion / heads "
            "are all key: value structures"
        )
    return dict(value)


def _flatten_per_stream(section: str, body: dict[str, Any],
                        into: dict[str, Any]) -> None:
    """Flatten a ``<stream>: {<key>: value}`` section into provider kwargs.

    The provider signature is flat (``video_num_layers=``), while the YAML is
    nested per stream. Only ``streams:`` goes through here; ``diffusion:``
    reaches the provider whole, as ``diffusion=`` (``resolve_diffusion``),
    because its keys belong to the objects the provider builds, not to the
    provider's signature. Flattening ``streams:`` rather than giving the
    providers a nested parameter keeps one invariant worth having: a typo in a
    YAML key becomes an unexpected keyword argument at the provider call, which
    names both the model and the key.

    Args:
        section: Section name, used only in the collision message.
        body: The already-plain section, ``{stream_name: {key: value}}``.
        into: Accumulator for the provider keyword arguments; mutated in place.

    Raises:
        TypeError: A stream's body is not a mapping.
        ValueError: Two sections produce the same keyword argument. That can
            only happen when the same ``<stream>_<key>`` is written twice, and
            silently keeping one of them would make half the YAML inert.
    """
    for stream_name, knobs in body.items():
        if not isinstance(knobs, Mapping):
            raise TypeError(
                f"{section}.{stream_name} must be a mapping, "
                f"got {type(knobs).__name__}"
            )
        for key, value in knobs.items():
            name = f"{stream_name}_{key}"
            if name in into:
                raise ValueError(
                    f"the config gives {name!r} two sources "
                    f"({section}.{stream_name}.{key} and another section); "
                    "a provider can only take one value"
                )
            into[name] = value


def _reweight(loss: LossSpec, knobs: Mapping[str, Any]) -> LossSpec:
    """Apply one ``heads.<name>:`` block to the ``LossSpec`` that consumes it.

    ``weight`` and ``warmup_steps`` are two views of the same number, so they
    are resolved together: with a warmup the effective weight lives in
    ``WeightRamp.end_value`` and ``LossSpec.weight`` is ignored by
    ``weight_at``, which is why writing only ``weight`` onto a ramped loss has
    to move ``end_value`` rather than ``weight``.

    Args:
        loss: The term declared by the provider.
        knobs: The YAML block, already plain.

    Returns:
        A new ``LossSpec``; ``loss`` itself when the block is empty.

    Raises:
        ValueError: The block carries a key outside ``_HEAD_KNOBS``.
    """
    stray = sorted(set(knobs) - _HEAD_KNOBS)
    if stray:
        raise ValueError(
            f"heads.{loss.head} got unknown keys {stray}; "
            f"the writable ones are {sorted(_HEAD_KNOBS)}"
        )
    ramp = loss.ramp
    weight = float(knobs.get("weight",
                             ramp.end_value if ramp else loss.weight))
    warmup = int(knobs.get("warmup_steps", ramp.end_step if ramp else 0))
    if warmup > 0:
        ramp = WeightRamp(start_step=ramp.start_step if ramp else 0,
                          end_step=warmup,
                          start_value=ramp.start_value if ramp else 0.0,
                          end_value=weight)
    else:
        ramp = None
    out = replace(loss, weight=weight, ramp=ramp)
    if "enabled" in knobs:
        out = replace(out, enabled=bool(knobs["enabled"]))
    return out


def _apply_heads(spec: ArchSpec,
                 heads: dict[str, Any]) -> ArchSpec:
    """Rewrite the loss table from the ``heads:`` section.

    This one override is safe *after* the provider has run, unlike the
    geometry: no provider derives anything from a loss weight, so replacing the
    table cannot leave a stale derived value behind.

    Args:
        spec: The provider's output.
        heads: ``{head_name: {knob: value}}``, already plain.

    Returns:
        ``spec`` when the section is empty, otherwise a copy whose
        ``losses`` carries the new weights.

    Raises:
        ValueError: A head name matches no loss term. The message lists the
            terms that do exist, because the usual cause is naming the head
            (``video_flow``) where the loss happens to use another name.
    """
    if not heads:
        return spec
    known = {loss.head: loss.name for loss in spec.losses
             if loss.head is not None}
    stray = sorted(set(heads) - set(known))
    if stray:
        raise ValueError(
            f"{stray} in the heads section is consumed by no loss term; "
            f"the current head to loss term mapping is {known}"
        )
    losses = tuple(
        _reweight(loss, _plain(heads[loss.head]))
        if loss.head in heads else loss
        for loss in spec.losses
    )
    return replace(spec, losses=losses)


def _apply_backend(spec: ArchSpec, backend: str | None,
                   block_size: int | None) -> ArchSpec:
    """Swap the attention backend, keeping ``attention_block_size`` consistent.

    The two fields are coupled by the L1 check: a block size is required
    exactly when the backend is ``"flex"`` and rejected otherwise, and the
    provider's ``flex_kernel`` is kept only while the backend stays flex. Overriding
    the backend alone would therefore fail in both directions, so the block
    size is carried along here instead of being a second, independently
    overridable knob.

    Args:
        spec: The provider's output.
        backend: Target backend, or ``None`` to keep the provider's choice.
        block_size: Block size for ``"flex"``. ``None`` reuses the provider's
            value, which is what a YAML that only names the backend wants.

    Returns:
        ``spec`` unchanged when nothing is overridden.

    Raises:
        ValueError: Switching to ``"flex"`` with no block size available from
            either the YAML or the provider.
    """
    if backend is None and block_size is None:
        return spec
    backend = backend or spec.attention_backend
    if backend == "flex":
        block_size = block_size or spec.attention_block_size
        if not block_size:
            raise ValueError(
                "attention_backend='flex' needs an attention_block_size, "
                "and neither the config nor the provider supplied one (L1/V9)"
            )
    else:
        # A non-flex backend carrying a block size or a flex kernel is rejected
        # outright by the L1 check. Clear both here instead of raising, because
        # "switch from flex to dense" should take one config line.
        block_size = None
    return replace(spec, attention_backend=backend, attention_block_size=block_size,
                   flex_kernel=spec.flex_kernel if backend == "flex" else None)


def build_arch_spec(config: ArchConfigProtocol) -> ArchSpec:
    """Turn one model config into an ``ArchSpec``.

    The four steps are ordered and the order is load-bearing:

    1. Look the provider up by ``config.model_type``. Model identity has a
       single source — the ``--model-name`` launch argument, which selects the
       config whose ``model_type`` is this key. No YAML line says "this is
       VPP2" beyond that one field.
    2. Translate the config sections into **keyword arguments**: ``geometry:``
       stays a mapping, ``streams:`` is flattened to ``<stream>_<key>``,
       ``diffusion:`` stays a mapping and is passed as ``diffusion=``, which
       the provider resolves over its own defaults before it builds its
       samplers (``resolve_diffusion``, where a key outside the provider's
       table raises), and the per-model subclass fields are passed by name. The config
       object itself never reaches a provider (rule R5): a provider that
       could read it would be free to pull topology out of YAML.
    3. Call the provider. Everything structural — stream count, visibility,
       condition table, loss terms — is Python code there, so steps 1–2 can
       only move numbers, never shapes of the graph.
    4. Apply the overrides that are safe after the provider: the loss
       weights and the attention backend. Geometry is deliberately *not* here; it has to reach
       the provider as an argument because visibility and the flow heads are
       derived from it (see ``_resolve_geometry``).

    Args:
        config: A model config (``ArchConfigProtocol``): ``model_type``, the six
            shared sections, and ``provider_kwargs()`` for the per-model
            extras.

    Returns:
        A validated ``ArchSpec``. The four layer checks run inside
        ``__post_init__``, both for this path and for a hand-written spec in a
        test, so no check can be bypassed by constructing one directly.

    Raises:
        ValueError: No ``model_type``, or a section is malformed.
        KeyError: ``model_type`` is not a registered provider.
        TypeError: The provider returned something other than a
            ``ArchSpec``, or a section has the wrong Python type.
    """
    model_type = config.model_type
    if not model_type:
        raise ValueError(
            "the config has no model_type; it is the provider registry key. "
            "Model identity has a single source, the --model-name launch "
            "argument"
        )
    provider = get_provider(model_type)

    kwargs: dict[str, Any] = {}
    geometry = _plain(config.geometry)
    if geometry:
        kwargs["geometry"] = geometry
    _flatten_per_stream("streams", _plain(config.streams), kwargs)
    kwargs.update(config.provider_kwargs())
    diffusion = _plain(config.diffusion)
    if diffusion:
        kwargs["diffusion"] = diffusion

    spec = provider(**kwargs)
    if not isinstance(spec, ArchSpec):
        raise TypeError(
            f"provider(model_type={model_type!r}) returned "
            f"{type(spec).__name__}, it must return an ArchSpec"
        )
    spec = _apply_heads(spec, _plain(config.heads))
    return _apply_backend(spec, config.attention_backend,
                          config.attention_block_size)
