# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L2 condition injection: ``InjectionKind`` / ``Condition`` / ``ConditionBus``.

Lane B. Signatures follow ``docs/design/mot_layer_interfaces.zh-CN.md`` §4.4;
``ConditionSpec`` configurability follows ``mot_spec_config.zh-CN.md`` §3.5,
where only ``enabled`` and ``dropout_prob`` are YAML-visible.

This module closes one of the gaps shared by all three surveyed frameworks:
"the Nth condition input" and "the Nth output head" were treated as the same
index. Conditions travel on this bus, heads live in ``heads/``, and the two
never meet.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

import torch
from torch import Tensor, nn

from loongforge.models.embodied.input_masks import require_all

from ..spec.core import Spec
from .source_cache import SourceCache
from .sources import BatchSource

__all__ = ["InjectionKind", "Condition", "ConditionBus", "ConditionSpec", "ConditionValueMask", "FeaturePadMask",
           "materialize_conditions"]


class InjectionKind(Enum):
    """How a condition enters the model.

    The five ways are physically different operations, not parameters of one
    operation.
    """

    CROSS_ATTENTION = "cross_attention"   # used as cross-attention KV
    ADD_TO_MODULATION = "add_to_modulation"   # added to the modulation
                                              # vector, timestep style
    CONCAT_TOKENS = "concat_tokens"       # extra tokens in the joint sequence
    CHANNEL_CONCAT = "channel_concat"     # concatenated onto the residual
                                          # channel axis, once at the entry
    APPEND_TO_SLOT = "append_to_slot"     # appended to an existing
                                          # cross-attention slot
    # The fifth differs from the first in parameters, not position:
    # APPEND_TO_SLOT creates no new k/v/norm_k. It concatenates along the
    # token axis BEFORE the host slot's condition projector, so it shares the
    # host's KV weights. VPP2 proprio is this kind (``vpp2.py:520-539``: the
    # output of one ``Linear(proprio_dim, text_dim)`` is cat'ed onto the tail
    # of the text context). Forcing it into CROSS_ATTENTION would add
    # 3 x num_layers tensors that do not exist in the checkpoint.


@dataclass(frozen=True)
class Condition:
    """One materialized condition.

    Attributes:
        name: Key under which it sits on the bus.
        kind: Injection mechanism.
        value: The condition tensor.
        targets: Set of stream names it is injected into. One condition may
            feed several streams or just one. An empty set is rejected
            because a condition with no target is dead configuration, which
            in the current code can only be found by reading the code.
        key_valid: ``[B, Lc]`` bool, True where the token is real. For a
            CROSS_ATTENTION or APPEND_TO_SLOT condition this is the key
            padding mask of that slot; None means every token is real, which
            keeps the attention call maskless.

            It rides on the condition rather than on a separate channel
            because it is derived from the same batch entry as ``value`` and
            has to stay the same length: an independent channel can only
            reconcile the two lengths at runtime. Note this is still the
            per-sample channel of the structural/per-sample split: nothing
            about it reaches ``ConditionSpec``, which stays pure topology.
    """

    name: str
    kind: InjectionKind
    value: Tensor
    targets: frozenset[str]
    key_valid: Tensor | None = None

    def __post_init__(self) -> None:
        if not self.targets:
            raise ValueError(
                f"Condition({self.name!r}).targets must not be empty: a "
                "condition with no injection target is dead configuration"
            )
        if self.key_valid is None:
            return
        if self.key_valid.dtype is not torch.bool:
            raise ValueError(
                f"Condition({self.name!r}).key_valid must be bool, got "
                f"{self.key_valid.dtype}; a float mask would be read as an "
                "additive bias by one backend and as a keep-flag by another"
            )
        want = tuple(self.value.shape[:2])
        if tuple(self.key_valid.shape) != want:
            raise ValueError(
                f"Condition({self.name!r}).key_valid has shape "
                f"{tuple(self.key_valid.shape)}, expected [B, Lc]={list(want)} "
                "to match value; a shorter mask would silently broadcast"
            )

    def goes_to(self, stream: str) -> bool:
        """Report whether this condition is injected into ``stream``."""
        return stream in self.targets


@dataclass
class ConditionBus:
    """The condition bus, populated by step 2 of ``WorldModel.forward``.

    Stream modules then pick conditions off it by name.

    Why a bus instead of several ``forward`` parameters: the number of
    conditions differs per model (two for VPP2, three for EWAM, zero for a
    monolithic model) and a parameter list is part of the signature. With a
    bus, adding a condition changes no signature.

    Attributes:
        conditions: Mapping from condition name to ``Condition``.
        extras: Per-step auxiliary tensors for stream preparation, separate from injected conditions.
    """

    conditions: dict[str, Condition] = field(default_factory=dict)
    extras: Mapping[str, Tensor] = field(default_factory=dict)

    def with_extras(self, extras: Mapping[str, Tensor]) -> ConditionBus:
        """Attach this step's tensors without changing the original bus or overwriting existing entries."""
        if not extras:
            return self
        overlap = self.extras.keys() & extras.keys()
        if overlap:
            raise ValueError(f"Duplicate condition extras: {sorted(overlap)}")
        return replace(self, extras={**self.extras, **extras})

    def add(self, condition: Condition) -> None:
        """Register one condition.

        Args:
            condition: The condition to register.

        Raises:
            ValueError: If the name is already registered. Overwriting by
                name would be silent data loss, so one name has one source.
        """
        if condition.name in self.conditions:
            raise ValueError(
                f"ConditionBus already has condition {condition.name!r}; "
                "same-name conditions must not overwrite (one name, one "
                "source)"
            )
        self.conditions[condition.name] = condition

    def for_stream(self, stream: str) -> dict[str, Condition]:
        """Collect every condition injected into one stream.

        Args:
            stream: Stream name.

        Returns:
            Name to condition mapping, empty when none apply. An empty dict
            is the normal case for a monolithic model with no conditions: the
            stream module's "iterate over my conditions" loop is then an
            empty loop and needs no branch.
        """
        return {name: cond for name, cond in self.conditions.items()
                if cond.goes_to(stream)}

    def of_kind(self, stream: str, kind: InjectionKind) -> dict[str, Condition]:
        """Filter one stream's conditions by injection mechanism.

        Args:
            stream: Stream name.
            kind: Injection mechanism to keep.

        Returns:
            Name to condition mapping. Each of the stream module's injection
            steps reads only its own kind.
        """
        return {name: cond for name, cond in self.for_stream(stream).items()
                if cond.kind is kind}

    def declared_names(self) -> frozenset[str]:
        """Return the set of registered condition names.

        Returns:
            Names, used by validator V7 to reconcile against each stream's
            ``cross_kv_slots``.
        """
        return frozenset(self.conditions)

    def require(self, name: str) -> Condition:
        """Fetch a condition by name.

        Args:
            name: Condition name.

        Returns:
            The registered condition.

        Raises:
            KeyError: If absent; the message lists every registered name.
        """
        try:
            return self.conditions[name]
        except KeyError:
            raise KeyError(
                f"ConditionBus has no condition {name!r}; "
                f"registered: {sorted(self.conditions)}"
            ) from None

    def __len__(self) -> int:
        """Return the number of registered conditions."""
        return len(self.conditions)

    def __iter__(self) -> Iterator[Condition]:
        """Iterate over the registered conditions in insertion order."""
        return iter(self.conditions.values())


ConditionValueMask = Callable[[Mapping[str, Any], Tensor], Tensor | None]
"""``fn(sample, raw) -> bool validity mask | None`` for a raw condition input."""


@dataclass(frozen=True)
class FeaturePadMask:
    """Validity of the feature columns of a raw ``[B, D]`` or ``[B, T, D]`` input.

    ``pad_key`` holds a bool ``[D]``, ``[1, D]`` or ``[B, D]`` mask that is
    True on padded columns. It is shared by every step of a sequence input.
    """

    pad_key: str

    def __call__(self, sample: Mapping[str, Any], raw: Tensor) -> Tensor | None:
        pad = sample.get(self.pad_key)
        if pad is None:
            return None
        if pad.ndim == 1:
            pad = pad.unsqueeze(0)
        if pad.ndim == 2 and pad.shape[0] == 1:
            pad = pad.expand(raw.shape[0], -1)
        if pad.shape != raw.shape[:1] + raw.shape[-1:]:
            raise ValueError(f"{self.pad_key} must match the condition input width and batch")
        pad = pad.to(device=raw.device, dtype=torch.bool)
        if raw.ndim == 3:
            pad = pad.unsqueeze(1)
        return ~pad


@dataclass(frozen=True)
class ConditionSpec:
    """Declaration of one condition, resolved at construction time.

    During ``forward`` it produces a ``Condition``. Per spec_config §3.5,
    ``enabled`` and ``dropout_prob`` are [YAML]-overridable because they get
    swept while tuning; the remaining fields are topology.

    Attributes:
        name: Condition name, and the bus key.
        kind: Injection mechanism.
        targets: Target stream names. Topology, not YAML-visible.
        width: Last-axis width of this condition's value. It is the only
            input the consumer side has for building weights:
            CROSS_ATTENTION means the input width of the target stream's
            ``text_embedding`` Linear (4096 for VPP2); CHANNEL_CONCAT means
            the channel count appended to the channel axis (4 for the VPP2
            mask and 16 for the conditioning-frame latent, which added to
            ``geometry.latent_channels`` gives the patchify ``in_dim=36``);
            APPEND_TO_SLOT must equal the host slot's width because both go
            through the same projector. None means this condition enters no
            weight shape, as for ADD_TO_MODULATION which is a plain add.
            Topology and shape, not YAML-visible.
        encoder: Spec of the **trainable** projection producing the value,
            built inside ``WorldModel`` and owning the third parameter
            namespace (``model.condition_encoders``). None means the batch
            supplies the value directly. Do not confuse it with
            ``source_encoder`` below: this one is trained and lives in the
            core, that one is frozen and lives in the shell.
        source_encoder: Spec of the **frozen** tower that fills
            ``source_key`` -- the Wan CLIP image encoder for ``clip_image``.
            None means the batch already holds the raw input. It is declared
            next to the key it feeds so that the two cannot be mismatched,
            and it stays a ``Spec`` rather than a built module because the
            spec layer must remain allocation free: the shell builds it,
            injecting the weight path its own config carries. The two
            encoders compose when both are present:
            ``value = encoder(source_encoder(raw))``.
        source_encoder_stream: Reuse this stream's frozen encoder for the
            condition's pixels. Mutually exclusive with ``source_encoder``.
        source_cache: Cache feeding ``source_key`` and ``mask_key``. The
            shell validates it and fills the cache misses with this
            condition's rank-local ``source_encoder``, which may be None
            while every row is a hit.
        source_key: Batch key holding the raw input. It always names the raw
            source regardless of ``encoder``: when ``encoder`` is not None,
            ``value = encoder(batch[source_key])``.
        source_width: [YAML] Last-axis width of the raw input in the batch,
            i.e. the input width of ``encoder``. Meaningful only when an
            encoder is present, and it is a different number from ``width``:
            VPP2 proprio is 8 (libero) or 16 (robodojo) and only becomes the
            text slot's 4096 after encoding. It changes with the dataset,
            which is why this one field is configurable.
        append_to: APPEND_TO_SLOT only: which slot to append to. The slot
            name is the host's ``ConditionSpec.name``.
        mask_key: Optional batch key carrying a ``[B, Lc]`` boolean validity
            mask for cross-attention keys. Omitted when absent from the batch.
        enabled: [YAML] Set False to switch this condition off.
        dropout_prob: [YAML] Condition dropout probability used for CFG.
        require_mask: Require the declared key mask in each batch.
        token_capacity: Pad or trim masked token sequences to this length without dropping valid tokens.
        value_mask: Optional ``fn(sample, raw) -> bool mask | None`` for a
            batch-supplied raw input. The shell zeroes the elements where the
            mask is False before any step selection or encoder runs. None from
            the hook means every element is valid.
    """

    name: str
    kind: InjectionKind
    targets: tuple[str, ...]
    width: int | None = None
    encoder: Spec | None = None
    source_encoder: Spec | None = None
    source_key: str | None = None
    source_width: int | None = None
    append_to: str | None = None
    mask_key: str | None = None
    enabled: bool = True
    dropout_prob: float = 0.0
    require_mask: bool = False
    source_encoder_stream: str | None = None
    source_cache: SourceCache | None = None
    token_capacity: int | None = None
    value_mask: ConditionValueMask | None = None
    source: BatchSource | None = None

    def __post_init__(self) -> None:
        if self.token_capacity is not None and (
                type(self.token_capacity) is not int or self.token_capacity <= 0
                or not self.require_mask or self.width is None):
            raise ValueError("A fixed token_capacity needs a positive length, width and require_mask=True")
        if self.source_cache is not None:
            if self.source_encoder_stream is not None:
                raise ValueError(f"ConditionSpec({self.name!r}): a source cache cannot share a stream encoder")
            if self.source_key is None or self.mask_key is None or self.width is None:
                raise ValueError(
                    f"ConditionSpec({self.name!r}): a source cache requires source_key, mask_key and width")
        if self.source_encoder_stream is not None and self.source_encoder is not None:
            raise ValueError(
                f"ConditionSpec({self.name!r}): source_encoder_stream and source_encoder are mutually exclusive"
            )
        if not self.targets:
            raise ValueError(
                f"ConditionSpec({self.name!r}).targets must not be empty"
            )
        for field_name in ("width", "source_width"):
            value = getattr(self, field_name)
            if value is not None and value <= 0:
                raise ValueError(
                    f"ConditionSpec({self.name!r}).{field_name} must be "
                    f"positive or None, got {value}"
                )
        if self.kind is InjectionKind.CHANNEL_CONCAT and self.width is None:
            raise ValueError(
                f"ConditionSpec({self.name!r}): kind=CHANNEL_CONCAT requires "
                "width, the addend to the patchify in_channels; without it "
                "the stream's entry convolution cannot be built"
            )
        if (self.append_to is not None) \
                is not (self.kind is InjectionKind.APPEND_TO_SLOT):
            raise ValueError(
                f"ConditionSpec({self.name!r}): append_to and "
                "kind=APPEND_TO_SLOT must be set together or not at all, got "
                f"append_to={self.append_to!r}, kind={self.kind.value!r}"
            )
        if self.append_to == self.name:
            raise ValueError(
                f"ConditionSpec({self.name!r}).append_to points at itself"
            )
        if self.kind is InjectionKind.APPEND_TO_SLOT and self.width is None:
            raise ValueError(
                f"ConditionSpec({self.name!r}): kind=APPEND_TO_SLOT requires "
                "width; it must equal the host slot's width because both go "
                "through the same condition projector, and V7 reconciles on "
                "it"
            )
        if self.source_width is not None and self.encoder is None:
            raise ValueError(
                f"ConditionSpec({self.name!r}).source_width="
                f"{self.source_width} is only meaningful with an encoder; "
                "without one the raw input IS the value, so width is the "
                "only number"
            )
        if len(set(self.targets)) != len(self.targets):
            raise ValueError(
                f"ConditionSpec({self.name!r}).targets has duplicates: "
                f"{self.targets}"
            )
        if self.encoder is None and self.source_key is None:
            raise ValueError(
                f"ConditionSpec({self.name!r}): encoder and source_key must "
                "not both be None, otherwise this condition's value has "
                "nowhere to come from"
            )
        if not 0.0 <= self.dropout_prob < 1.0:
            raise ValueError(
                f"ConditionSpec({self.name!r}).dropout_prob must be in "
                f"[0, 1), got {self.dropout_prob}"
            )
        if self.mask_key == "":
            raise ValueError(
                f"ConditionSpec({self.name!r}).mask_key must be non-empty or None"
            )
        if self.require_mask and self.mask_key is None:
            raise ValueError(
                f"ConditionSpec({self.name!r}): require_mask=True requires mask_key"
            )

    def materialize(self, value: Tensor,
                    key_valid: Tensor | None = None) -> Condition:
        """Wrap an already computed tensor into a ``Condition``.

        This is the only path from declaration to instance.

        Args:
            value: The condition tensor for this forward pass.
            key_valid: Optional ``[B, Lc]`` bool key padding mask, True where
                the token is real. Only meaningful for the two
                cross-attention kinds; None keeps the attention maskless.

        Returns:
            A ``Condition`` carrying this spec's name, kind and targets.
        """
        if self.require_mask and key_valid is None:
            raise ValueError(
                f"ConditionSpec({self.name!r}) sets require_mask=True and requires a non-None key_valid mask"
            )
        return Condition(name=self.name, kind=self.kind, value=value,
                         targets=frozenset(self.targets),
                         key_valid=key_valid)


def materialize_conditions(specs: Sequence[ConditionSpec],
                           batch: Mapping[str, Any], *,
                           training: bool,
                           encoders: Mapping[str, nn.Module] | None = None
                           ) -> ConditionBus:
    """Materialize each ``ConditionSpec`` into a ``Condition`` on one bus.

    An entry with ``enabled=False`` is **skipped entirely** rather than
    materialized as a zero tensor: a disabled condition must not occupy a name
    on the bus, otherwise V7's reconciliation of "names on the bus" against
    "each stream's cross_kv_slots" would count it.

    ``encoders`` is ``WorldModel.condition_encoders``, keyed by condition name.
    A condition with an ``encoder`` goes through
    ``value = encoders[name](batch[source_key])``; one without takes
    ``value = batch[source_key]`` directly. Encoders are **not built here**:
    they hold parameters, so they must sit in ``WorldModel``'s submodule tree
    to be visible to the optimizer and the checkpoint.

    One path has no landing spot yet and raises on being hit rather than
    quietly producing an empty value: ``dropout_prob > 0`` while ``training``.
    CFG dropout can either zero the condition or swap in a learnable null
    vector, and the two implementations have different weight shapes, so the
    choice has to be made first.

    Args:
        specs: Condition declarations to materialize.
        batch: Raw batch; ``source_key`` is looked up here.
        training: Whether the model is in training mode (gates CFG dropout).
        encoders: Condition name to encoder module, usually
            ``WorldModel.condition_encoders``.

    Returns:
        A ``ConditionBus`` holding one entry per enabled condition.

    Raises:
        NotImplementedError: If CFG dropout would apply.
        ValueError: If a condition has no ``source_key``.
        KeyError: If ``batch`` or ``encoders`` lacks a required entry.
    """
    bus = ConditionBus()
    for spec in specs:
        if not spec.enabled:
            continue
        if training and spec.dropout_prob > 0.0:
            raise NotImplementedError(
                f"condition {spec.name!r} has dropout_prob="
                f"{spec.dropout_prob}; the semantics of CFG condition "
                "dropout (zero it out vs swap in a learnable null vector) "
                "are still undecided"
            )
        if spec.source_key is None:
            raise ValueError(
                f"condition {spec.name!r} has no source_key, so value has "
                "nowhere to come from. With an encoder, source_key is the "
                "source of the **encoder's input** and is not optional "
                "(see the ConditionSpec.source_key comment)"
            )
        if spec.source_key not in batch:
            raise KeyError(
                f"condition {spec.name!r} reads its raw input from "
                f"batch[{spec.source_key!r}], but batch only has "
                f"{sorted(batch)}"
            )
        value = batch[spec.source_key]
        if spec.encoder is not None:
            available = encoders or {}
            if spec.name not in available:
                raise KeyError(
                    f"condition {spec.name!r} declares an encoder, but "
                    f"encoders does not hold it; present: "
                    f"{sorted(available)}. Encoders are built into "
                    "condition_encoders by step 1 of WorldModel.__init__"
                )
            value = available[spec.name](value)
        mask: Tensor | None = None
        if spec.mask_key is not None:
            raw_mask = batch.get(spec.mask_key)
            if raw_mask is None:
                if spec.require_mask:
                    raise ValueError(f"{spec.mask_key} is required with {spec.source_key}")
            else:
                mask = raw_mask.to(device=value.device, dtype=torch.bool)
        if spec.token_capacity is not None:
            if value.ndim != 3 or value.shape[-1] != spec.width:
                raise ValueError(f"Expected {spec.source_key} [B, L, {spec.width}]")
            if raw_mask.dtype != torch.bool or mask.shape != value.shape[:2]:
                raise ValueError(f"{spec.mask_key} must be a matching boolean mask")
            length = spec.token_capacity
            require_all(mask.any(dim=1).all() & ~mask[:, length:].any(),
                        f"Condition {spec.name!r} needs a valid token per sample and all valid tokens within "
                        f"token_capacity={length}")
            pad = length - value.shape[1]
            if pad < 0:
                value, mask = value[:, :length], mask[:, :length]
            elif pad:
                value = torch.nn.functional.pad(value, (0, 0, 0, pad))
                mask = torch.nn.functional.pad(mask, (0, pad))
        bus.add(spec.materialize(value, key_valid=mask))
    return bus
