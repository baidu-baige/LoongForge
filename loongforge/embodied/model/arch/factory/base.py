# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""What **every** arch model shares, and nothing a single family shares.

Three things live here, shared by construction rather than by convention:

* ``remap_state_dict`` and the ``dual_stream_wan`` rule tables. All three
  family members save through ``{"mot": <mot>.state_dict()}``, so the source
  namespace is ``mixtures.<stream>.`` for every one of them and only the extra
  branches (VPP2's CLIP, InternW0-Delta's future-delta head) differ.
* ``ArchModelConfig``, which holds the six spec sections ``build_world_model``
  reads plus the runtime fields that are not part of the spec at all. It
  carries **no weight path**: where the frozen towers come from depends on
  which towers a family has, so that field belongs to the family config.
* ``ArchModelBase``, the abstract shell. It owns what is true of any arch
  model -- spec construction, the engine-capability check, dtype resolution
  and the remapped warm start -- and leaves the batch path abstract, because
  "pixels in" is a statement about one family and not about the architecture.

The shell talks to its core only through ``ArchCore``; ``WorldModel`` is the
default ``core_cls``, and a VLA family may bind another core class.

The per-family layer lives in ``factory/families/``. A family base declares
how its core is built (``core_options``, e.g. the engine), which frozen towers
it has (``tower_sources``), and implements ``encode_batch`` / ``forward``; a
model package under ``factory/<model_name>/`` then adds only its registry
key, its ``config_cls``, its ``transfer`` table and class-attribute
declarations such as ``tower_config_fields``.

Three families are planned, one of which exists:

* ``families/dual_stream_wan.py`` -- video + action streams over joint
  attention, with a frozen Wan VAE and CLIP encoder in the shell. Holds
  ``vpp2`` and ``internw0_delta``.
* **VLM-as-a-stream** (unbuilt). The VLM is a stream *inside* the core, so its
  weights live in ``core.blocks.vlm.*``, it is trained with the rest, and the
  shell's ``encode_batch`` produces image and text tokens rather than latents.
  ``pi05`` is this shape (spec_config §5.4).
* **VLM-as-a-tower** (unbuilt). The VLM is *outside* the core and frozen; the
  core holds the action stream alone and the VLM's output arrives through a
  condition slot (``pretrained: {vlm: ...}`` plus a ``CROSS_KV`` condition,
  spec_config §5.6: ``groot_n1_6``, ``xvla``). Mechanically it is one more
  ``tower_sources`` entry reading that condition's ``source_encoder``, not a
  new concept.

The two VLA families are described here rather than stubbed as empty modules:
the boundary that matters is whether the VLM's parameters are inside the core,
because that single answer decides the state-dict namespace, whether the
optimizer sees those parameters, and which of ``encode_batch`` / a condition
``source_encoder`` carries the modality. An empty file would not record it.
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import (Any, Callable, Dict, Mapping, Optional, Protocol,
                    Sequence, Tuple, Union)

import torch
from torch import Tensor, nn

from loongforge.embodied.distributed.context import DistributedContext, bound_rank_device

from ..builder import WorldModel
from ..spec.core import Spec, build
from ..spec.world import WorldModelSpec, build_world_model_spec

logger = logging.getLogger(__name__)

__all__ = ["ArchCore", "ArchModelBase", "ArchModelConfig", "CATCH_ALL",
           "DUAL_STREAM_WAN_RENAME_RULES", "HEAD_RULES",
           "PROPRIO_PAYLOAD_KEY", "RenameRules", "TEXT_RULES", "TowerSource",
           "attach_proprio", "remap_state_dict", "resolve_dtype"]


RenameRules = Tuple[Tuple[str, str], ...]


def remap_state_dict(state_dict: Mapping[str, Any], rules: RenameRules, *,
                     drop: Iterable[str] = ()) -> Dict[str, Any]:
    """Rename keys by an **ordered** rule table; the first match wins.

    Why an ordered regex table instead of one dict of all keys: the legacy
    VPP2 checkpoint holds 2312 tensors (1298 video + 1014 action, with
    ``num_layers=40``), so a key-by-key table would be longer than the model
    and would be entirely wrong for a different layer count. The rule table's
    size is independent of the layer count.

    Three situations deliberately raise instead of being skipped:
      1. a key matches no rule -- skipping it shows up later as a strict-load
         "missing" error, and by then you cannot tell "the rules did not cover
         it" from "the checkpoint never had it";
      2. two source keys map to the same target key -- the later write would
         silently overwrite the earlier one;
      3. ``drop`` names a prefix that does not exist -- that drop entry is
         stale.

    ``drop`` is a **declared** discard (weights the legacy model has and the
    new architecture does not, for example ``video_kv_projections``, which is
    only built when ``use_video_tokens=True``). It is kept separate from "no
    rule matched" on purpose: the first is a decision, the second is an
    oversight.

    Args:
        state_dict: Source mapping of legacy key to tensor.
        rules: Ordered ``(pattern, replacement)`` pairs applied with
            ``re.subn(..., count=1)``.
        drop: Key prefixes to discard, each of which must match something.

    Returns:
        A new dict keyed by the new architecture's names.

    Raises:
        ValueError: On a mapping collision or a stale ``drop`` prefix.
        KeyError: If any key matches no rule.
    """
    dropped: set[str] = set()
    out: Dict[str, Any] = {}
    sources: Dict[str, str] = {}
    unmatched: list[str] = []
    prefixes = tuple(drop)
    for key, value in state_dict.items():
        hit = next((prefix for prefix in prefixes
                    if key.startswith(prefix)), None)
        if hit is not None:
            dropped.add(hit)
            continue
        for pattern, replacement in rules:
            new_key, count = re.subn(pattern, replacement, key, count=1)
            if count:
                if new_key in out:
                    raise ValueError(
                        f"remap collision: {key!r} and {sources[new_key]!r} "
                        f"both map to {new_key!r}. The later write would "
                        f"silently overwrite the earlier one"
                    )
                out[new_key] = value
                sources[new_key] = key
                break
        else:
            unmatched.append(key)
    if unmatched:
        raise KeyError(
            f"{len(unmatched)} keys match no rule, first 5: "
            f"{unmatched[:5]}. Skipping them turns into a strict-load "
            "missing error, and by then you cannot tell a rule gap from a "
            "key the ckpt never had"
        )
    stale = sorted(set(prefixes) - dropped)
    if stale:
        raise ValueError(
            f"drop prefixes {stale} matched no key in this ckpt; "
            "a stale drop silently discards real weights on the next ckpt"
        )
    return out

# ---- the dual_stream_wan rename family ----

# The source namespace is ``mixtures.<stream>.`` for all three family members:
# saving goes through ``{"mot": <mot>.state_dict()}`` (``vpp2.py:1799``,
# ``fastwam/mot/fastwam.py:1169``,
# ``InternW0-Delta wam/training/checkpoint.py:11``), and every ``MoT`` has
# exactly one submodule, ``self.mixtures = nn.ModuleDict`` (``mot.py:28``,
# ``fastwam/mot/model.py:74``, ``mixture_of_transformers.py:90``), keyed
# ``"video"`` / ``"action"``.
# Inside ``VPP2``, ``video_expert`` / ``mot`` / ``dit`` are **three
# registrations of the same objects** (``vpp2.py:104-107``), so one tensor has
# three keys in ``VPP2.state_dict()`` -- we match the prefix that is on disk,
# not the in-memory aliases.
#
# One fact runs through the whole table: weights live in exactly three
# namespaces (``mot_spec_dataflow.svg``) -- L2's ``blocks.<stream>.*`` and
# ``condition_encoders.<condition>.*``, plus L4's ``heads.<head>.*``. So the
# legacy habit of growing the head inside the expert (``WanVideoDiT.head``) is
# a **cross-layer move** here, not a prefix rename: it is the only class of
# rule in this table that changes the tree shape, which is why it comes first.
HEAD_RULES: RenameRules = (
    # Cross-layer move: legacy grows the output head inside the expert
    # (``WanVideoDiT.head`` / ``ActionDiT.head``), while in the new
    # architecture the head is a standalone L4 object.
    # Must precede the catch-all, or it would be treated as an in-stream
    # parameter.
    # The video head's inner Linear is also named head, so the source key
    # literally reads ``head.head.weight``.
    (r"^mixtures\.video\.head\.head\.", "heads.video_flow.head."),
    (r"^mixtures\.video\.head\.modulation$", "heads.video_flow.modulation"),
    # The action head is a bare ``nn.Linear`` (``action_dit.py:150``,
    # ``fastwam/action/dit.py:132``, ``InternW0-Delta action_dit.py:128``), so
    # it has no modulation and no inner head. The ``ActionHead`` sitting next
    # to it in all three repos is dead code.
    (r"^mixtures\.action\.head\.", "heads.action_flow.head."),
)

TEXT_RULES: RenameRules = (
    # Condition projectors are filed by **slot name**: legacy gave each
    # condition its own name (``img_emb`` / ``text_embedding``), while the new
    # architecture unifies them under ``context_embedding.<slot>``, where the
    # slot is ``ConditionSpec.name``.
    (r"^mixtures\.(video|action)\.text_embedding\.",
     r"blocks.\1.context_embedding.text."),
    # The cross-attention KV side is grouped by slot name too.
    (r"^mixtures\.(video|action)\.blocks\.(\d+)\.cross_attn\.(k|v|norm_k)\.",
     r"blocks.\1.blocks.\2.cross_attn.kv.text.\3."),
)

CATCH_ALL: RenameRules = (
    # Everything else only swaps the top-level prefix: the submodule names
    # ``self_attn.{q,k,v,o,norm_q,norm_k}`` / ``norm3`` / ``ffn.{0,2}`` /
    # ``modulation`` / ``time_embedding.{0,2}`` / ``time_projection.1`` /
    # ``patch_embedding`` / ``action_encoder`` are **deliberately** kept
    # byte-identical to legacy in the L2 implementation, so this single rule
    # covers the vast majority of the tensors.
    (r"^mixtures\.(video|action)\.", r"blocks.\1."),
)

DUAL_STREAM_WAN_RENAME_RULES: RenameRules = (
    HEAD_RULES + TEXT_RULES + CATCH_ALL)
"""The rules every member of the ``dual_stream_wan`` family shares.

This is the **whole** table for fastwam: its video expert asserts
``has_image_input is False`` and ``require_clip_embedding is False``
(``fastwam/wan/dit.py:567-568``), so there is no CLIP branch to rename, and
its cross-attention KV is the plain ``k`` / ``v`` / ``norm_k``. The
``img_emb`` / ``k_img`` names exist in that repo only inside the Diffusers
importer (``fastwam/utils/state_dict.py:89-118``) and never reach a saved
checkpoint. VPP2 and InternW0-Delta each prepend their own rules.
"""

PROPRIO_PAYLOAD_KEY = "proprio_encoder"
"""The proprio encoder's key in legacy ckpts, **a sibling of** ``"mot"``.

Written at ``vpp2.py:1800-1801``, read at ``:1841-1842``; the same sibling
appears in fastwam (``mot/fastwam.py:1174``) and in InternW0-Delta
(``wam/training/checkpoint.py:15-16``). It is not inside the ``mot`` subtree
because the legacy ``nn.Linear`` hangs off the top-level model rather than off
any single expert -- its output is concatenated into the context shared by
both streams, so assigning it to either stream would be wrong.

The new architecture states this plainly as the third parameter namespace,
``condition_encoders.<condition>.*``, so this top-level key lands exactly on
``condition_encoders.proprio.{weight,bias}`` (``TokenEncoder`` subclasses
``nn.Linear`` instead of wrapping one precisely so those two keys match
literally).
"""


def attach_proprio(
    out: Dict[str, Any],
    payload: Mapping[str, Any],
    *,
    payload_key: str = PROPRIO_PAYLOAD_KEY,
    condition: str = "proprio",
    fold_type_embedding: bool = True,
) -> None:
    """Move a sibling proprio encoder payload into ``condition_encoders.<condition>``.

    FastWAM and VPP2 use a plain linear encoder and fold any source
    ``type_embedding`` into ``bias`` (``fold_type_embedding=True``). Recipes
    using ``TypedTokenEncoder`` pass ``fold_type_embedding=False`` to keep
    ``bias`` and ``type_embedding`` separate.

    Args:
        out: Remapped state dict, modified in place.
        payload: The full checkpoint; a bare ``mot`` subtree carries no
            proprio encoder and leaves ``out`` untouched.
        payload_key: Top-level payload key holding the encoder state dict.
        condition: Target condition name under ``condition_encoders``.
        fold_type_embedding: Fold ``type_embedding`` into ``bias`` when present.
    """
    encoder = payload.get(payload_key)
    if encoder is None:
        return
    extra = encoder.get("type_embedding") if fold_type_embedding else None
    for name, value in encoder.items():
        if fold_type_embedding and name == "type_embedding":
            continue
        if fold_type_embedding and name == "bias" and extra is not None:
            value = value + extra
        out[f"condition_encoders.{condition}.{name}"] = value

# ---- the shared ``model:`` section ----
#
# Two rules the spec sections exist to enforce:
#
# * No YAML line names a model or a topology. ``--model-name`` selects the
#   schema row, the schema row selects the subclass, and the subclass default
#   fills ``model_type``. Stream count, visibility, condition table and loss
#   terms are Python code in the provider.
# * Every number has one source. ``action_horizon`` and the text width are
#   read back off the built spec rather than restated here, because the data
#   pipeline needs them and a second copy in YAML would drift from the first.


@dataclass(frozen=True)
class ArchModelConfig(ABC):
    """Shared ``model:`` section for every arch provider.

    Attributes:
        model_type: Provider registry key. Set by each subclass's default; a
            YAML file never writes it.
        geometry: Overrides for ``GeometrySpec`` fields. Reaches the provider as
            a keyword argument, because visibility and the flow heads are
            derived from the geometry.
        streams: ``{stream: {scalar: value}}``, flattened to
            ``<stream>_<scalar>`` provider arguments (widths, layer counts).
        diffusion: ``{stream: {knob: value}}``, passed to the provider as
            ``diffusion=`` and resolved over its defaults before it builds the
            stream's objects (``resolve_diffusion``), e.g. the shift of
            ``UniformShift``. A stream with no knob (vpp2's constant video
            timestep) takes no entry.
        heads: ``{head: {weight|warmup_steps|enabled}}``, applied to the loss
            term that consumes the head after the provider has run.
        attention_backend: Backend name, or ``None`` to keep the provider's
            choice. Which names are accepted is answered by the family's
            engine (``WorldModel.from_spec``), not by a list here.
        attention_block_size: Block size for ``flex``, which is the only backend
            that takes one.
        tokenizer_max_len: Length of the cached text embeddings, i.e. the token
            count of the ``text`` cross-attention slot.
        dtype: Parameter dtype for the built model.
    """

    model_type: str = ""

    geometry: Dict[str, Any] = field(default_factory=dict)
    streams: Dict[str, Any] = field(default_factory=dict)
    diffusion: Dict[str, Any] = field(default_factory=dict)
    heads: Dict[str, Any] = field(default_factory=dict)
    attention_backend: Optional[str] = None
    attention_block_size: Optional[int] = None

    tokenizer_max_len: int = 128
    dtype: str = "bfloat16"

    @abstractmethod
    def provider_kwargs(self) -> Dict[str, Any]:
        """The per-model provider arguments, listed by each model config.

        Which fields are provider arguments is written out per model rather
        than derived from where a field sits in the class hierarchy: a model
        config also carries runtime and checkpoint fields (vpp2's fast path and
        split warm-start files) that no provider signature accepts, and a
        ``None`` may need to reach the provider (fastwam's ``proprio_dim``).

        Returns:
            Keyword arguments for the model's registered provider.
        """

    def build_spec(self) -> WorldModelSpec:
        """Build the ``WorldModelSpec`` this config describes.

        Not cached: the config is frozen, the spec is a tree of frozen
        dataclasses, and building it is pure dataclass construction. Callers who
        need the spec more than once hold on to the result.
        """
        # Registration is an import side effect: each factory model package
        # imports its own ``spec.py`` on initialization, which runs the
        # ``@register_provider`` decorators. Importing the model packages inside
        # the one function that needs a populated registry keeps the import
        # cycle out (a model package imports ``families`` -> ``base``) while
        # guaranteeing the lookup never sees an empty table.
        from . import fastwam, internw0_delta, lingbot_va, vpp2  # noqa: F401

        return build_world_model_spec(self)

    @property
    def action_horizon(self) -> int:
        """Action chunk length, read back off the spec for the data pipeline.

        The dataset needs this number to slice action windows. Declaring it as a
        field here as well as in ``geometry:`` would let the two disagree, and
        the symptom would be a shape error far from either declaration.
        """
        return self.build_spec().geometry.action_horizon

    @property
    def video_dit_config(self) -> Dict[str, Any]:
        """Compatibility view for the collator's ``video_dit_config["text_dim"]``.

        The text slot's width lives in the condition table, which is the only
        place that decides how wide the cached text embeddings must be. This
        property exposes it under the key the existing FastWAM collator reads so
        that the collator can be reused unchanged.
        """
        return {"text_dim": self.build_spec().condition("text").width}

# ---- dtype resolution ----

_DTYPES: Dict[str, torch.dtype] = {
    "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
    "fp16": torch.float16, "float16": torch.float16, "half": torch.float16,
    "fp32": torch.float32, "float32": torch.float32, "full": torch.float32,
}


def resolve_dtype(name: str) -> torch.dtype:
    """Map a config dtype string to a ``torch.dtype``.

    Args:
        name: Value of ``ArchModelConfig.dtype``.

    Returns:
        The matching torch dtype.

    Raises:
        ValueError: The alias is not one of the recognised spellings.
    """
    try:
        return _DTYPES[name.lower()]
    except KeyError:
        raise ValueError(
            f"unsupported arch dtype {name!r}; expected one of "
            f"{sorted(_DTYPES)}") from None


class TransferFn(Protocol):
    """Checkpoint rename table mapping upstream payloads into ``WorldModel.state_dict``."""

    def __call__(
        self,
        payload: Mapping[str, Any],
        *,
        target_spec: Optional[WorldModelSpec] = None,
    ) -> Dict[str, Any]: ...


class ArchCore(Protocol):
    """What the shell needs from its core, and nothing more.

    ``WorldModel`` is the default implementation. A VLA family whose core is,
    for example, a VLM backbone plus an action expert implements these four
    members and needs no stream engine or token layout.
    """

    spec: Any

    @classmethod
    def from_spec(cls, spec: Any, **options: Any) -> "ArchCore":
        """Build the core; ``options`` come from the shell's ``core_options``."""

    def frozen_module_paths(self) -> Tuple[str, ...]:
        """Submodule paths the shell freezes and keeps in ``eval``."""

    def __call__(self, batch: Mapping[str, Any]
                 ) -> Tuple[Tensor, Dict[str, Any]]:
        """One training step on an encoded batch: ``(loss, metrics)``."""


ConfigFields = Union[str, Tuple[str, ...]]
"""One config field, or fallback fields read in order."""


def _config_value(config: ArchModelConfig, fields: ConfigFields, what: str) -> Any:
    """Read ``fields`` off ``config``; a tuple yields its first non-empty value or ``""``."""
    names = (fields,) if isinstance(fields, str) else fields
    values = []
    for field_name in names:
        try:
            values.append(getattr(config, field_name))
        except AttributeError as error:
            raise ValueError(
                f"{what} references config field {field_name!r}, missing from {type(config).__name__}"
            ) from error
    if isinstance(fields, str):
        return values[0]
    return next((value for value in values if value), "")


@dataclass(frozen=True)
class TowerSource:
    """Where one frozen tower is declared in the spec.

    Exactly one of ``stream`` / ``condition`` names the spec entry whose
    ``source_encoder`` builds the tower; ``path_field`` names the config field
    holding its weights, or is ``None`` when the model declares its options
    in ``ArchModelBase.tower_config_fields``. A non-``required`` tower is ``None`` when the entry
    is absent, disabled, or declares no ``source_encoder``. A rank-local
    encoder belongs to preprocessing and stays outside the sharded parameter
    tree and checkpoints. It receives the rank's device and model dtype at
    construction. All enabled towers are built before the first batch.
    """

    stream: Optional[str] = None
    condition: Optional[str] = None
    required: bool = True
    path_field: Optional[str] = "model_id"
    rank_local: bool = False

    def __post_init__(self) -> None:
        if self.rank_local and self.path_field is not None:
            raise ValueError("rank_local towers must declare path_field=None and take their options "
                             "from tower_config_fields")
        if (self.stream is None) == (self.condition is None):
            raise ValueError(
                "TowerSource names exactly one of stream= or condition=")

    @property
    def where(self) -> str:
        """Human-readable name of the spec entry, for error messages."""
        return (f"stream {self.stream!r}" if self.stream is not None
                else f"condition {self.condition!r}")

    def declared_in(self, spec: WorldModelSpec) -> Optional[Spec]:
        """The ``source_encoder`` this tower reads, or ``None``."""
        if self.stream is not None:
            entry = next((s for s in spec.streams if s.name == self.stream),
                         None)
        else:
            entry = next((c for c in spec.conditions
                          if c.name == self.condition and c.enabled), None)
        return None if entry is None else entry.source_encoder


class ArchModelBase(nn.Module, ABC):
    """Abstract trainer-facing wrapper around one core (``ArchCore``).

    The core is pure assembly: it takes an encoded batch (latents, for
    ``WorldModel``) and returns ``(loss, metrics)``. The trainer hands the model whatever its data pipeline
    produces -- pixels for a video family, image and text tokens for a VLM
    family. Translating one into the other is the shell's job, and it is the
    part this class leaves **abstract**: ``encode_batch`` and ``forward`` are
    the two methods a family must write, and there is no ``if is_vla`` branch
    anywhere below.

    What is concrete here is what holds for any arch model: the config type
    check, spec construction, assembling the core through
    ``core_cls.from_spec``, building and pinning the frozen towers, freezing,
    dtype resolution, and the remapped warm start.

    Attributes:
        core_cls: The ``ArchCore`` implementation; ``WorldModel`` by default.
        core_options: Keyword arguments for ``core_cls.from_spec``, declared
            by the family base. For ``WorldModel`` this carries
            ``engine_cls``: a class attribute, not a config field, because the
            engine *is* the topology. The backend **kernel** stays a YAML knob
            (``attention_backend``), because that one does not change what is
            computed.
        tower_sources: ``tower name -> TowerSource``. ``build_towers`` builds the
            frozen encoders declared by the spec.
        config_cls: The ``ArchModelConfig`` subclass this model is built from.
            ``from_pretrained`` rejects anything else, so a YAML row bound to
            the wrong schema fails at construction instead of at the first
            missing provider argument.
        transfer: The checkpoint rename table for this model, from the same
            package's ``transfer.py``. ``None`` means no table exists yet, and
            ``load_pretrained`` then raises rather than loading nothing --
            which would look like "trained from scratch with a warm start".
        config: The typed config the model was built from.
        core: The assembled core. Every trainable parameter lives here or in
            nothing at all; any tower a family adds is frozen.
    """

    core_cls: type = WorldModel
    core_options: Mapping[str, Any] = {}
    tower_sources: Mapping[str, TowerSource] = {}
    tower_dtypes: Optional[Mapping[str, torch.dtype]] = None
    """Per-tower dtype to pin, or ``None`` to let the model-wide cast decide.

    A tower whose dtype is pinned is excluded from that cast rather than cast
    and cast back: rounding FP32 VAE weights through BF16 and widening them
    again is lossy, and the loss is invisible because the dtype afterwards
    looks right. Pinned towers are also frozen and kept in ``eval``.
    """
    config_cls: type = ArchModelConfig
    transfer: Optional[TransferFn] = None
    """Checkpoint rename table ``fn(payload, *, target_spec=None, drop=()) -> state_dict``."""
    frozen_streams: Optional[Sequence[str]] = None
    active_streams: Optional[Sequence[str]] = None

    # Opt-in declarations. Each defaults to "nothing", so a model that needs
    # none of them states nothing.
    spec_checks: Tuple[Callable[[WorldModelSpec], None], ...] = ()
    """Validate the spec before core allocation or when accepting an injected core."""
    batch_checks: Tuple[Callable[[Mapping[str, Any]], Any], ...] = ()
    """Checks on the encoded batch, run at the end of ``encode_batch``."""
    metric_aliases: Mapping[str, str] = {}
    """``alias -> existing metric`` copies added after the core forward."""
    zero_metrics: Tuple[str, ...] = ()
    """Metric names published as a scalar zero, for dashboards that expect
    a term this training stage does not compute."""
    tower_config_fields: Mapping[str, Mapping[str, ConfigFields]] = {}
    """``tower name -> {constructor kwarg -> config field}``.

    A tuple of fields passes the first non-empty value, or ``""`` when all are
    empty. These options override the ``TowerSource.path_field`` path.
    """
    engine_option_fields: Mapping[str, str] = {}
    """``engine option -> config field``, merged into ``core_options["engine_options"]``
    when the core is built from a config."""

    def __init__(self, config: ArchModelConfig, core: ArchCore | None = None,
                 **towers: Optional[nn.Module]) -> None:
        """Build from config or accept an already assembled core and its towers."""
        super().__init__()
        if core is None:
            if towers:
                raise TypeError("Injecting towers requires an explicit core")
            spec = config.build_spec()
            core = self.build_core(spec, config=config)
            towers = self.build_towers(config, spec)
        else:
            # An injected core may have bypassed build_core. Check it before loading any missing tower.
            for check in self.spec_checks:
                check(core.spec)
        self.tower_sources = self._tower_sources_for(core.spec)
        unknown = sorted(set(towers) - self.tower_sources.keys())
        if unknown:
            raise TypeError(
                f"{type(self).__name__} got towers {unknown} that are not in "
                f"tower_sources {sorted(self.tower_sources)}")
        self.config = config
        self.core = core
        self._dtype = resolve_dtype(config.dtype)
        # Direct callers may inject only the pixel towers. An explicit None is an override.
        missing = {name: source for name, source in self.tower_sources.items()
                   if source.rank_local and name not in towers}
        towers.update(self._instantiate_towers(config, core.spec, missing, paths={}))
        self._rank_local_towers: Dict[str, nn.Module] = {}
        for name, source in self.tower_sources.items():
            tower = towers.get(name)
            if source.rank_local:
                if tower is not None:
                    self._rank_local_towers[name] = tower.eval().requires_grad_(False)
            else:
                setattr(self, name, tower)
        for tower_name, tower_dtype in (self.tower_dtypes or {}).items():
            tower = self._rank_local_towers.get(tower_name, self._modules.get(tower_name))
            if tower is not None:
                tower.to(dtype=tower_dtype).requires_grad_(False).eval()
        self.freeze_modules()

    def on_train_begin(self, *, ctx: DistributedContext) -> None:
        """Place rank-local encoders and bind the trainer's group unless explicitly overridden."""
        for tower in self._rank_local_towers.values():
            tower.to(device=ctx.device)
        if isinstance(self.core, WorldModel) and self.core.loss_process_group is None:
            self.core.loss_process_group = ctx.data_parallel_group

    def freeze_modules(self) -> None:
        """Freeze the submodules the core reports in ``frozen_module_paths``.

        The set is read off the core rather than restated here, so the core's
        own ``train()`` and this method cannot disagree. This is also the
        trainer's default freeze hook (an empty ``freeze_modules`` argument),
        so calling it twice is a no-op.
        """
        for path in self.core.frozen_module_paths():
            self.core.get_submodule(path).requires_grad_(False).eval()

    def _apply(self, fn, recurse=True):
        """Cast the core, moving pinned towers without changing their dtype."""
        if not recurse:
            return super()._apply(fn, recurse=False)
        self._apply_registered(fn)
        for name, tower in self._rank_local_towers.items():
            if name not in (self.tower_dtypes or {}):
                tower._apply(fn)
        # Device-only moves must preserve the compute dtype under FP32 storage.
        self._dtype = fn(torch.empty(0, dtype=self._dtype)).dtype
        return self

    def cast_for_fsdp(self, *, storage_dtype: torch.dtype, compute_dtype: torch.dtype) -> None:
        """Cast registered storage and keep unsharded encoders on the training dtype."""
        self._apply_registered(lambda t: t.to(dtype=storage_dtype) if t.is_floating_point() else t)
        for name, tower in self._rank_local_towers.items():
            if name not in (self.tower_dtypes or {}):
                tower.to(dtype=compute_dtype)
        self._dtype = compute_dtype

    def set_fsdp_input_dtype(self, dtype: torch.dtype) -> None:
        """Use the final unshard precision for internally encoded inputs."""
        self._dtype = dtype

    def _apply_registered(self, fn) -> None:
        pinned_dtypes = self.tower_dtypes or {}
        pinned_towers = {
            tower_name: self._modules.pop(tower_name)
            for tower_name in pinned_dtypes if tower_name in self._modules
        }
        try:
            super()._apply(fn)
            for tower_name, tower_dtype in pinned_dtypes.items():
                tower = pinned_towers.get(tower_name, self._rank_local_towers.get(tower_name))
                if tower is None:
                    continue

                def move(tensor, dtype=tower_dtype):
                    target_device = fn(tensor.new_empty(0)).device
                    return tensor.to(device=target_device, dtype=(
                        dtype if tensor.is_floating_point() else tensor.dtype))

                tower._apply(move)
        finally:
            self._modules.update(pinned_towers)

    def train(self, mode: bool = True) -> "ArchModelBase":
        """Keep all declared frozen towers in ``eval`` through ``train()``."""
        super().train(mode)
        for name, source in self.tower_sources.items():
            tower = self.rank_local_tower(name) if source.rank_local else getattr(self, name)
            if tower is not None:
                tower.eval()
        return self

    def materialize(self, device: Any, dtype: Any) -> None:
        """Deferred (``--init-on-meta``) construction; unsupported by default.

        Raises:
            NotImplementedError: Always, until a model implements it.
        """
        raise NotImplementedError(
            f"{type(self).__name__} --init-on-meta training is unsupported; "
            "use eager construction.")

    def _run_batch_checks(self, encoded_batch: Mapping[str, Any]) -> None:
        """Run the opt-in ``batch_checks`` on one encoded batch."""
        for check in self.batch_checks:
            check(encoded_batch)

    def _publish_metrics(self, total: Tensor,
                         metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Add ``metric_aliases`` and ``zero_metrics`` to the core's metrics."""
        for alias, source in self.metric_aliases.items():
            metrics[alias] = metrics[source]
        for name in self.zero_metrics:
            metrics[name] = total.detach().new_zeros(())
        return metrics

    @property
    def spec(self) -> WorldModelSpec:
        """The built spec. Single source for geometry, conditions and losses."""
        return self.core.spec

    def rank_local_tower(self, name: str) -> Optional[nn.Module]:
        """The rank-local frozen encoder ``name``, or ``None`` when it was not built."""
        return self._rank_local_towers.get(name)

    @classmethod
    def build_core(cls, spec: WorldModelSpec, *, config: Optional[ArchModelConfig] = None) -> ArchCore:
        """Assemble the core for one built spec via ``core_cls.from_spec``.

        Runs ``spec_checks`` first, then forwards ``core_options`` with the
        ``engine_option_fields`` read from ``config`` and the model's
        ``frozen_streams`` / ``active_streams`` (when set) to ``from_spec`` so
        invalid specs fail before a single parameter is allocated.
        """
        for check in cls.spec_checks:
            check(spec)
        options: Dict[str, Any] = dict(cls.core_options)
        if config is not None and cls.engine_option_fields:
            options["engine_options"] = {
                **options.get("engine_options", {}),
                **{option: _config_value(config, field_name, f"engine option {option!r}")
                   for option, field_name in cls.engine_option_fields.items()},
            }
        if cls.frozen_streams is not None:
            options["frozen_streams"] = cls.frozen_streams
        if cls.active_streams is not None:
            options["active_streams"] = cls.active_streams
        return cls.core_cls.from_spec(spec, **options)

    @classmethod
    def _tower_sources_for(cls, spec: WorldModelSpec) -> Mapping[str, TowerSource]:
        """Resolve the family's tower bindings for this model instance."""
        return cls.tower_sources

    @classmethod
    def build_towers(cls, cfg: ArchModelConfig, spec: WorldModelSpec) -> Dict[str, Optional[nn.Module]]:
        """Build each declared frozen encoder once, allowing explicit module injection in tests."""
        sources = cls._tower_sources_for(spec)
        # Validate the whole binding before any constructor loads weights.
        bindings = set()
        for source in sources.values():
            key = (source.stream, source.condition)
            if key in bindings:
                raise ValueError(f"Duplicate TowerSource for {source.where}")
            bindings.add(key)
        for stream in spec.streams:
            if stream.source_encoder is not None and (stream.name, None) not in bindings:
                raise ValueError(f"No TowerSource for stream {stream.name!r} with source_encoder")
        for cond in spec.conditions:
            if cond.enabled and cond.source_encoder is not None and (None, cond.name) not in bindings:
                raise ValueError(f"No TowerSource for condition {cond.name!r} with source_encoder")
        paths = {}
        for name, source in sources.items():
            field_name = source.path_field
            if field_name is None:
                continue
            try:
                path = getattr(cfg, field_name)
            except AttributeError as error:
                raise ValueError(
                    f"TowerSource {name!r} references config field {field_name!r}, missing from {type(cfg).__name__}"
                ) from error
            if path is not None and not isinstance(path, str):
                raise ValueError(f"TowerSource {name!r} requires config field {field_name!r} to be a string")
            paths[name] = path or ""
        return cls._instantiate_towers(cfg, spec, sources, paths=paths)

    @classmethod
    def _instantiate_towers(cls, cfg: ArchModelConfig, spec: WorldModelSpec,
                            sources: Mapping[str, TowerSource], *,
                            paths: Mapping[str, str]) -> Dict[str, Optional[nn.Module]]:
        """Resolve all constructor arguments before loading any of the requested towers."""
        plans = {name: cls._plan_tower(name, source, cfg, spec, paths.get(name))
                 for name, source in sources.items()}
        towers: Dict[str, Optional[nn.Module]] = {}
        for name, plan in plans.items():
            if plan is None:
                towers[name] = None
                continue
            encoder, kwargs = plan
            if sources[name].rank_local:
                device = kwargs["device"]
                with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                    towers[name] = build(encoder, **kwargs)
            else:
                towers[name] = build(encoder, **kwargs)
        return towers

    @classmethod
    def _plan_tower(cls, name: str, source: TowerSource, cfg: ArchModelConfig,
                    spec: WorldModelSpec, path: Optional[str]) -> Optional[Tuple[Spec, Dict[str, Any]]]:
        encoder = source.declared_in(spec)
        if encoder is None and source.required:
            raise ValueError(
                f"model {spec.model_type!r}: {cls.__name__} needs tower "
                f"{name!r} from {source.where}, which declares no source_encoder")
        if encoder is None:
            return None
        options = {
            option: _config_value(cfg, fields, f"tower {name!r} option {option!r}")
            for option, fields in cls.tower_config_fields.get(name, {}).items()
        }
        kwargs: Dict[str, Any] = {"spec": spec}
        if path is not None:
            kwargs["path"] = path
        kwargs.update(options)
        if source.rank_local:
            kwargs = dict(device=bound_rank_device() or torch.device("cpu"), dtype=resolve_dtype(cfg.dtype), **kwargs)
        return encoder, kwargs

    @classmethod
    def from_pretrained(cls, cfg: Any) -> "ArchModelBase":
        """Build the model from a typed config (the ``build_model`` entry point).

        Four steps, in order: reject a config of the wrong schema, build the
        spec, assemble the core (which checks the spec first), then build the
        frozen towers the spec declares and cast to the configured dtype.

        Args:
            cfg: An instance of this class's ``config_cls``.

        Returns:
            A ready-to-train model.

        Raises:
            TypeError: ``cfg`` is not an instance of ``cls.config_cls``.
        """
        if not isinstance(cfg, cls.config_cls):
            raise TypeError(
                f"{cls.__name__}.from_pretrained expects a "
                f"{cls.config_cls.__name__} instance; got "
                f"{type(cfg).__name__}")
        return cls(cfg).to(dtype=resolve_dtype(cfg.dtype))

    @abstractmethod
    def encode_batch(self, sample: Mapping[str, Any]) -> Dict[str, Any]:
        """Map one collated sample onto the keys the spec declares.

        Abstract because this is exactly where the families differ: the
        dual-stream Wan family VAE-encodes pixels, a VLM-as-a-stream family
        tokenises images and text instead. Two keys come out of any
        implementation: one tensor per stream, named by
        ``StreamSpec.batch_key``, and one per enabled ``ConditionSpec``, named
        by its ``source_key``.

        Args:
            sample: The collated batch, in whatever space the family's data
                pipeline produces.

        Returns:
            The batch the core's forward consumes.
        """

    @abstractmethod
    def forward(self, batch: Any, iteration: Optional[int] = None
                ) -> Tuple[Tensor, Dict[str, Any]]:
        """Run one training step. Interface I4: ``(loss, metrics)``.

        Abstract rather than ``self.core(self.encode_batch(...))``: a family
        with a frozen tower inside the step, or with an auxiliary loss the core
        does not own, computes more than that, and a default would be silently
        correct for one family only. Every implementation names ``iteration``
        and passes the batch through ``_sample_at_step``.

        Args:
            batch: The trainer's batch object or a plain dict.
            iteration: Optimizer steps completed before this one, from the
                trainer (``_select_forward_kwargs`` passes it only to a forward
                that names it). It becomes the core's ``global_step``, which
                ``LossSpec.weight_at`` reads for ``WeightRamp``; without it
                every ramped loss stays at its start value.

        Returns:
            The weighted total loss and the per-term metrics dict.

        Raises:
            ValueError: The sample already carries a different
                ``global_step``; two step counters would disagree silently.
        """

    @staticmethod
    def _sample_at_step(batch: Any, iteration: Optional[int]) -> Dict[str, Any]:
        """The batch as a sample dict, with the trainer's iteration as its step.

        Args:
            batch: The trainer's batch object (``to_sample()`` or ``as_dict()``)
                or a plain dict.
            iteration: Optimizer steps completed before this one, or ``None``.

        Returns:
            The sample; ``global_step`` is set when ``iteration`` is given and
            left as the batch has it otherwise.

        Raises:
            ValueError: The sample already carries a different ``global_step``.
        """
        sample = (batch.to_sample() if hasattr(batch, "to_sample")
                  else batch.as_dict() if hasattr(batch, "as_dict") else dict(batch))
        if iteration is not None:
            given = sample.get("global_step")
            if given is not None and int(given) != int(iteration):
                raise ValueError(
                    f"batch global_step={int(given)} disagrees with the trainer "
                    f"iteration={int(iteration)}")
            sample = {**sample, "global_step": int(iteration)}
        return sample

    @staticmethod
    def _require(sample: Mapping[str, Any], key: str) -> Tensor:
        """Fetch a required tensor, naming the available keys when it is absent.

        Args:
            sample: Collated batch.
            key: Key the caller needs.

        Returns:
            The tensor at ``key``.

        Raises:
            KeyError: ``key`` is missing or ``None``.
        """
        value = sample.get(key)
        if value is None:
            raise KeyError(
                f"arch batch needs {key!r}, but the sample only has "
                f"{sorted(k for k, v in sample.items() if v is not None)}")
        return value

    def load_pretrained(self, path: str, device: Any = None) -> Optional[int]:
        """Load upstream weights into the core (the trainer's warm-start hook).

        The checkpoint is remapped before loading: upstream keeps the output
        heads inside the experts and names the condition projectors after the
        modality they happened to carry, while this architecture keeps heads in
        ``heads.*`` and projectors under their slot name. The rename table is
        the subclass's ``transfer`` attribute, defined in
        ``factory/<model_name>/transfer.py``.

        ``strict=True``: a warm start that silently leaves half the backbone
        randomly initialised trains, converges slowly and looks like a
        hyper-parameter problem.

        Args:
            path: Checkpoint written by the upstream implementation: a
                ``torch.save`` file, a ``.safetensors`` file, or a directory
                (or its ``transformer/`` subdirectory) of sharded safetensors
                listed by one ``*.safetensors.index.json``.
            device: Optional device to move the model to afterwards.

        Returns:
            The optimizer step recorded in the checkpoint, if it has one.

        Raises:
            NotImplementedError: This subclass declares no rename table.
        """
        if self.transfer is None:
            raise NotImplementedError(
                f"no checkpoint rename table for model_type="
                f"{self.config.model_type!r}; write one in this model's "
                f"factory/<model_name>/transfer.py and point the subclass's "
                f"'transfer' attribute at it")
        payload = _read_checkpoint(path)
        mapped = self.transfer(payload, target_spec=self.spec)
        # Module runtime state (Transformer Engine's ``_extra_state``) is not a
        # weight, and upstream checkpoints do not carry it.
        for key, value in self.core.state_dict().items():
            if key.endswith("._extra_state"):
                mapped.setdefault(key, value)
        self.core.load_state_dict(mapped, strict=True)
        logger.info("[arch] core weights loaded from %s", path)
        if device is not None:
            self.to(device)
        step = payload.get("step") if isinstance(payload, dict) else None
        return int(step) if isinstance(step, int) else None


def _read_checkpoint(path: str) -> Any:
    """Read a checkpoint payload on the host; see ``ArchModelBase.load_pretrained`` for the accepted forms."""
    root = Path(path)
    if root.suffix == ".safetensors" or root.is_dir():
        from safetensors.torch import load_file

        if root.is_file():
            return load_file(str(root))
        directory = root / "transformer" if (root / "transformer").is_dir() else root
        indexes = sorted(directory.glob("*.safetensors.index.json"))
        if len(indexes) != 1:
            raise FileNotFoundError(f"expected one *.safetensors.index.json in {directory}, found {len(indexes)}")
        weight_map = json.loads(indexes[0].read_text(encoding="utf-8"))["weight_map"]
        state: dict[str, Tensor] = {}
        for shard in sorted(set(weight_map.values())):
            state.update(load_file(str(directory / shard)))
        return state
    return torch.load(path, map_location="cpu", weights_only=True)
