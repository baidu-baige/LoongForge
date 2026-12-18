# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``WorldModel``: the implementation that makes the specs collaborate.

Signatures and step order follow
``docs/design/mot_spec_model_matrix.zh-CN.md`` §4.5 (four ``__init__`` steps,
seven training steps, three inference steps, six extension points).

This class does **assembly and orchestration only**, and contains no model
algorithm:
  - shape facts live in ``WorldModelSpec`` (already past V1-V9 at construction);
  - how a layer computes lives in ``StreamModule`` (Lane B);
  - noising and loss live in ``DiffusionSpec`` (Lane C);
  - visibility lives in ``Visibility`` (Lane A).
Every ``NotImplementedError`` in this file therefore points at one of those
lanes, not at a missing algorithm.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from loongforge.embodied.distributed.context import resolve_loss_group
from loongforge.embodied.input_masks import mask_scope

from .diffusion.spec import DiffusionSpec
from .diffusion.loss import LossSpec
from .heads.spec import HeadSpec
from .layout import LabelView, TokenLayout
from .loss_proto import GateInputs, ReduceInputs, ReducerContext, StreamWindowMask, WeightInputs
from .spec.core import build
from .spec.world import WorldModelSpec
from .streams.conditions import ConditionBus, ConditionSpec
from .streams.engine import AttentionGroup, EngineOutput, StreamEngine, restrict_to_streams
from .streams.spec import StreamSpec
from .visibility.combine import Visibility, from_predicate
from .visibility.mask import AttentionPlan, validate_attention_masks

__all__ = ["DiffusionDraw", "DiffusionRuntime", "STEP_HOOK_EVENTS", "StepHook",
           "WorldModel", "join_stream_visibility",
           "materialize_conditions", "query_in_stream"]

_EMPTY_HEAD_CONDITIONS = MappingProxyType({})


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
        bus.add(spec.materialize(value, key_valid=mask))
    return bus


def query_in_stream(name: str) -> Visibility:
    """Select queries that fall on stream ``name``; a ``restrict`` where-clause.

    Deliberately not one of the nine atomic rules in ``visibility/rules.py``:
    those nine describe a relation between two tokens, while this one looks at
    the query side only. It is a **scope selector**, used to confine a rule to
    the rows belonging to its own stream.

    Args:
        name: Stream name the query must belong to.

    Returns:
        A ``Visibility`` that is True on rows of that stream, False elsewhere.
    """

    @from_predicate(f"query_in_stream({name!r})")
    def rule(q: LabelView, k: LabelView) -> Tensor:
        names = q.layout.stream_names
        if name not in names:
            raise KeyError(
                f"query_in_stream: layout has no stream {name!r}; existing "
                f"streams {list(names)}"
            )
        if not q.has("stream_id"):  # A single-stream layout has no stream label
            return torch.ones((q.layout.total, k.layout.total),
                              dtype=torch.bool)
        return (q.get("stream_id") == names.index(name)).expand(
            q.layout.total, k.layout.total)

    return rule


def join_stream_visibility(declared: Mapping[str, Visibility]
                           ) -> Visibility | None:
    """Combine "stream name to that stream's query-side rule" into one mask.

    Each rule is first ``restrict``-ed to the query rows of its own stream,
    then all of them are ANDed together. ``restrict`` keeps everything visible
    outside the region it matches, so after the AND each stream's rows are
    governed only by its own rule, and rows of streams with no declared rule
    stay fully visible.

    A plain ``&`` would be wrong: it would also mask out the query rows of the
    other streams according to this rule. The symptom is cross-stream edges
    disappearing silently, with unchanged shapes and a loss that still goes
    down.

    Args:
        declared: Stream name to the visibility rule for that stream's queries.

    Returns:
        The joint visibility, or None when nothing was declared.
    """
    if not declared:
        return None
    joint: Visibility | None = None
    for name in sorted(declared):
        scoped = declared[name].restrict(where=query_in_stream(name))
        joint = scoped if joint is None else joint & scoped
    return joint


@dataclass
class DiffusionRuntime:
    """Diffusion intermediates of one forward pass, collected into one object.

    Why it exists: the current ``training_loss`` passes values between its
    seven steps through a dozen local variables, three of which (``t``,
    ``t_expanded``, ``timestep_input``) have different shapes but similar
    meanings, so a call site easily picks the wrong one. Inside a class,
    picking the wrong one becomes an AttributeError.

    Attributes:
        timesteps: Stream name to [B, *axes], the noising coefficient sigma
            in [0, 1] (dtype per ``RngPolicy.sigma_dtype``).
        noised: Stream name to x_t.
        noise: Stream name to epsilon, needed to compute the target.
        targets: Stream name to the regression target.
        model_timesteps: Stream name to the training timestep
            ``sigma * num_train_timesteps`` after the ``RngPolicy`` cast. The
            engine hands it to the time embeddings and ``LossSpec.weight_of``
            reads it (Lane C v2 ``NoisedStream.t``).
        loss_valid_mask: Stream name to a bool validity mask of positions that count
            in that stream's flow losses (True counts), over the units left
            after the clean prefix frames. ``add_noise`` fills it from
            ``WorldModelSpec.loss_masks``; a stream without an entry counts
            everything.
        key_valid: Optional ``[B, total]`` bool key-validity mask overlaid onto
            each attention group's ``AttentionPlan``.
        query_valid: Optional per-stream ``[B, L]`` bool residual-zeroing masks
            passed to ``StreamEngine.run`` for the corresponding streams.
        derived_targets: Loss name to supervision tensor produced by
            ``LossSpec.target_fn`` during noising or captured via ``LossSpec.target_ref`` after the engine runs.
        layout: This batch's token layout; ``None`` means the model's static
            ``WorldModel.layout``.
        contexts: Stream name to ``(context copy, its training timestep)`` for
            streams declaring a teacher-forcing ``ContextCopy``.
        visibility_key: This step's ``VisibilitySampler`` key, or ``None``.
    """

    timesteps: dict[str, Tensor]
    noised: dict[str, Tensor]
    noise: dict[str, Tensor]
    targets: dict[str, Tensor]
    model_timesteps: dict[str, Tensor] = field(default_factory=dict)
    loss_valid_mask: dict[str, Tensor] = field(default_factory=dict)
    key_valid: Tensor | None = None
    query_valid: dict[str, Tensor] = field(default_factory=dict)
    derived_targets: dict[str, Tensor] = field(default_factory=dict)
    layout: TokenLayout | None = None
    contexts: dict[str, tuple[Tensor, Tensor]] = field(default_factory=dict)
    visibility_key: Any = None

    def require(self, stream: str) -> tuple[Tensor, Tensor, Tensor]:
        """Return (x_t, target, timestep) for one stream.

        Raises ``KeyError`` listing the streams that do exist when the
        requested one is absent.
        """
        try:
            return (self.noised[stream], self.targets[stream],
                    self.timesteps[stream])
        except KeyError:
            raise KeyError(
                f"DiffusionRuntime has no stream {stream!r}; present: "
                f"{sorted(self.noised)}"
            ) from None


@dataclass(frozen=True)
class DiffusionDraw:
    """Every random number of one training step, drawn before any noising.

    Produced by ``WorldModel.draw`` and consumed by ``WorldModel.add_noise``,
    which draws nothing itself. Keeping the draws in one object is what makes
    their order a declaration (``TimestepSampler.rng``) instead of a side
    effect of which method happens to call ``torch.rand`` first.

    Attributes:
        noise: Stream name to full-size epsilon, including any leading
            memory frames. Only the active window contributes to noising.
        sigma: Stream name to [B, *axes] noising coefficients in [0, 1].
        model_timesteps: Stream name to the training timesteps
            ``sigma * num_train_timesteps`` (see ``RngPolicy.quantize``).
        value_masks: Optional cached results of ``StreamNoising.value_mask``
            evaluated once during ``draw()`` and reused by ``add_noise()``.
        context_noise: Stream name to epsilon of its noised context copy;
            absent when this step's copy stays clean.
        context_sigma: Stream name to the noising coefficient of that copy.
        context_timesteps: Stream name to the copy's training timestep, zero
            for a clean copy.
        visibility_key: This step's ``VisibilitySampler`` key, or ``None``.
    """

    noise: dict[str, Tensor]
    sigma: dict[str, Tensor]
    model_timesteps: dict[str, Tensor]
    value_masks: dict[str, Tensor | None] = field(default_factory=dict)
    context_noise: dict[str, Tensor] = field(default_factory=dict)
    context_sigma: dict[str, Tensor] = field(default_factory=dict)
    context_timesteps: dict[str, Tensor] = field(default_factory=dict)
    visibility_key: Any = None


# What ``WorldModel.register_step_hook`` reports, in the order of one forward.
STEP_HOOK_EVENTS = ("draw", "runtime", "outputs", "losses")
StepHook = Callable[["WorldModel", str, Any], None]


class WorldModel(nn.Module):
    """The world model. ``spec`` in, ``(loss, metrics)`` out (interface I4).

    The four ``__init__`` steps (model_matrix §4.5.1, order is fixed):
      1. build each stream's block per spec (``build(stream.impl, ...)``) plus
         the encoders of conditions that declare one (``condition_encoders``);
      2. materialize structural visibility into ``AttentionPlan`` (once at
         construction, not once per step);
      3. build the output heads, and derive the engine's ``captures`` requests
         from the head table;
      4. resolve each stream's "joint layer index to local layer index" map.

    Why step 2 happens at construction: the structural channel is a
    batch-shared constant, so recomputing it every step would push the
    construction of an [L, L] tensor into the training loop.
    """

    frozen_streams: tuple[str, ...] = ()
    loss_process_group: dist.ProcessGroup | None = None

    def __init__(self, spec: WorldModelSpec, *,
                 engine: StreamEngine,
                 layout: TokenLayout,
                 block_options: Mapping[str, Mapping[str, Any]] | None = None,
                 frozen_streams: Collection[str] | None = None,
                 active_streams: Collection[str] | None = None) -> None:
        super().__init__()
        self.spec = spec
        self.engine = engine
        self.layout = layout
        if frozen_streams is not None:
            self.frozen_streams = tuple(frozen_streams)
        # OrderedDict, not dict: RemovableHandle keeps a weak reference to it.
        self._step_hooks: OrderedDict[int, StepHook] = OrderedDict()

        # 1. Build the stream blocks. All parameters live here; the engine
        #    holds none.
        #    ``world=spec`` is injected because a condition's raw width
        #    (``ConditionSpec.width``) and the channel count of a channel
        #    concat are **cross-layer** shape facts, and only
        #    ``WorldModelSpec`` sees the stream names and the condition table
        #    at once. Without it, every stream would walk the condition table
        #    itself and the "slot name to width" map would have N
        #    implementations.
        per_block = dict(block_options or {})
        unknown_blocks = sorted(set(per_block) - set(spec.stream_names))
        if unknown_blocks:
            raise ValueError(
                f"WorldModel: block_options names unknown streams {unknown_blocks}; "
                f"streams are {list(spec.stream_names)}"
            )
        self.blocks = nn.ModuleDict({
            stream.name: build(stream.impl, spec=stream,
                               geometry=spec.geometry, world=spec,
                               **dict(per_block.get(stream.name, ())))
            for stream in spec.streams
        })

        # 1'. Build the condition encoders. This is the **third parameter
        #    namespace**, a sibling of blocks and equally part of L2: one
        #    condition can be injected into several streams (VPP2's proprio
        #    feeds both), yet legacy keeps only one set of encoder weights --
        #    in the checkpoint it is a top-level payload key
        #    (``vpp2.py:1800-1801``), not part of the ``mot`` subtree.
        #    Hanging it under one stream would force N copies, one per target
        #    stream (that is a different model), or force an arbitrary host
        #    stream (and the whole chain breaks when that stream is disabled).
        self.condition_encoders = nn.ModuleDict({
            cond.name: build(cond.encoder, spec=cond,
                             geometry=spec.geometry, world=spec)
            for cond in spec.conditions if cond.encoder is not None
        })

        # 2. Materialize structural visibility. One plan per attention group
        #    (not per stream): joint attention shares one [total, total] mask
        #    across the whole group.
        self.plans: dict[int, AttentionPlan] = {}
        for index, group in enumerate(spec.attention_groups):
            # Rules refer to global stream labels. Restrict the resulting
            # structural mask once, before overlaying per-batch validity.
            plan = AttentionPlan.from_visibility(self._group_visibility(group), layout)
            _, self.plans[index] = restrict_to_streams(layout, plan, group.stream_names)

        # 3. Build the heads and derive the capture requests. Every declared
        #    head is registered so checkpoint namespaces stay complete; when
        #    ``active_streams`` restricts supervision to a subset of streams,
        #    inactive heads stay un-dispatched and in eval mode.
        self.heads = nn.ModuleDict({
            head.name: build(head.impl, spec=head, geometry=spec.geometry,
                             world=spec)
            for head in spec.heads
        })
        if active_streams is not None:
            allowed = set(active_streams)
            active_heads = tuple(
                head for head in spec.heads if head.source_stream in allowed)
            active_names = {head.name for head in active_heads}
            active_losses = tuple(
                loss for loss in spec.losses if loss.head in active_names)
            self.spec = replace(spec, heads=active_heads, losses=active_losses)
        self.captures: dict[str, tuple[int, ...]] = self.spec.captures()
        # 3'. The shared layer stacks of groups declaring a TrunkSpec. An
        #    empty ModuleDict adds no state_dict key (INV-3).
        self.trunks = nn.ModuleDict({
            str(index): build(group.trunk.impl, group=group, geometry=spec.geometry,
                              world=spec, cross_kv_slots=group.trunk.cross_kv_slots)
            for index, group in enumerate(spec.attention_groups) if group.trunk is not None
        })
        # Per-batch layouts (dynamic frame counts) and per-key plans, both LRU.
        self._layouts: OrderedDict[int, TokenLayout] = OrderedDict()
        self._plan_cache: OrderedDict[tuple[Any, ...], AttentionPlan] = OrderedDict()
        # Bind the optional window check once. The window itself depends on each batch.
        self._stream_mask_windows = {
            name: mask.covers_stream for name, mask in self.spec.loss_masks if isinstance(mask, StreamWindowMask)
        }
        self._term_mask_windows = {
            loss.name: loss.loss_mask.covers_stream
            for loss in self.spec.losses if isinstance(loss.loss_mask, StreamWindowMask)
        }

        # 4. Layer index maps. Resolved once at construction, looked up during
        #    forward.
        self.layer_index_maps: dict[str, dict[int, int]] = {}
        for group in spec.attention_groups:
            self.layer_index_maps.update(group.layer_index_maps())

    @classmethod
    def from_spec(cls, spec: WorldModelSpec, *,
                  engine_cls: type[StreamEngine] | None = None,
                  engine_options: Mapping[str, Any] | None = None,
                  block_options: Mapping[str, Mapping[str, Any]] | None = None,
                  frozen_streams: Collection[str] | None = None,
                  active_streams: Collection[str] | None = None
                  ) -> WorldModel:
        """Build the core on ``engine_cls``, checking it before allocating.

        This is the one place that answers "can this backend run here", and it
        answers it by asking the engine. The spec layer deliberately keeps no
        backend whitelist: a second list that no engine consults drifts from
        the implementations in both directions.

        Args:
            spec: The spec built from the config.
            engine_cls: The ``StreamEngine`` the family's topology runs on,
                passed through the shell's ``core_options``.
            engine_options: Optional extra keyword arguments for ``engine_cls``.
            block_options: Optional per-stream constructor kwargs forwarded to
                each stream block's ``build(...)`` call.
            frozen_streams: Streams kept frozen and in eval mode.
            active_streams: Streams whose heads are supervised.

        Returns:
            The assembled core.

        Raises:
            NotImplementedError: No ``engine_cls`` was given, which means the
                shell skipped a family base.
            ValueError: The spec names a backend the engine does not implement.
        """
        if engine_cls is None:
            raise NotImplementedError(
                f"model {spec.model_type!r}: WorldModel needs an engine_cls; "
                "a model class must inherit from a family base in "
                "factory/families/, whose core_options decide the attention "
                "topology")
        supported = tuple(engine_cls.SUPPORTED_BACKENDS)
        if spec.attention_backend not in supported:
            raise ValueError(
                f"model {spec.model_type!r}: attention_backend="
                f"{spec.attention_backend!r} is not implemented by "
                f"{engine_cls.__name__}, the engine this family runs on; "
                f"it supports {list(supported)}")
        if (any(group.trunk is not None for group in spec.attention_groups)
                and not engine_cls.SUPPORTS_TRUNK):
            raise ValueError(
                f"model {spec.model_type!r} declares a shared trunk, which "
                f"{engine_cls.__name__} does not run; bind SharedTrunkEngine")
        engine = engine_cls(backend=spec.attention_backend,
                            block_size=spec.attention_block_size,
                            **dict(engine_options or {}))
        layout = spec.build_layout()
        return cls(spec, engine=engine, layout=layout,
                   block_options=block_options,
                   frozen_streams=frozen_streams,
                   active_streams=active_streams)

    def frozen_module_paths(self) -> tuple[str, ...]:
        """Submodules kept frozen: ``frozen_streams`` blocks, inactive heads."""
        active = {head.name for head in self.spec.heads}
        return (tuple(f"blocks.{name}" for name in self.frozen_streams
                      if name in self.blocks)
                + tuple(f"heads.{name}" for name in self.heads
                        if name not in active))

    def train(self, mode: bool = True) -> WorldModel:
        """Keep ``frozen_module_paths()`` in eval mode."""
        super().train(mode)
        for path in self.frozen_module_paths():
            self.get_submodule(path).eval()
        return self

    def _group_visibility(self, group: AttentionGroup) -> Visibility | None:
        """Joint visibility of one group. None when nobody declared any.

        None means fully bidirectional, which is the normal case for a
        monolithic model.

        The keys of ``spec.visibility`` are **stream names** and the values are
        that stream's query-side rule; see ``join_stream_visibility`` for how
        they combine. Only declarations of this group's streams are taken --
        streams of other groups are not in this group's ``[total, total]``.
        """
        return join_stream_visibility({
            name: vis for name, vis in self.spec.visibility
            if name in group.stream_names})

    # ---- Training path. Seven steps, order is fixed (model_matrix §4.5.2) ----

    def forward(self, batch: Mapping[str, Any]
                ) -> tuple[Tensor, dict[str, Any]]:
        """Interface **I4**: ``(loss, metrics)``. This signature does not move.

        The seven steps:
          1. draw every random number of the step -> ``DiffusionDraw`` (per
             stream, in the order ``TimestepSampler.rng`` declares);
          2. fill the ``ConditionBus`` (materialize each ``ConditionSpec``);
          3. add noise and compute regression targets -> ``DiffusionRuntime``
             (deterministic: consumes the draw);
          4. pick the raw tensor each stream feeds the engine (tokenization
             happens inside ``prepare``);
          5. run the engine group by group (``StreamEngine.run``);
          6. run the output heads (``HiddenStateRef.resolve`` fetches hidden
             states);
          7. compute each loss per ``LossSpec`` and sum them weighted.

        Step 3 must come after step 1 and before step 5: the noise needs the
        draw, and the engine consumes x_t. Step 6 must come after step 5: the heads
        consume the engine's output. Those two are the non-reorderable
        constraints from interfaces §7.

        ``global_step`` is read from the batch (defaulting to 0) instead of
        being counted inside this class: weight ramping (``WeightRamp``) needs
        the **optimizer step**, which only the trainer knows. A local counter
        would diverge under gradient accumulation and on resume from a
        checkpoint. Training a model whose losses ramp needs the step, so a
        training batch without it raises there (``_global_step``).

        Args:
            batch: Raw batch; stream inputs, condition sources, and
                ``global_step`` are all read from it.

        Steps 1, 3, 6 and 7 are reported to ``register_step_hook`` observers.

        Returns:
            A tuple of the total loss and a metrics dict.
        """
        with mask_scope(batch):
            step = self._global_step(batch)
            draw = self.draw(batch)                                     # 1
            self._notify_step("draw", draw)
            conditions = self.build_conditions(batch)                   # 2
            runtime = self.add_noise(batch, draw)                       # 3
            self._notify_step("runtime", runtime)
            inputs = self.stream_inputs(runtime)                        # 4
            merged = EngineOutput(states={}, captured={})               # 5
            for group in self.spec.attention_groups:
                partial = self.run_group(group, inputs, conditions, runtime)
                merged.states.update(partial.states)
                merged.captured.update(partial.captured)
            outputs = self._run_heads(merged, conditions)               # 6
            self._notify_step("outputs", MappingProxyType(outputs))
            runtime = self._with_captured_targets(runtime, merged)
            loss, metrics = self.compute_losses(runtime, outputs, step=step, batch=batch)  # 7
            self._notify_step("losses", (loss, MappingProxyType(metrics)))
            return loss, metrics

    def register_step_hook(self, hook: StepHook) -> RemovableHandle:
        """Observe the L3/L4 intermediates of every training step. Read-only.

        ``hook(model, event, value)`` runs once per ``forward`` for each event
        in ``STEP_HOOK_EVENTS``: ``"draw"`` after step 1 (``DiffusionDraw``),
        ``"runtime"`` after step 3 (``DiffusionRuntime``), ``"outputs"`` after
        step 6 (head name -> prediction) and ``"losses"`` after step 7
        (``(loss, metrics)``). The calls sit in ``forward``, outside activation
        checkpointing, so recomputation in backward never repeats them -- unlike
        a forward hook on a module inside a checkpointed layer.

        The hook observes and must not mutate: its return value is ignored and
        the two mappings are read-only views. An experiment that has to replace
        an intermediate (replaying noise, say) overrides ``draw`` or
        ``add_noise`` in a test subclass, where the substitution is visible,
        instead of hiding it in a hook. Hooks are not saved in the state dict.

        Args:
            hook: Called as ``hook(model, event, value)``.

        Returns:
            A handle whose ``remove()`` unregisters the hook.
        """
        handle = RemovableHandle(self._step_hooks)
        self._step_hooks[handle.id] = hook
        return handle

    def _global_step(self, batch: Mapping[str, Any]) -> int:
        """The batch's ``global_step``; 0 when it has none.

        A training forward of a model whose losses ramp with the step raises
        instead (Lane C v2 §1.9): its ramps would stay at their step-0 values
        and nothing would report it. Evaluation keeps the 0.
        """
        if "global_step" in batch:
            return int(batch["global_step"])
        ramped = [loss.name for loss in self.spec.losses
                  if loss.enabled and loss.ramp is not None and not loss.ramp.is_constant]
        if self.training and ramped:
            raise ValueError(
                f"losses {ramped} ramp with the training step, but the batch has no "
                "global_step: pass the trainer's iteration to ArchWorldModelBase.forward "
                "or put global_step in the batch")
        return 0

    def _notify_step(self, event: str, value: Any) -> None:
        for hook in tuple(self._step_hooks.values()):
            hook(self, event, value)

    def _raw_tensor(self, batch: Mapping[str, Any],
                    stream: StreamSpec) -> Tensor:
        """Fetch one stream's **raw tensor**.

        The key is ``StreamSpec.batch_key`` (empty falls back to the stream
        name). This is the only place that reads a stream's raw input from the
        batch. In the current code it is a series of hard-coded
        ``batch["latents"]`` lookups inside ``training_loss``, which means
        changing dataset means editing model code.
        """
        key = stream.batch_key
        if key not in batch:
            raise KeyError(
                f"stream {stream.name!r} reads its raw tensor from "
                f"batch[{key!r}] (StreamSpec.source_key), but batch only has "
                f"{sorted(batch)}"
            )
        return batch[key]

    # ---- The six extension points (model_matrix §4.5.4). Subclasses override
    # ---- these, never forward. Step 1 is ``draw`` (it replaced
    # ---- ``sample_timesteps``, see ``__init_subclass__``) ----

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "sample_timesteps" in vars(cls):
            # forward no longer calls it, so an override would be dead code
            # while the step drew its random numbers in a different order.
            raise TypeError(
                f"{cls.__name__} overrides WorldModel.sample_timesteps, which was "
                "replaced by draw(): noise and timesteps are drawn together in the "
                "order TimestepSampler.rng declares, and add_noise(batch, draw) "
                "draws nothing. Declare the order and t dtype on the provider "
                "(RngPolicy, RectifiedFlow.num_train_timesteps) instead")

    _LAYOUT_CACHE = 64
    _PLAN_CACHE = 4

    def layout_of(self, batch: Mapping[str, Any]) -> TokenLayout:
        """This batch's token layout.

        The static ``self.layout`` unless the geometry declares
        ``dynamic_frames``; then the layout of the batch's latent frame count,
        read off axis 2 of stream 0's raw tensor, built once per count.
        """
        geometry = self.spec.geometry
        if not geometry.dynamic_frames:
            return self.layout
        frames = int(self._raw_tensor(batch, self.spec.streams[0]).shape[2])
        layout = self._layouts.get(frames)
        if layout is None:
            layout = self.spec.layout_for(geometry.with_latent_frames(frames))
            self._layouts[frames] = layout
            if len(self._layouts) > self._LAYOUT_CACHE:
                self._layouts.popitem(last=False)
        else:
            self._layouts.move_to_end(frames)
        return layout

    def draw(self, batch: Mapping[str, Any]) -> DiffusionDraw:
        """Extension point 1, step 1. Every random draw of the training step.

        Streams are drawn in the key order of ``DiffusionSpec.timesteps``
        (V5 makes that exactly the streams with ``needs_timestep=True``);
        within a stream ``TimestepSampler.rng.order`` decides whether epsilon
        or the timestep comes first. ``add_noise`` draws nothing, so this is
        the one place the step's random numbers come from, and their order is
        a provider declaration that a test can pin.

        Epsilon has the raw tensor's shape and dtype. The timestep is drawn in
        float32 and turned into ``(sigma, t)`` by ``RngPolicy.quantize``:
        under ``like_sample`` both follow the raw tensor's dtype, so
        ``add_noise``'s ``(1-sigma)*x_0 + sigma*eps`` does not silently
        promote a bf16 x_t to fp32. Such a promotion turns into an implicit
        cast at the engine entry: memory doubles while the numbers still look
        fine.

        Axis lengths come from the **layout labels**
        (``labels_of(axis).max() + 1``) rather than being recomputed from the
        geometry: the labels are I2's only source of axis facts, and computing
        it twice would diverge on padding.
        """
        visibility_key = (None if self.spec.visibility_sampler is None
                          else self.spec.visibility_sampler.draw())
        if self.spec.diffusion is None:
            return DiffusionDraw(noise={}, sigma={}, model_timesteps={}, visibility_key=visibility_key)
        layout = self.layout_of(batch)
        steps = self.spec.diffusion.schedule.num_train_timesteps
        noise: dict[str, Tensor] = {}
        sigma: dict[str, Tensor] = {}
        model_timesteps: dict[str, Tensor] = {}
        value_masks: dict[str, Tensor | None] = {}
        context_noise: dict[str, Tensor] = {}
        context_sigma: dict[str, Tensor] = {}
        context_timesteps: dict[str, Tensor] = {}
        for name, timestep_sampler in self.spec.diffusion.timesteps:
            raw = self._raw_tensor(batch, self.spec.stream(name))
            policy = self.spec.diffusion.noising_for(name)
            if policy.frame_start is not None:
                self._clean_prefix(name, raw)
            if policy.value_mask is not None:
                value_masks[name] = policy.value_mask(batch, raw)
            dtype = raw.dtype if raw.is_floating_point() else torch.float32
            axis_sizes = tuple(int(layout.labels_of(axis).max()) + 1
                               for axis in timestep_sampler.broadcast.axes)
            for kind in timestep_sampler.rng.draws:
                if kind == "noise":
                    noise[name] = policy.draw_noise(raw, stream=name, valid_mask=value_masks.get(name))
                    continue
                drawn = timestep_sampler.sample(
                    int(raw.shape[0]), device=raw.device, dtype=torch.float32,
                    axis_sizes=axis_sizes)
                sigma[name], model_timesteps[name] = timestep_sampler.rng.quantize(
                    drawn, num_train_timesteps=steps, sample_dtype=dtype)
            context = policy.context
            if context is None:
                continue
            # One draw on the host decides for the whole batch, as in the
            # teacher-forcing reference; it is drawn even when the copy is never noised.
            if float(torch.rand(())) < context.noisy_prob:
                assert context.sampler is not None      # ContextCopy.__post_init__
                drawn = context.sampler.sample(int(raw.shape[0]), device=raw.device, dtype=torch.float32,
                                               axis_sizes=axis_sizes)
                context_sigma[name], context_timesteps[name] = context.sampler.rng.quantize(
                    drawn, num_train_timesteps=steps, sample_dtype=dtype)
                context_noise[name] = policy.draw_noise(raw, stream=name, valid_mask=value_masks.get(name))
            else:
                context_timesteps[name] = torch.zeros_like(model_timesteps[name])
        return DiffusionDraw(noise=noise, sigma=sigma, model_timesteps=model_timesteps,
                             value_masks=value_masks, context_noise=context_noise,
                             context_sigma=context_sigma, context_timesteps=context_timesteps,
                             visibility_key=visibility_key)

    def build_conditions(self, batch: Mapping[str, Any]) -> ConditionBus:
        """Extension point 2, step 2. Materializes each ``ConditionSpec``."""
        return materialize_conditions(self.spec.conditions, batch,
                                      training=self.training,
                                      encoders=self.condition_encoders)

    def add_noise(self, batch: Mapping[str, Any],
                  draw: DiffusionDraw) -> DiffusionRuntime:
        """Extension point 3, step 3. Defaults to ``DiffusionSpec.schedule``.

        Deterministic: epsilon and sigma come from ``draw``, so an override can
        reshape or mask them but never changes the step's random numbers.

        ``sigma`` is reshaped by the policy to ``[B, 1, ...]`` and does **not**
        go through ``BroadcastSpec.expand``: expand produces the token-shaped
        ``[B, total, 1]``, whereas noising happens on the **raw tensor**
        (video ``[B, C, F, H, W]``, action ``[B, T, D]``), and the axes do not
        line up. Token-shaped broadcasting only becomes meaningful after L2's
        ``prepare``. A per-frame timestep therefore raises explicitly here
        instead of being broadcast into a shape that happens to multiply.

        Three declarations shape the result beyond the schedule:
          - ``StreamNoising.frame_start`` excludes leading memory frames
            from epsilon draws and the schedule. Their noise and target are zero.
          - a stream whose ``StreamSpec.token_timestep`` pins a clean prefix
            gets those latent frames back as x_0 after noising (fastwam
            ``mot/fastwam.py:529``); L2 gives them timestep 0 from the same
            declaration. Prefix frames inside the window still consume RNG.
          - ``WorldModelSpec.loss_masks`` becomes ``loss_valid_mask``: the units
            that are not padding (or are kept), minus the clean prefix.
        """
        layout = self.layout_of(batch)
        if self.spec.diffusion is None:
            clean_streams = {spec.name: self._raw_tensor(batch, spec) for spec in self.spec.streams}
            noised = dict(clean_streams)
            targets: dict[str, Tensor] = {}
            loss_valid_mask: dict[str, Tensor] = {}
            for name, clean in clean_streams.items():
                valid_mask = self._loss_valid_mask(batch, name, clean, prefix=0)
                if valid_mask is not None:
                    loss_valid_mask[name] = valid_mask
            derived_targets = self._build_derived_targets(batch, clean_streams)
            key_valid, query_valid = self._apply_attention_masks(batch, clean_streams, layout)
            return DiffusionRuntime(timesteps={}, noised=noised, noise={},
                                    targets=targets, derived_targets=derived_targets,
                                    model_timesteps={}, loss_valid_mask=loss_valid_mask,
                                    key_valid=key_valid, query_valid=query_valid,
                                    layout=self._runtime_layout(layout),
                                    visibility_key=draw.visibility_key)
        schedule = self.spec.diffusion.schedule
        clean_streams: dict[str, Tensor] = {}
        noised = {}
        noise = dict(draw.noise)
        targets: dict[str, Tensor] = {}
        loss_valid_mask = {}
        contexts: dict[str, tuple[Tensor, Tensor]] = {}
        for name, timestep_sampler in self.spec.diffusion.timesteps:
            raw = self._raw_tensor(batch, self.spec.stream(name))
            # Per-frame noising follows the frame axis of the raw tensor (axis 2 of
            # a video, the frame label of a token stream). A clean prefix would
            # make the stream's timestep length disagree with the draw.
            per_frame = (timestep_sampler.broadcast.axes == ("frame",) and raw.ndim in (3, 5)
                         and not self._clean_prefix(name, raw))
            if not timestep_sampler.broadcast.is_per_sample and not per_frame:
                raise NotImplementedError(
                    f"stream {name!r} samples its timestep per axis "
                    f"{timestep_sampler.broadcast.axes}, while the default add_noise "
                    "only spreads [B] into [B, 1, ...]. Per-axis noising "
                    "first needs the map `label axis -> which dim of the raw "
                    "tensor` (it is per-modality); until then, override this "
                    "method"
                )
            prefix = self._clean_prefix(name, raw)
            policy = self.spec.diffusion.noising_for(name)
            valid = None
            if policy.value_mask is not None:
                valid = draw.value_masks[name] if name in draw.value_masks else policy.value_mask(batch, raw)
            clean, noised[name], noise[name], targets[name] = policy.add_noise(
                raw, draw.noise[name], self._raw_sigma(name, raw, draw.sigma[name], layout),
                stream=name, schedule=schedule, clean_prefix=prefix, valid_mask=valid,
            )
            clean_streams[name] = clean
            if policy.context is not None:
                context = clean
                if name in draw.context_noise:
                    _, context, _, _ = policy.add_noise(
                        raw, draw.context_noise[name],
                        self._raw_sigma(name, raw, draw.context_sigma[name], layout),
                        stream=name, schedule=schedule, clean_prefix=prefix, valid_mask=valid)
                contexts[name] = (context, draw.context_timesteps[name])
            valid_mask = self._loss_valid_mask(batch, name, clean, prefix)
            if valid_mask is not None:
                loss_valid_mask[name] = valid_mask
        for spec in self.spec.streams:
            if spec.name in clean_streams:
                continue
            has_mask = self.spec.loss_mask_of(spec.name) is not None
            if spec.batch_key in batch or has_mask:
                clean = self._raw_tensor(batch, spec)
                clean_streams[spec.name] = clean
                if has_mask:
                    valid_mask = self._loss_valid_mask(batch, spec.name, clean, prefix=0)
                    if valid_mask is not None:
                        loss_valid_mask[spec.name] = valid_mask
        derived_targets = self._build_derived_targets(batch, clean_streams)
        key_valid, query_valid = self._apply_attention_masks(batch, clean_streams, layout)
        return DiffusionRuntime(timesteps=dict(draw.sigma), noised=noised,
                                noise=noise, targets=targets,
                                derived_targets=derived_targets,
                                model_timesteps=dict(draw.model_timesteps),
                                loss_valid_mask=loss_valid_mask, key_valid=key_valid,
                                query_valid=query_valid, layout=self._runtime_layout(layout),
                                contexts=contexts, visibility_key=draw.visibility_key)

    def _runtime_layout(self, layout: TokenLayout) -> TokenLayout | None:
        """``None`` stands for the static layout, which the runtime never copies."""
        return None if layout is self.layout else layout

    def _raw_sigma(self, stream: str, raw: Tensor, sigma: Tensor, layout: TokenLayout) -> Tensor:
        """Align a per-frame ``[B, F]`` sigma with ``raw``.

        A 5-D video takes it as is (frames on axis 2). A 3-D ``[B, L, D]``
        stream gets one value per token through the layout's ``frame`` label of
        its segment, the one source of which frame a token belongs to (I2).
        """
        if sigma.ndim == 1 or raw.ndim == 5:
            return sigma
        segment = layout.range_of(stream)
        frames = layout.labels_of("frame")[segment.start:segment.start + raw.shape[1]]
        return sigma.index_select(1, frames.to(device=sigma.device, non_blocking=True))

    def _build_derived_targets(
        self,
        batch: Mapping[str, Any],
        clean_streams: Mapping[str, Tensor],
    ) -> dict[str, Tensor]:
        """Build each declared target once from the masked clean streams."""
        targets: dict[str, Tensor] = {}
        for loss in self.spec.losses:
            if loss.target_fn is None:
                continue
            target = loss.target_fn(batch, clean_streams, self.spec)
            if not isinstance(target, Tensor):
                raise TypeError(f"LossSpec({loss.name!r}).target_fn must return a Tensor, got {type(target).__name__}")
            targets[loss.name] = target
        return targets

    def _apply_attention_masks(
        self,
        batch: Mapping[str, Any],
        clean_streams: Mapping[str, Tensor],
        layout: TokenLayout | None = None,
    ) -> tuple[Tensor | None, dict[str, Tensor]]:
        """Evaluate ``WorldModelSpec.attention_masks`` when declared."""
        if self.spec.attention_masks is None:
            return None, {}
        layout = self.layout if layout is None else layout
        result = self.spec.attention_masks(batch, self.spec, layout, clean_streams)
        if not isinstance(result, tuple) or len(result) != 2:
            raise TypeError("attention_masks must return a (key_valid, query_valid) tuple")
        key_valid, query_valid = result
        batch_size = next(iter(clean_streams.values())).shape[0]
        validate_attention_masks(layout, key_valid, query_valid, batch_size=batch_size)
        return key_valid, dict(query_valid)

    def _clean_prefix(self, stream: str, raw: Tensor) -> int:
        """Leading latent frames of ``stream`` that are clean conditioning.

        Read from ``StreamSpec.token_timestep``, the declaration L2 uses to pin
        their timestep to 0, so the count has one source. Frames are axis 2 of
        the raw video ``[B, C, F, H, W]``.

        Args:
            stream: Stream name.
            raw: A raw-shaped tensor of that stream (x_0 or its target).

        Returns:
            The clean prefix length; 0 when the stream declares none.

        Raises:
            ValueError: The raw tensor is not ``[B, C, F, H, W]`` with
                ``F = geometry.latent_grid[0]``, or the prefix leaves no
                noised frame.
        """
        scope = self.spec.stream(stream).token_timestep
        if scope is None or not scope.clean_prefix:
            return 0
        frames = self.spec.geometry.latent_grid[0]
        if raw.ndim != 5 or raw.shape[2] != frames or scope.clean_prefix >= frames:
            raise ValueError(
                f"stream {stream!r} keeps its first {scope.clean_prefix} latent "
                "frames clean (StreamSpec.token_timestep), which needs a raw "
                f"video [B, C, F, H, W] with F = geometry.latent_grid[0] = {frames} "
                f"> {scope.clean_prefix}; got {tuple(raw.shape)}")
        return scope.clean_prefix

    def _loss_valid_mask(self, batch: Mapping[str, Any], stream: str, raw: Tensor,
                         prefix: int, *, term: LossSpec | None = None) -> Tensor | None:
        """Align a stream or per-term mask with the supervised target.

        Args:
            batch: The training batch.
            stream: Stream name.
            raw: The stream's raw tensor.
            prefix: Its clean prefix length. Those columns are dropped: the
                losses slice the prefix frames off before reducing.
            term: Per-term override. Defaults to the declared stream mask.

        Returns:
            bool validity mask aligned with the post-prefix target (``[B, units - prefix]``,
            ``[B, T, D]``, or ``[B, C, F - prefix, H, W]``), True where the element counts;
            ``None`` when the stream declares no mask or the batch carries none.
        """
        loss_mask = self.spec.loss_mask_of(stream) if term is None else term.loss_mask
        if loss_mask is None:
            return None
        stride = self.spec.geometry.vae_temporal_stride
        if raw.ndim == 5:
            # Validate the window even for a stream with no clean prefix.
            # Plain stream masks see the full input, plain term masks see just the target.
            hook = (self._stream_mask_windows.get(stream) if term is None
                    else self._term_mask_windows.get(term.name))
            covers_stream = (term is None) if hook is None else hook(
                batch, frames=raw.shape[2], temporal_stride=stride)
            if prefix and not covers_stream:
                raw, prefix = raw[:, :, prefix:], 0
        valid_mask = loss_mask.valid(batch, raw, stream=stream, temporal_stride=stride)
        if valid_mask is None or not prefix:
            return valid_mask
        if valid_mask.ndim == 2:
            return valid_mask[:, prefix:]
        if valid_mask.ndim >= 3 and valid_mask.shape[2] == raw.shape[2]:
            return valid_mask[:, :, prefix:]
        return valid_mask

    def stream_inputs(self, runtime: DiffusionRuntime) -> dict[str, Tensor]:
        """Extension point 4, step 4. Picks the **raw tensor** each stream feeds.

        The default is ``runtime.noised`` itself: the x_t produced by noising
        already is the stream's raw input (video ``[B, C, F, H, W]``, action
        ``[B, T, D]``), and tokenization happens in
        ``StreamModule.prepare`` (L2 detailed design §1.1 assigns patchify
        there). So this method is a **pure forward**, and it exists for one
        reason: some models have streams whose input is not the noised
        quantity (EWAM's vl stream reads image-text features from the batch and
        is not in ``runtime.noised`` at all), and overriding this one method is
        then enough.

        Patchify does not belong here: it would move geometry-dependent
        algorithm into the assembly layer, while ``prepare`` already has to
        read ``geometry.patch_size``.
        """
        missing = [spec.name for spec in self.spec.streams
                   if spec.name not in runtime.noised]
        if missing:
            raise KeyError(
                f"WorldModel.stream_inputs: streams {missing} have no raw "
                "tensor. They are not in runtime.noised and this method was "
                "not overridden. A pure condition stream "
                "(needs_timestep=False) must override this method and read "
                "its own raw input from batch"
            )
        return dict(runtime.noised)

    def run_group(self, group: AttentionGroup,
                  inputs: Mapping[str, Tensor],
                  conditions: ConditionBus,
                  runtime: DiffusionRuntime) -> EngineOutput:
        """Extension point 5, step 5. Looks up the group's plan and captures.

        Delegates to ``self.engine.run``.

        Only this group's streams are passed in ``captures``: streams of other
        groups are not participants of this run, and passing them would be
        rejected by the engine as unknown stream names (that check is correct,
        do not work around it).
        """
        index = self.spec.attention_groups.index(group)
        full = self.layout if runtime.layout is None else runtime.layout
        if runtime.layout is None and runtime.visibility_key is None:
            plan = self.plans[index]
        else:
            device = next(iter(inputs.values())).device
            plan = self._plan_for(index, group, full, runtime.visibility_key, device)
        layout = plan.layout
        if runtime.key_valid is not None:
            keys = runtime.key_valid
            if layout.stream_names != full.stream_names:
                chunks = full.split(keys, streams=group.stream_names)
                keys = torch.cat(tuple(chunks.values()), dim=1)
            plan = replace(plan, key_valid=keys)
        captures = {name: layers for name, layers in self.captures.items()
                    if name in group.stream_names}
        frozen = tuple(name for name in self.frozen_streams
                       if name in group.stream_names)
        kwargs: dict[str, Any] = {"captures": captures}
        if runtime.query_valid:
            queries = {name: runtime.query_valid[name] for name in group.stream_names if name in runtime.query_valid}
            if queries:
                kwargs["query_valid"] = queries
        if frozen:
            kwargs["frozen_streams"] = frozen
        contexts = {name: runtime.contexts[name] for name in group.stream_names if name in runtime.contexts}
        if group.trunk is not None:
            kwargs["trunk"] = self.trunks[str(index)]
            if contexts:
                kwargs["contexts"] = contexts
        elif contexts:
            raise NotImplementedError(
                f"streams {sorted(contexts)} carry context copies, which only a shared-trunk group runs")
        return self.engine.run(
            group, {name: inputs[name] for name in group.stream_names},
            {name: self.blocks[name] for name in group.stream_names},
            plan, layout, conditions=conditions,
            timesteps={name: runtime.model_timesteps.get(name)
                       for name in group.stream_names},
            **kwargs)

    def _plan_for(self, index: int, group: AttentionGroup, layout: TokenLayout,
                  key: Any, device: torch.device) -> AttentionPlan:
        """The group's plan on a per-batch layout and visibility key, cached.

        Visibility is evaluated on ``device``: a per-batch ``[L, L]`` predicate
        is cheap there and slow on the host.
        """
        cache_key = (index, tuple((seg.stream, seg.length) for seg in layout.segments), key, str(device))
        plan = self._plan_cache.get(cache_key)
        if plan is not None:
            self._plan_cache.move_to_end(cache_key)
            return plan
        declared = (dict(self.spec.visibility) if key is None
                    else dict(self.spec.visibility_sampler.visibility(key)))
        visibility = join_stream_visibility(
            {name: rule for name, rule in declared.items() if name in group.stream_names})
        on_device = layout.to(device)
        _, plan = restrict_to_streams(on_device, AttentionPlan.from_visibility(visibility, on_device),
                                      group.stream_names)
        self._plan_cache[cache_key] = plan
        if len(self._plan_cache) > self._PLAN_CACHE:
            self._plan_cache.popitem(last=False)
        return plan

    def _run_heads(self, output: EngineOutput,
                   conditions: ConditionBus) -> dict[str, Tensor]:
        """Step 6. **Deliberately not an extension point**: §4.5.4's six do not
        include it, because ``HiddenStateRef`` already declares which layer of
        which stream a head consumes, so there is no decision left to override.

        The timestep a head consumes is the **embedded**
        ``[B, residual_width]`` (from the source stream's
        ``StreamState.extras["t_embed"]``), not the scalar in [0, 1]: a head's
        modulation shares one set of ``ModulationSlots`` with the in-stream
        modulation, and those slots take the embedding as input. Passing the
        scalar would pass the shape check by broadcasting and get every number
        wrong.

        A head reads only the conditions it declares. Reuse the materialized
        values and their key masks from step 2 so encoders run once.
        """
        out: dict[str, Tensor] = {}
        for head in self.spec.heads:
            hidden = head.source.resolve(output)
            timestep_embedding: Tensor | None = None
            if head.needs_timestep_embedding:
                extras = output.require(head.source_stream).extras
                if "t_embed" not in extras:
                    raise KeyError(
                        f"head {head.name!r} declares needs_timestep_embedding=True, "
                        f"but source stream {head.source_stream!r} has no "
                        f"'t_embed' in StreamState.extras; present: "
                        f"{sorted(extras)}. Head modulation consumes the "
                        "embedded [B, residual_width], not the scalar in "
                        "[0, 1]"
                    )
                timestep_embedding = extras["t_embed"]
                if head.source.token_range is not None and timestep_embedding.ndim == 3:
                    start, stop = head.source.token_range
                    if timestep_embedding.shape[1] < stop:
                        raise ValueError(
                            f"head {head.name!r} token_range={head.source.token_range} "
                            f"exceeds timestep_embedding shape {tuple(timestep_embedding.shape)}"
                        )
                    timestep_embedding = timestep_embedding[:, start:stop]
            selected = _EMPTY_HEAD_CONDITIONS
            if head.conditions:
                selected = MappingProxyType({name: conditions.require(name) for name in head.conditions})
            out[head.name] = self.heads[head.name](
                hidden, timestep_embedding=timestep_embedding, conditions=selected)
        return out

    def _with_captured_targets(self, runtime: DiffusionRuntime, output: EngineOutput) -> DiffusionRuntime:
        """Bind teacher targets without changing the noising snapshot seen by step hooks."""
        captured = {
            loss.name: loss.target_ref.resolve(output)
            for loss in self.spec.losses if loss.target_ref is not None
        }
        if not captured:
            return runtime
        return replace(runtime, derived_targets=runtime.derived_targets | captured)

    def _loss_target(self, loss: LossSpec, head: HeadSpec,
                     runtime: DiffusionRuntime,
                     batch: Mapping[str, Any] | None = None) -> tuple[Tensor, bool]:
        """Resolve the declared teacher, batch or derived target before implicit head and flow targets.

        Only a stream flow target inherits the clean prefix and flow mask.
        """
        if loss.target_key is not None:
            if batch is None or loss.target_key not in batch:
                present = sorted(batch) if batch is not None else []
                raise KeyError(
                    f"LossSpec({loss.name!r}) reads its target from "
                    f"batch[{loss.target_key!r}], but batch only has {present}")
            return batch[loss.target_key], False
        if loss.target_fn is not None or loss.target_ref is not None:
            if loss.name not in runtime.derived_targets:
                raise KeyError(f"LossSpec({loss.name!r}) has no entry in runtime.derived_targets")
            return runtime.derived_targets[loss.name], False
        if loss.head in runtime.targets:
            return runtime.targets[loss.head], False
        if head.source_stream in runtime.targets:
            return runtime.targets[head.source_stream], True
        raise KeyError(
            f"LossSpec({loss.name!r}) has no regression target: "
            f"runtime.targets holds neither the head name {loss.head!r} nor "
            f"the source stream {head.source_stream!r}; present: "
            f"{sorted(runtime.targets)}. Declare target_key on LossSpec or "
            "write runtime.targets in add_noise"
        )

    def _gate_mask(self, loss: LossSpec, batch: Mapping[str, Any] | None,
                   runtime: DiffusionRuntime, prediction: Tensor) -> Tensor | None:
        """Evaluate ``loss.gate`` into a bool ``[B]`` mask on ``prediction.device``."""
        if loss.gate is None:
            return None
        if batch is None and loss.gate.batch_keys:
            raise ValueError(f"LossSpec({loss.name!r}).gate requires the encoded batch")
        active = loss.gate(GateInputs(batch=batch or {}, timesteps=runtime.model_timesteps))
        if active is None:
            return torch.ones(prediction.shape[0], device=prediction.device, dtype=torch.bool)
        if active.ndim != 1 or active.shape[0] != prediction.shape[0]:
            raise ValueError(
                f"LossSpec({loss.name!r}).gate returned shape {tuple(active.shape)}, "
                f"expected [B={prediction.shape[0]}]")
        return active.to(device=prediction.device, dtype=torch.bool)

    def _loss_value(self, loss: LossSpec, runtime: DiffusionRuntime,
                    outputs: Mapping[str, Tensor], *,
                    context: ReducerContext) -> tuple[Tensor, Tensor | None]:
        """Return the unscaled head loss and its per-sample gate for logging."""
        head = self.spec.head(str(loss.head))
        stream = head.source_stream
        prediction = outputs[head.name]
        batch = context.batch
        active = self._gate_mask(loss, batch, runtime, prediction)
        target, is_stream_target = self._loss_target(loss, head, runtime, batch)
        target = target.to(device=prediction.device)
        prefix = self._clean_prefix(stream, target) if is_stream_target else 0
        valid_mask = None
        if loss.loss_mask is not None:
            if batch is None:
                raise ValueError(f"LossSpec({loss.name!r}).loss_mask requires the encoded batch")
            valid_mask = self._loss_valid_mask(batch, stream, target, prefix, term=loss)
        elif self.spec.effective_loss_mask(loss, is_stream_target=is_stream_target) is not None:
            valid_mask = runtime.loss_valid_mask.get(stream)
        if prefix:
            prediction, target = prediction[:, :, prefix:], target[:, :, prefix:]
        weight = None
        if loss.weight_of is not None:
            diffusion = self.spec.diffusion
            assert diffusion is not None  # WorldModelSpec validates the source sampler.
            weight = loss.weight_of(WeightInputs(
                t=runtime.model_timesteps[stream],
                sampler=diffusion.sampler_for(stream),
                num_train_timesteps=diffusion.schedule.num_train_timesteps))
            if not isinstance(weight, Tensor):
                raise TypeError(f"LossSpec({loss.name!r}).weight_of must return a Tensor, got {type(weight).__name__}")
        layout = self.layout if runtime.layout is None else runtime.layout
        inputs = ReduceInputs(prediction, target, weight=weight, valid_mask=valid_mask,
                              active=active, layout=layout, context=context, weight_axes=loss.broadcast.axes)
        value = loss.reducer(loss.objective, inputs)
        if not isinstance(value, Tensor):
            raise TypeError(f"LossSpec({loss.name!r}).reducer must return a scalar Tensor, got {type(value).__name__}")
        if value.ndim != 0:
            raise ValueError(f"LossSpec({loss.name!r}).reducer must return a scalar, got {tuple(value.shape)}")
        if active is not None:
            # Preserve the head's gradient edge even if a custom reducer detaches an all-off batch.
            value = value + prediction[:0].sum().float()
        return value, active

    def compute_losses(self, runtime: DiffusionRuntime,
                       outputs: Mapping[str, Tensor], *,
                       step: int,
                       batch: Mapping[str, Any] | None = None) -> tuple[Tensor, dict[str, Any]]:
        """Extension point 6, step 7. Weighted sum over ``WorldModelSpec.losses``."""
        terms: list[Tensor] = []
        metrics: dict[str, Any] = {}
        group = resolve_loss_group(self.loss_process_group, training=self.training)
        context = ReducerContext(group=group, batch=batch)
        for loss in self.spec.losses:
            if loss.stream is not None:
                raise NotImplementedError(
                    f"LossSpec({loss.name!r}) is computed on stream "
                    f"{loss.stream!r}. The semantics of a stream-side loss "
                    "(computed on the residual itself, bypassing the head) "
                    "are still undecided: the residual is token shaped while "
                    "the target is raw shaped, and an inverse patchify is "
                    "missing in between"
                )
            value, active = self._loss_value(loss, runtime, outputs, context=context)
            weight = loss.weight_at(step)
            terms.append(weight * value)
            metrics[f"loss_{loss.name}"] = value.detach()
            metrics[f"{loss.name}/weight"] = weight
            if active is not None:
                metrics[f"loss_{loss.name}_active"] = active.sum(dtype=torch.float32) / max(active.numel(), 1)
        # Left-to-right accumulation preserves deterministic multi-term float sum order.
        total = terms[0]
        for term in terms[1:]:
            total = total + term
        metrics["loss"] = total.detach()
        return total, metrics

    # ---- Inference path. Three steps (model_matrix §4.5.3) ----

    @torch.no_grad()
    def sample(self, batch: Mapping[str, Any]) -> dict[str, Tensor]:
        """Target three-step inference orchestration."""
        diffusion: DiffusionSpec | None = self.spec.diffusion
        if diffusion is None:
            raise NotImplementedError(
                f"model {self.spec.model_type!r} has no DiffusionSpec "
                "(a non-diffusion model); the single-step inference path "
                "belongs to the assembly layer and is not implemented yet"
            )
        if not diffusion.is_iterative:
            raise NotImplementedError(
                f"model {self.spec.model_type!r} has a DiffusionSpec with no "
                "sampling_gate/solver (a single-step feed-forward "
                "model); the "
                "single-step inference path belongs to the assembly layer "
                "and is not implemented yet"
            )
        raise NotImplementedError(
            "WorldModel.sample three-step orchestration is not implemented "
            "yet (assembly layer); criteria in "
            "mot_spec_model_matrix.zh-CN.md §4.5.3"
        )
