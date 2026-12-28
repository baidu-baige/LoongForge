# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L2 engine: cat -> one joint attention -> split (interface I3).

Two main assertions:
  1. **cat->attn->split is equivalent to per-stream attention** when the
     visibility is exactly block diagonal over the layout segments. This is the
     evidence that the single joint attention does not mix another stream's
     tokens in.
  2. **The call order cannot be rearranged**: within one layer every
     participating stream's ``pre_attn`` has to finish before any stream's
     ``post_attn`` runs.
"""

from __future__ import annotations

import math

import pytest
import torch

from loongforge.models.embodied.composable.geometry.layout import SegmentRange, TokenLayout
from loongforge.models.embodied.composable.spec.core import Spec
from loongforge.models.embodied.composable.spec.pairs import pairs
from loongforge.models.embodied.composable.streams.conditions import ConditionBus
from loongforge.models.embodied.composable.streams.engine import (
    AttentionGroup, EngineOutput, JointAttentionEngine, assert_shape_signature,
    restrict_to_streams)
from loongforge.models.embodied.composable.streams.routing import KVRoute
from loongforge.models.embodied.composable.streams.spec import LayerMapping, StreamSpec
from loongforge.models.embodied.composable.streams.state import QKV, StreamState
from loongforge.models.embodied.composable.visibility.mask import AttentionPlan
from loongforge.models.embodied.composable.visibility.rules import (
    same_stream, stream_edge)

HEAD_DIM = 8
NUM_HEADS = 2


def spec(name: str, *, num_layers: int = 3, residual_width: int = 16,
         **extra) -> StreamSpec:
    """A ``StreamSpec`` backed by ``_ToyStream``, at test widths."""
    # ``needs_timestep`` defaults to True, which makes
    # ``timestep_embed_width`` mandatory (the if-and-only-if check in
    # StreamSpec). It is a setdefault rather than a fixed value so a
    # needs_timestep=False case can override it to None at the same time.
    extra.setdefault("timestep_embed_width", 256)
    return StreamSpec(name=name, impl=Spec(impl=_ToyStream),
                      residual_width=residual_width, num_heads=NUM_HEADS,
                      head_dim=HEAD_DIM, num_layers=num_layers, **extra)


class _ToyStream:
    """Minimal ``StreamModule``: each of the four stages does one observable
    thing, and it holds no ``nn.Module``.

    It lives in the test rather than in the package because it is scaffolding,
    not a reference implementation: one more toy DiT in the package and someone
    will eventually treat it as a template.
    """

    def __init__(self, stream_spec: StreamSpec, *, trace: list, seed: int = 0):
        self.spec = stream_spec
        self.trace = trace
        gen = torch.Generator().manual_seed(seed)
        attn_width = stream_spec.num_heads * stream_spec.head_dim
        scale = attn_width ** -0.5
        self.to_qkv = [torch.randn(stream_spec.residual_width, 3 * attn_width,
                                   generator=gen) * scale
                       for _ in range(stream_spec.num_layers)]
        self.from_attn = [torch.randn(attn_width, stream_spec.residual_width,
                                      generator=gen) * scale
                          for _ in range(stream_spec.num_layers)]

    def prepare(self, x: torch.Tensor, *, timestep, conditions=None):
        """Wrap the already token-shaped input into a ``StreamState``."""
        self.trace.append((self.spec.name, "prepare", timestep is None))
        # The toy stream's input is already [B, L, W], so prepare only wraps it.
        # A real implementation patchifies here (video [B,C,F,H,W]) or projects
        # (action [B,T,D]); the "raw tensor in, StreamState out" contract is the
        # same in both cases.
        return StreamState(stream=self.spec.name, hidden=x)

    def pre_attn(self, state: StreamState, *, local_layer_id: int) -> QKV:
        """Project the hidden state into per-head q/k/v of shape [B, L, H, D]."""
        self.trace.append((self.spec.name, "pre_attn", local_layer_id))
        batch, tokens, _ = state.hidden.shape
        packed = state.hidden @ self.to_qkv[local_layer_id]
        shape = (batch, tokens, self.spec.num_heads, self.spec.head_dim)
        q, k, v = (part.reshape(shape) for part in packed.chunk(3, dim=-1))
        return QKV(q=q, k=k, v=v)

    def post_attn(self, state: StreamState, attn_out: torch.Tensor, *,
                  local_layer_id: int) -> StreamState:
        """Project the attention output back and add it to the residual."""
        self.trace.append((self.spec.name, "post_attn", local_layer_id))
        batch, tokens = attn_out.shape[:2]
        flat = attn_out.reshape(batch, tokens, -1)
        return state.replace_hidden(
            state.hidden + flat @ self.from_attn[local_layer_id])

    def finalize(self, state: StreamState) -> StreamState:
        """Scale by 2 so a skipped ``finalize`` is visible in the output."""
        self.trace.append((self.spec.name, "finalize", None))
        return state.replace_hidden(state.hidden * 2.0)


VIDEO_TOKENS = 8
ACTION_TOKENS = 4
BATCH = 2


def joint_layout(*, video: int = VIDEO_TOKENS,
                 action: int = ACTION_TOKENS) -> TokenLayout:
    """8 video tokens then 4 action tokens, with a ``stream`` label."""
    return TokenLayout(
        segments=(SegmentRange("video", 0, video),
                  SegmentRange("action", video, video + action)),
        labels=pairs({"stream_id": torch.tensor([0] * video + [1] * action)}))


def two_streams(*, num_layers: int = 3, action_extra: dict | None = None):
    """Every argument the engine needs: group / layout / modules / inputs /
    trace.

    ``inputs`` holds **bare tensors** rather than ``StreamState`` objects:
    step 1 of the engine calls ``prepare``, and ``prepare`` consumes raw inputs
    (tokenization belongs to the stream).
    """
    video_spec = spec("video", num_layers=num_layers)
    action_spec = spec("action", num_layers=num_layers, residual_width=12,
                       **(action_extra or {}))
    group = AttentionGroup(streams=(video_spec, action_spec),
                           num_layers=num_layers)
    trace: list = []
    modules = {"video": _ToyStream(video_spec, trace=trace, seed=1),
               "action": _ToyStream(action_spec, trace=trace, seed=2)}
    gen = torch.Generator().manual_seed(7)
    inputs = {
        "video": torch.randn(BATCH, VIDEO_TOKENS, video_spec.residual_width,
                             generator=gen),
        "action": torch.randn(BATCH, ACTION_TOKENS, action_spec.residual_width,
                              generator=gen),
    }
    return group, joint_layout(), modules, inputs, trace


def run(engine, group, layout, modules, inputs, *, plan=None, **extra):
    """Call ``engine.run`` with an empty condition bus and no timesteps."""
    return engine.run(group, inputs, modules,
                      plan if plan is not None else AttentionPlan(layout=layout),
                      layout, conditions=ConditionBus(),
                      timesteps={name: None for name in group.stream_names},
                      **extra)


def test_call_order_is_not_reorderable():
    """Per layer: every participating stream's ``pre_attn``, then one joint
    attention, then every stream's ``post_attn`` (§7).

    With 3 layers and 2 streams the body is exactly 12 calls in that order,
    bracketed by two ``prepare`` and two ``finalize`` calls.
    """
    group, layout, modules, states, trace = two_streams()
    run(JointAttentionEngine(), group, layout, modules, states)
    assert trace[:2] == [("video", "prepare", True),
                         ("action", "prepare", True)]
    assert trace[-2:] == [("video", "finalize", None),
                          ("action", "finalize", None)]
    body = trace[2:-2]
    assert len(body) == 3 * 4
    for layer in range(3):
        window = body[layer * 4:(layer + 1) * 4]
        assert window == [("video", "pre_attn", layer),
                          ("action", "pre_attn", layer),
                          ("video", "post_attn", layer),
                          ("action", "post_attn", layer)]


def test_output_shapes_and_stream_set():
    """Each stream comes back at its own residual width (16 and 12 here), so the
    split undoes the concatenation rather than returning a shared tensor."""
    group, layout, modules, states, _ = two_streams()
    out = run(JointAttentionEngine(), group, layout, modules, states)
    assert isinstance(out, EngineOutput)
    assert set(out.states) == {"video", "action"}
    assert out.require("video").hidden.shape == (BATCH, VIDEO_TOKENS, 16)
    assert out.require("action").hidden.shape == (BATCH, ACTION_TOKENS, 12)
    assert out.captured == {}
    with pytest.raises(KeyError, match="has no state for stream"):
        out.require("vl")


def test_joint_attention_equals_per_stream_when_block_diagonal():
    """With ``same_stream()`` visibility, cat->attn->split equals running each
    stream's attention on its own.

    This is the direct evidence that the single joint attention does not mix in
    tokens from the other stream.
    """
    group, layout, modules, states, _ = two_streams()
    plan = AttentionPlan.from_visibility(same_stream(), layout)
    joint = run(JointAttentionEngine(), group, layout, modules, states,
                plan=plan)
    reference = _per_stream_reference(group, modules, states)
    for name in group.stream_names:
        got = joint.require(name).hidden
        want = reference[name].hidden
        assert torch.allclose(got, want, atol=1e-6), \
            (name, float((got - want).abs().max()))


def test_cross_stream_edge_actually_changes_the_result():
    """Adding one cross-stream edge has to change the result, otherwise the
    equivalence test above would be vacuous.

    The edge is directed: ``stream_edge("video", "action")`` lets action attend
    to video, so the video output must stay bit-comparable.
    """
    group, layout, modules, states, _ = two_streams()
    diag = AttentionPlan.from_visibility(same_stream(), layout)
    crossed = AttentionPlan.from_visibility(
        same_stream() | stream_edge("video", "action"), layout)
    a = run(JointAttentionEngine(), group, layout, modules, states, plan=diag)
    b = run(JointAttentionEngine(), group, layout, modules, states,
            plan=crossed)
    assert not torch.allclose(a.require("action").hidden,
                              b.require("action").hidden, atol=1e-6)
    # Directed: an incoming edge on action does not change the video result
    assert torch.allclose(a.require("video").hidden,
                          b.require("video").hidden, atol=1e-6)


def _self_attend(qkv: QKV) -> torch.Tensor:
    """Per-stream attention reference. In and out are both [B, L, H, D]."""
    q, k, v = (t.transpose(1, 2) for t in (qkv.q, qkv.k, qkv.v))
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(qkv.head_dim)
    out = torch.softmax(scores, dim=-1) @ v
    return out.transpose(1, 2)


def _per_stream_reference(group, modules, inputs) -> dict[str, StreamState]:
    """Run every layer stream by stream, bypassing the engine.

    Each stream only sees itself, which is the expected result under block
    diagonal visibility.
    """
    final: dict[str, StreamState] = {}
    for stream_spec in group.streams:
        module = modules[stream_spec.name]
        state = module.prepare(inputs[stream_spec.name], timestep=None)
        for layer in range(stream_spec.num_layers):
            qkv = module.pre_attn(state, local_layer_id=layer)
            state = module.post_attn(state, _self_attend(qkv),
                                     local_layer_id=layer)
        final[stream_spec.name] = module.finalize(state)
    return final


def test_single_stream_is_an_n_equals_one_degeneration():
    """A single stream takes the same path: ``plan.structural`` is None,
    ``routes`` is empty, and there is no special-case branch."""
    only = spec("video", num_layers=2)
    group = AttentionGroup(streams=(only,), num_layers=2)
    assert group.routes == ()
    layout = TokenLayout(segments=(SegmentRange("video", 0, VIDEO_TOKENS),),
                         labels=())
    trace: list = []
    modules = {"video": _ToyStream(only, trace=trace, seed=3)}
    gen = torch.Generator().manual_seed(11)
    states = {"video": torch.randn(BATCH, VIDEO_TOKENS, 16, generator=gen)}
    plan = AttentionPlan.from_visibility(None, layout)
    assert plan.structural is None
    out = run(JointAttentionEngine(), group, layout, modules, states, plan=plan)
    want = _per_stream_reference(group, modules, states)["video"].hidden
    assert torch.allclose(out.require("video").hidden, want, atol=1e-6)


def test_captures_are_keyed_by_stream_and_joint_layer():
    """Captures are keyed by ``(stream, joint layer id)`` and hold the hidden
    state **after that layer**, not the finalized output."""
    group, layout, modules, states, _ = two_streams()
    out = run(JointAttentionEngine(), group, layout, modules, states,
              captures={"action": (0, 2)})
    assert sorted(out.captured) == [("action", 0), ("action", 2)]
    grabbed = out.require_capture("action", 0)
    assert grabbed.shape == (BATCH, ACTION_TOKENS, 12)
    # What is captured is the hidden state after that layer, not post-finalize
    assert not torch.allclose(grabbed, out.require("action").hidden)
    with pytest.raises(KeyError, match="has no capture point"):
        out.require_capture("video", 0)


def test_captures_reject_unknown_stream_and_layer():
    """A capture naming a stream outside the group, or a layer that stream does
    not participate in, is rejected rather than silently dropped."""
    group, layout, modules, states, _ = two_streams()
    with pytest.raises(KeyError, match="requested streams outside this group"):
        run(JointAttentionEngine(), group, layout, modules, states,
            captures={"vl": (0,)})
    with pytest.raises(ValueError, match="does not participate in this layer"):
        run(JointAttentionEngine(), group, layout, modules, states,
            captures={"action": (7,)})


def test_strided_stream_participates_in_a_subset_of_layers():
    """Unequal layer counts are reconciled by ``LayerMapping``, not by requiring
    all streams to have the same depth.

    With 3 joint layers and ``stride=2`` the action stream must declare 2 layers
    and maps onto joint layers 0 and 2; declaring 3 is rejected.
    """
    group, layout, modules, states, trace = two_streams(
        num_layers=3, action_extra={"layer_mapping": LayerMapping.STRIDED,
                                    "stride": 2})
    # action still declares num_layers=3, which stride=2 over 3 joint layers
    # cannot resolve to 3 local layers
    with pytest.raises(ValueError, match="The two must be equal"):
        group.layer_index_maps()

    video_spec = spec("video", num_layers=3)
    action_spec = spec("action", num_layers=2, residual_width=12,
                       layer_mapping=LayerMapping.STRIDED, stride=2)
    group = AttentionGroup(streams=(video_spec, action_spec), num_layers=3)
    assert group.layer_index_maps() == {"video": {0: 0, 1: 1, 2: 2},
                                        "action": {0: 0, 2: 1}}
    trace = []
    modules = {"video": _ToyStream(video_spec, trace=trace, seed=1),
               "action": _ToyStream(action_spec, trace=trace, seed=2)}
    gen = torch.Generator().manual_seed(7)
    states = {
        "video": torch.randn(BATCH, VIDEO_TOKENS, 16, generator=gen),
        "action": torch.randn(BATCH, ACTION_TOKENS, 12, generator=gen),
    }
    plan = AttentionPlan.from_visibility(same_stream(), layout)
    out = run(JointAttentionEngine(), group, layout, modules, states,
              plan=plan)
    # Only video participates in joint layer 1, so the action stream's local
    # layer ids are just 0 and 1
    assert [item for item in trace if item[0] == "action"
            and item[1] == "pre_attn"] == [("action", "pre_attn", 0),
                                           ("action", "pre_attn", 1)]
    assert out.require("action").hidden.shape == (BATCH, ACTION_TOKENS, 12)
    assert out.require("video").hidden.shape == (BATCH, VIDEO_TOKENS, 16)


def test_restrict_to_streams_is_identity_on_the_common_case():
    """When every stream participates, ``restrict_to_streams`` returns the same
    objects, so the common case pays no ``index_select``."""
    layout = joint_layout()
    plan = AttentionPlan.from_visibility(same_stream(), layout)
    sub_layout, sub_plan = restrict_to_streams(layout, plan,
                                               ("video", "action"))
    assert sub_layout is layout
    assert sub_plan is plan


def test_restrict_to_streams_renumbers_and_selects_both_channels():
    """Restricting to a subset renumbers the segments from 0 and selects both
    mask channels: the structural mask and the per-sample ``key_valid``."""
    layout = joint_layout()
    key_valid = torch.ones((BATCH, layout.total), dtype=torch.bool)
    key_valid[1, -1] = False
    plan = AttentionPlan.from_visibility(same_stream(), layout,
                                         key_valid=key_valid)
    sub_layout, sub_plan = restrict_to_streams(layout, plan, ("action",))
    # The surviving segments are renumbered from 0 without gaps, because
    # TokenLayout requires the segments to cover [0, total)
    assert [(s.stream, s.start, s.stop) for s in sub_layout.segments] == \
        [("action", 0, ACTION_TOKENS)]
    assert sub_layout.labels_of("stream_id").tolist() == [1] * ACTION_TOKENS
    assert sub_plan.structural.shape == (ACTION_TOKENS, ACTION_TOKENS)
    assert bool(sub_plan.structural.all())      # fully visible within action
    assert sub_plan.key_valid.shape == (BATCH, ACTION_TOKENS)
    assert not bool(sub_plan.key_valid[1, -1])
    with pytest.raises(KeyError, match="layout has no stream"):
        restrict_to_streams(layout, plan, ("vl",))


def test_num_heads_must_match_across_participating_streams():
    """Joint attention concatenates along the token axis, so unequal
    ``num_heads`` is rejected at run time with a named error."""
    video_spec = spec("video")
    action_spec = StreamSpec(name="action", impl=Spec(impl=_ToyStream),
                             residual_width=12, num_heads=NUM_HEADS + 1,
                             head_dim=HEAD_DIM, num_layers=3,
                             timestep_embed_width=256)
    group = AttentionGroup(streams=(video_spec, action_spec), num_layers=3)
    trace: list = []
    modules = {"video": _ToyStream(video_spec, trace=trace, seed=1),
               "action": _ToyStream(action_spec, trace=trace, seed=2)}
    gen = torch.Generator().manual_seed(7)
    states = {
        "video": torch.randn(BATCH, VIDEO_TOKENS, 16, generator=gen),
        "action": torch.randn(BATCH, ACTION_TOKENS, 12, generator=gen),
    }
    with pytest.raises(ValueError, match="share num_heads"):
        run(JointAttentionEngine(), group, joint_layout(), modules, states)


def test_shape_signature_guards_c8_and_c9():
    """C8/C9: the set of streams and each stream's token count are invariant
    across the engine run, so a module cannot add or drop tokens."""
    before = {"video": StreamState(stream="video",
                                   hidden=torch.zeros(1, 8, 16))}
    assert_shape_signature(before, dict(before))
    with pytest.raises(ValueError, match="stream set changed across the layer"):
        assert_shape_signature(before, {})
    grown = {"video": StreamState(stream="video",
                                  hidden=torch.zeros(1, 9, 16))}
    with pytest.raises(ValueError, match="token count went from"):
        assert_shape_signature(before, grown)


def test_prepare_eats_a_raw_tensor_and_tokenizes_it():
    """``prepare`` receives the raw tensor: tokenization (patchify) belongs to
    the stream.

    This is nailed down with a stream whose input is not ``[B, L, W]``: if the
    engine wrapped the input into a ``StreamState`` before calling ``prepare``,
    that object could not even be constructed (``StreamState.hidden`` requires
    rank 3) and the test would fail before the run.
    """
    only = spec("video", num_layers=2)
    group = AttentionGroup(streams=(only,), num_layers=2)
    layout = TokenLayout(segments=(SegmentRange("video", 0, VIDEO_TOKENS),),
                         labels=())
    trace: list = []

    class _Patchifying(_ToyStream):
        def prepare(self, x, *, timestep, conditions=None):
            # The raw input is [B, C, L] and needs a transpose to be a token
            # sequence
            trace.append((self.spec.name, "prepare", timestep is None))
            return StreamState(stream=self.spec.name, hidden=x.transpose(1, 2))

    modules = {"video": _Patchifying(only, trace=trace, seed=3)}
    raw = {"video": torch.zeros(BATCH, 16, VIDEO_TOKENS)}
    out = run(JointAttentionEngine(), group, layout, modules, raw,
              plan=AttentionPlan.from_visibility(None, layout))
    assert out.require("video").hidden.shape == (BATCH, VIDEO_TOKENS, 16)


def test_prepare_must_produce_the_layout_segment_length():
    """The token count out of ``prepare`` must equal the layout segment length,
    which is where the geometry and the patchify are reconciled.

    Nowhere else reports the cause of an off-by-one: the concatenation only
    reports a wrong total, and the total is the sum over both streams.
    """
    group, layout, modules, raw, _ = two_streams()

    class _Short(_ToyStream):
        def prepare(self, x, *, timestep, conditions=None):
            return StreamState(stream=self.spec.name, hidden=x[:, :-1])

    modules["action"] = _Short(group.spec_of("action"), trace=[], seed=2)
    with pytest.raises(ValueError, match="the layout gives it a segment length"):
        run(JointAttentionEngine(), group, layout, modules, raw)


def test_module_changing_token_count_is_rejected():
    """C9: a stream whose ``finalize`` drops a token is rejected, because the
    caller indexes the output by the same layout it passed in."""
    group, layout, modules, states, _ = two_streams()

    class _Grower(_ToyStream):
        def finalize(self, state):
            return StreamState(stream=state.stream,
                               hidden=state.hidden[:, :-1])

    modules["action"] = _Grower(group.spec_of("action"), trace=[], seed=2)
    with pytest.raises(ValueError, match="C9"):
        run(JointAttentionEngine(), group, layout, modules, states)


def test_run_validates_stream_sets_and_segment_order():
    """``inputs``, ``modules`` and the layout segment order must all agree with
    the group (C8), so a reordered layout is an error rather than a silent
    permutation of the concatenated tokens."""
    group, layout, modules, states, _ = two_streams()
    engine = JointAttentionEngine()
    with pytest.raises(ValueError, match="inputs stream set"):
        run(engine, group, layout, modules,
            {"video": states["video"]})
    with pytest.raises(ValueError, match="modules stream set"):
        run(engine, group, layout, {"video": modules["video"]}, states)
    swapped = TokenLayout(
        segments=(SegmentRange("action", 0, ACTION_TOKENS),
                  SegmentRange("video", ACTION_TOKENS,
                               ACTION_TOKENS + VIDEO_TOKENS)),
        labels=())
    with pytest.raises(ValueError, match="C8"):
        run(engine, group, swapped, modules, states)


def test_dead_layer_is_rejected():
    """A joint layer in which no stream participates is a configuration error,
    not a no-op."""
    strided = spec("video", num_layers=2, residual_width=16,
                   layer_mapping=LayerMapping.AT_LAYERS,
                   participating_layers=(0, 1))
    group = AttentionGroup(streams=(strided,), num_layers=3)
    layout = TokenLayout(segments=(SegmentRange("video", 0, VIDEO_TOKENS),),
                         labels=())
    trace: list = []
    modules = {"video": _ToyStream(strided, trace=trace, seed=1)}
    states = {"video": torch.zeros(BATCH, VIDEO_TOKENS, 16)}
    with pytest.raises(ValueError, match="which makes it a dead layer"):
        run(JointAttentionEngine(), group, layout, modules, states)


def test_group_validates_members_and_routes():
    """``AttentionGroup`` rejects an empty member list, a non-positive layer
    count, duplicate stream names, unequal ``head_dim`` and bad routes.

    V3 allows ``num_heads`` and ``residual_width`` to differ per stream but not
    ``head_dim``, since the joint attention shares one score scale.
    """
    video_spec = spec("video")
    assert AttentionGroup(streams=(video_spec,),
                          num_layers=3).head_dim == HEAD_DIM
    with pytest.raises(ValueError, match="must not be empty"):
        AttentionGroup(streams=(), num_layers=3)
    with pytest.raises(ValueError, match="num_layers must be positive"):
        AttentionGroup(streams=(video_spec,), num_layers=0)
    with pytest.raises(ValueError, match="has duplicate stream names"):
        AttentionGroup(streams=(video_spec, spec("video")), num_layers=3)
    # V3: num_heads and residual_width may differ, head_dim may not
    wide = StreamSpec(name="action", impl=Spec(impl=_ToyStream),
                      residual_width=12, num_heads=NUM_HEADS,
                      head_dim=HEAD_DIM * 2, num_layers=3,
                      timestep_embed_width=256)
    with pytest.raises(ValueError, match="must share head_dim"):
        AttentionGroup(streams=(video_spec, wide), num_layers=3)
    with pytest.raises(ValueError, match="points at .*streams outside this group"):
        AttentionGroup(streams=(video_spec,), num_layers=3,
                       routes=(KVRoute(src="video", dst="vl",
                                       src_layers=(0,), dst_layers=(0,)),))
    # Route layer ids are **local** layer ids, not joint layer ids
    action_spec = spec("action", num_layers=2, residual_width=12,
                       layer_mapping=LayerMapping.STRIDED, stride=2)
    with pytest.raises(ValueError, match="local.. layer indices"):
        AttentionGroup(streams=(video_spec, action_spec), num_layers=3,
                       routes=(KVRoute(src="video", dst="action",
                                       src_layers=(0,), dst_layers=(2,)),))


def test_group_routes_into():
    """``routes_into`` returns the KV routes targeting one stream, and an empty
    tuple is the normal answer rather than an error."""
    video_spec = spec("video")
    action_spec = spec("action", residual_width=12)
    route = KVRoute(src="video", dst="action", src_layers=(0,),
                    dst_layers=(0,))
    group = AttentionGroup(streams=(video_spec, action_spec), num_layers=3,
                           routes=(route,))
    assert group.routes_into("action") == (route,)
    # An empty tuple is normal (always empty for a single-stream model)
    assert group.routes_into("video") == ()
    with pytest.raises(KeyError, match="AttentionGroup has no stream"):
        group.spec_of("vl")


def test_engine_backend_is_validated_at_construction():
    """An unsupported backend name and a ``flex`` backend without a block size
    are both rejected when the engine is built, not on the first forward."""
    with pytest.raises(ValueError, match="is not supported"):
        JointAttentionEngine(backend="flash")
    with pytest.raises(ValueError, match="requires block_size"):
        JointAttentionEngine(backend="flex")


def test_sdpa_backend_matches_dense_backend():
    """Both backends consume the same two-channel plan, so their results have to
    agree to 1e-6."""
    group, layout, modules, states, _ = two_streams()
    plan = AttentionPlan.from_visibility(
        same_stream() | stream_edge("video", "action"), layout)
    dense = run(JointAttentionEngine(backend="dense"), group, layout, modules,
                states, plan=plan)
    sdpa = run(JointAttentionEngine(backend="sdpa"), group, layout, modules,
               states, plan=plan)
    for name in group.stream_names:
        assert torch.allclose(dense.require(name).hidden,
                              sdpa.require(name).hidden, atol=1e-6)


class _ZeroOverride:
    """Takes over one layer and zeroes the attention output.

    Layers that go through an override are not captured into a CUDA graph.
    """

    def __init__(self, layer_id: int, *, drop: str | None = None):
        self.layer_id = layer_id
        self.drop = drop
        self.calls: list[int] = []

    def handles_layer(self, layer_id: int) -> bool:
        return layer_id == self.layer_id

    def run_attention(self, layer_id, qkvs, plan, layout):
        self.calls.append(layer_id)
        return {name: torch.zeros_like(qkv.q)
                for name, qkv in qkvs.items() if name != self.drop}


def test_override_takes_over_one_layer():
    """An override replaces the attention of exactly the layer it claims, and
    the result differs from the plain run."""
    group, layout, modules, states, _ = two_streams()
    plan = AttentionPlan.from_visibility(same_stream(), layout)
    override = _ZeroOverride(1)
    with_override = run(JointAttentionEngine(), group, layout, modules, states,
                        plan=plan, override=override)
    plain = run(JointAttentionEngine(), group, layout, modules, states,
                plan=plan)
    assert override.calls == [1]
    assert not torch.allclose(with_override.require("video").hidden,
                              plain.require("video").hidden, atol=1e-6)


def test_override_must_return_every_active_stream():
    """An override that omits an active stream is rejected, instead of leaving
    that stream without an attention output for the layer."""
    group, layout, modules, states, _ = two_streams()
    plan = AttentionPlan.from_visibility(same_stream(), layout)
    with pytest.raises(ValueError, match="LayerAttentionOverride returned stream set"):
        run(JointAttentionEngine(), group, layout, modules, states, plan=plan,
            override=_ZeroOverride(1, drop="action"))


def test_sdpa_bias_cache_follows_layer_precision(monkeypatch):
    dtypes = (torch.bfloat16, torch.float32, torch.bfloat16)

    class MixedStream(_ToyStream):
        def pre_attn(self, state, *, local_layer_id):
            qkv = super().pre_attn(state, local_layer_id=local_layer_id)
            dtype = dtypes[local_layer_id]
            return QKV(q=qkv.q.to(dtype), k=qkv.k.to(dtype), v=qkv.v.to(dtype))

        def post_attn(self, state, attn_out, *, local_layer_id):
            return super().post_attn(state, attn_out.float(), local_layer_id=local_layer_id)

    group, layout, _, inputs, trace = two_streams(num_layers=len(dtypes))
    modules = {s.name: MixedStream(s, trace=trace) for s in group.streams}
    plan = AttentionPlan.from_visibility(same_stream(), layout)
    dense = run(JointAttentionEngine(), group, layout, modules, inputs, plan=plan)
    masks = []
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def record(q, k, v, *, attn_mask):
        assert attn_mask.dtype == q.dtype
        masks.append(attn_mask)
        return sdpa(q, k, v, attn_mask=attn_mask)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", record)
    actual = run(JointAttentionEngine(backend="sdpa"), group, layout, modules, inputs, plan=plan)
    assert masks[0] is masks[2]
    for name in group.stream_names:
        torch.testing.assert_close(actual.require(name).hidden, dense.require(name).hidden)


def _padding_layout(static_padding: bool) -> TokenLayout:
    pad = torch.tensor([False, False, False, static_padding])
    return TokenLayout(segments=(SegmentRange(stream="video", start=0, stop=4),), labels=(("is_padding", pad),))


@pytest.mark.parametrize(("report", "static_padding", "folded"), [
    (True, False, True), (None, False, True), (False, False, False), (None, True, False), (True, True, False),
])
def test_flex_engine_drops_only_all_valid_key_masks(report, static_padding, folded):
    """The batch report skips the device sync, but alignment slots always keep their key mask."""
    layout = _padding_layout(static_padding)
    keys = torch.ones((2, 4), dtype=torch.bool)
    if report is False:
        keys[0, 1] = False
    plan = AttentionPlan(key_valid=keys, layout=layout, keys_all_valid=report)
    flex = JointAttentionEngine(backend="flex", block_size=128)
    assert (flex._fold_all_valid_keys(plan, layout).key_valid is None) == folded
    assert JointAttentionEngine()._fold_all_valid_keys(plan, layout) is plan


@pytest.mark.parametrize("report", [True, False, None])
def test_flex_self_loops_keep_key_masks_without_sync(report, monkeypatch):
    layout = _padding_layout(False)
    keys = torch.ones((2, 4), dtype=torch.bool)
    if report is False:
        keys[0, 1] = False
    plan = AttentionPlan(key_valid=keys, layout=layout, keys_all_valid=report)
    engine = JointAttentionEngine(backend="flex", block_size=128, invalid_query_self_loop=True)
    monkeypatch.setattr(keys, "all", lambda: pytest.fail("unexpected key mask reduction"))
    assert engine._fold_all_valid_keys(plan, layout, self_loops=True) is plan


@pytest.mark.parametrize("valid", [True, False])
def test_flex_self_loops_respect_dense_fallback(valid):
    layout = _padding_layout(False)
    keys = torch.tensor([[True, valid, True, True]])
    plan = AttentionPlan(key_valid=keys, layout=layout)
    engine = JointAttentionEngine(backend="flex", block_size=128, invalid_query_self_loop=True,
                                  flex_dense_fallback=True)
    folded = engine._fold_all_valid_keys(plan, layout, self_loops=True)
    assert engine._effective_backend(folded) == ("flex" if valid else "dense")


@pytest.mark.parametrize("report", [True, None])
def test_flex_without_query_mask_folds_valid_keys_even_with_self_loops(monkeypatch, report):
    group, layout, modules, inputs, _ = two_streams(num_layers=1)
    keys = torch.ones(BATCH, layout.total, dtype=torch.bool)
    plan = AttentionPlan(layout=layout, key_valid=keys, keys_all_valid=report)
    if report:
        monkeypatch.setattr(keys, "all", lambda: pytest.fail("unexpected device reduction"))
    engine = JointAttentionEngine(backend="flex", block_size=64, invalid_query_self_loop=True)

    def record(packed, mask, backend, score_mod):
        assert backend == "flex" and mask is None and score_mod is None
        return packed.q

    monkeypatch.setattr(engine, "_execute_attention", record)
    run(engine, group, layout, modules, inputs, plan=plan)


def test_flex_self_loops_follow_the_active_streams(monkeypatch):
    video = spec("video", num_layers=3)
    action = spec("action", num_layers=2, residual_width=12, layer_mapping=LayerMapping.STRIDED, stride=2)
    group = AttentionGroup(streams=(video, action), num_layers=3)
    modules = {s.name: _ToyStream(s, trace=[]) for s in group.streams}
    _, layout, _, inputs, _ = two_streams()
    keys = torch.ones(BATCH, layout.total, dtype=torch.bool)
    keys[0, -1] = False
    plan = AttentionPlan(layout=layout, key_valid=keys, keys_all_valid=False)
    engine = JointAttentionEngine(backend="flex", block_size=64, invalid_query_self_loop=True)
    calls = []

    def record(packed, mask, backend, score_mod):
        calls.append((mask is not None, score_mod is not None))
        return packed.q

    monkeypatch.setattr(engine, "_execute_attention", record)
    run(engine, group, layout, modules, inputs, plan=plan, query_valid={"action": keys[:, VIDEO_TOKENS:]})
    assert calls == [(True, True), (False, False), (True, True)]


@pytest.mark.parametrize("fallback", [True, False])
def test_flex_without_query_mask_keeps_partial_keys(monkeypatch, fallback):
    group, layout, modules, inputs, _ = two_streams(num_layers=1)
    keys = torch.ones(BATCH, layout.total, dtype=torch.bool)
    keys[0, -1] = False
    plan = AttentionPlan(structural=torch.ones(layout.total, layout.total, dtype=torch.bool),
                         layout=layout, key_valid=keys)
    engine = JointAttentionEngine(backend="flex", block_size=64, invalid_query_self_loop=True,
                                  flex_dense_fallback=fallback)

    def record(packed, mask, backend, score_mod):
        assert backend == ("dense" if fallback else "flex")
        assert mask is not None and score_mod is None
        if fallback:
            assert not mask[0, 0, 0, -1] and mask[1, 0, 0, -1]
        return packed.q

    monkeypatch.setattr(engine, "_execute_attention", record)
    run(engine, group, layout, modules, inputs, plan=plan)


@pytest.mark.parametrize("score", [False, True])
def test_flex_sends_only_active_score_mod_and_tiled_kernel_sets_tiles(monkeypatch, score):
    from loongforge.models.embodied.composable.streams.engine import _joint_attention
    from loongforge.models.embodied.composable.streams.kernels import flex as flex_mod

    seen = {}

    def fake_compiled(q, k, v, *, block_mask, **kwargs):
        assert block_mask is mask
        seen.update(kwargs)
        return q

    monkeypatch.setattr(flex_mod, "_get_compiled_tiled64_flex", lambda: fake_compiled)
    q = torch.zeros(1, 4, 1, 8)
    mask = object()
    score_mod = torch.neg if score else None
    _joint_attention(QKV(q, q, q), mask, backend="flex", flex_kernel=flex_mod.tiled_block64_flex,
                     score_mod=score_mod)
    expected = {"kernel_options": flex_mod.TILED64_KERNEL_OPTIONS}
    if score:
        expected["score_mod"] = score_mod
    assert seen == expected


def test_block64_kernel_rejects_score_mod():
    from loongforge.models.embodied.composable.streams.engine import _joint_attention
    from loongforge.models.embodied.composable.streams.kernels import block64_flex

    q = torch.zeros(1, 128, 1, 8)
    with pytest.raises(TypeError, match="score_mod"):
        _joint_attention(QKV(q, q, q), None, backend="flex", flex_kernel=block64_flex, score_mod=torch.neg)


def test_flex_dense_fallback_warns_once(monkeypatch):
    from loongforge.models.embodied.composable.streams import engine as engine_module

    warnings = []
    monkeypatch.setattr(engine_module.logger, "warning", lambda *args: warnings.append(args))
    plan = AttentionPlan(key_valid=torch.tensor([[True, False]]))
    engine = JointAttentionEngine(backend="flex", block_size=128, flex_dense_fallback=True)
    for _ in range(2):
        backend, mask = engine._materialize_attention_mask(plan, query_dtype=torch.float32)
        assert backend == "dense" and torch.equal(mask, plan.dense_bool())
    assert len(warnings) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for fused SDPA")
def test_cuda_bf16_sdpa_accepts_fp32_planner_bias():
    from loongforge.models.embodied.composable.streams.engine import _joint_attention

    shape = (1, 16, 2, 16)
    q, k, v = (torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    packed = QKV(q=q, k=k, v=v)
    plan = AttentionPlan(structural=torch.ones((16, 16), dtype=torch.bool, device="cuda").tril())
    engine = JointAttentionEngine(backend="sdpa")
    backend, bias = engine._materialize_attention_mask(plan, query_dtype=q.dtype)
    assert backend == "sdpa" and bias.dtype == q.dtype
    expected = _joint_attention(packed, plan.dense_bool(), backend="dense")
    actual = engine._joint_attention(packed, bias, backend)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_query_valid_masks_non_identity_finalize_outputs():
    """``query_valid`` keeps invalid rows zero even after an affine ``finalize``."""
    group, layout, modules, states, _ = two_streams()

    class _BiasedFinalize(_ToyStream):
        def finalize(self, state: StreamState) -> StreamState:
            return state.replace_hidden(state.hidden + 2.0)

    modules["video"] = _BiasedFinalize(group.spec_of("video"), trace=[], seed=1)
    query_valid = torch.ones((BATCH, VIDEO_TOKENS), dtype=torch.bool)
    query_valid[:, 0] = False
    plan = AttentionPlan.from_visibility(same_stream(), layout)
    out = run(JointAttentionEngine(backend="dense"), group, layout, modules, states, plan=plan,
              query_valid={"video": query_valid})
    assert not out.require("video").hidden[:, 0].any()
    assert out.require("video").hidden[:, 1:].abs().sum() > 0


def test_static_flex_candidates_and_validity_snapshots_cover_tail():
    from loongforge.models.embodied.composable.visibility.mask import self_loop_mask

    # A full block followed by the same 48-token tail as all three physical layouts.
    n = 112
    structure = torch.ones(n, n, dtype=torch.bool).tril()
    structure[2, 2] = False
    keys = torch.ones(2, n, dtype=torch.bool)
    keys[0, -1] = False
    queries = keys.clone()
    queries[1, 2] = False
    plan = AttentionPlan(structural=structure, key_valid=keys)
    dense, _ = self_loop_mask(plan, queries, backend="dense", block_size=None)
    sdpa, _ = self_loop_mask(plan, queries, backend="sdpa", block_size=None)
    blocks, score_mod = self_loop_mask(plan, queries, backend="flex", block_size=64)
    assert blocks.shape[:2] == (1, 1)
    assert sdpa.dtype == torch.bool and torch.equal(dense, sdpa)
    assert dense[0, 0, -1].sum() == 1 and dense[0, 0, -1, -1]
    assert not dense[0, 0, 2, 2] and dense[1, 0, 2, 2]
    keys.logical_not_()
    queries.logical_not_()
    # Recompute the original batch after its source buffers have been reused.
    b = torch.arange(2)[:, None, None]
    q, k = torch.arange(128)[:, None], torch.arange(128)[None, :]
    scores = score_mod(torch.zeros(2, 128, 128), b, 0, q, k)
    finite = torch.isfinite(scores) & blocks.mask_mod(b, 0, q, k)
    assert torch.equal(finite[:, :n, :n], dense[:, 0])
    assert not finite[:, n:].any() and not finite[:, :, n:].any()


@pytest.mark.parametrize("fallback", [False, True])
def test_opt_in_query_mask_supports_unconstrained_and_fallback_plans(fallback):
    group, layout, modules, inputs, _ = two_streams(num_layers=1)
    valid = torch.ones(BATCH, VIDEO_TOKENS, dtype=torch.bool)
    valid[0, 0] = False
    keys = torch.ones(BATCH, layout.total, dtype=torch.bool) if fallback else None
    if fallback:
        keys[0, 0] = False  # An all-valid key mask now stays on FlexAttention.
    engine = JointAttentionEngine(backend="flex" if fallback else "dense", block_size=64,
                                  invalid_query_self_loop=True, flex_dense_fallback=fallback)
    inputs["video"].requires_grad_()
    result = run(engine, group, layout, modules, inputs, plan=AttentionPlan(key_valid=keys),
                 query_valid={"video": valid})
    hidden = result.require("video").hidden
    assert not hidden[0, 0].any()
    hidden.sum().backward()
    assert torch.isfinite(inputs["video"].grad).all()


@pytest.mark.parametrize("scope,expected", [("segments", 8), ("joint_layer", 3)])
def test_checkpoint_scope_replays_strided_layers_without_losing_captures(monkeypatch, scope, expected):
    from loongforge.models.embodied.composable.streams import engine as runtime

    video = spec("video", num_layers=3)
    action = spec("action", num_layers=2, residual_width=12, layer_mapping=LayerMapping.STRIDED, stride=2)
    group = AttentionGroup(streams=(video, action), num_layers=3)
    modules = {item.name: _ToyStream(item, trace=[], seed=i) for i, item in enumerate(group.streams)}
    _, layout, _, inputs, _ = two_streams()
    plan = AttentionPlan.from_visibility(same_stream(), layout)
    for x in inputs.values():
        x.requires_grad_()
    calls = []
    checkpoint = runtime.checkpoint

    def record(fn, *args, **kwargs):
        calls.append(fn)
        assert kwargs["use_reentrant"] is False
        return checkpoint(fn, *args, **kwargs)

    monkeypatch.setattr(runtime, "checkpoint", record)

    def evaluate(engine):
        result = run(engine, group, layout, modules, inputs, plan=plan, captures={"action": (0, 2)})
        assert set(result.captured) == {("action", 0), ("action", 2)}
        loss = result.require_capture("action", 0).sum() + sum(s.hidden.square().mean() for s in result.states.values())
        return loss, torch.autograd.grad(loss, tuple(inputs.values()))

    baseline = evaluate(JointAttentionEngine())
    engine = JointAttentionEngine(checkpoint_mixed_attn=True, checkpoint_scope=scope)
    torch.testing.assert_close(evaluate(engine), baseline)
    assert len(calls) == expected
    with torch.no_grad():
        run(engine, group, layout, modules, inputs, plan=plan)
    assert len(calls) == expected


def test_joint_checkpoint_skips_stateful_override_and_validates_scope():
    with pytest.raises(ValueError, match="checkpoint_scope"):
        JointAttentionEngine(checkpoint_scope="block")
    group, layout, modules, inputs, _ = two_streams()
    inputs["video"].requires_grad_()
    override = _ZeroOverride(1)
    engine = JointAttentionEngine(checkpoint_mixed_attn=True, checkpoint_scope="joint_layer")
    out = run(engine, group, layout, modules, inputs, override=override)
    out.require("video").hidden.sum().backward()
    assert override.calls == [1]


def test_flex_self_loop_cache_only_reuses_static_candidates():
    from loongforge.models.embodied.composable.visibility.mask import self_loop_mask

    cache = {}
    structure = torch.ones(112, 112, dtype=torch.bool).tril()
    valid = torch.ones(2, 112, dtype=torch.bool)

    def build(s, block_size=64):
        plan = AttentionPlan(structural=s, key_valid=valid)
        return self_loop_mask(plan, valid, backend="flex", block_size=block_size, cache=cache)

    blocks, first = build(structure)
    valid[0, 1] = False
    same, second = build(structure)
    assert same is blocks
    q, k = torch.tensor(2), torch.tensor(1)
    assert torch.isfinite(first(torch.tensor(0.), 0, 0, q, k))
    assert torch.isneginf(second(torch.tensor(0.), 0, 0, q, k))
    structure[2, 1] = False
    changed, _ = build(structure)
    assert changed is not blocks and blocks.mask_mod(0, 0, q, k)
    assert not changed.mask_mod(0, 0, q, k)
    other, _ = build(structure.clone())
    assert changed is not other
    resized, _ = build(structure, 128)
    assert resized is not other and len(cache) == 1
    with pytest.raises(ValueError, match="Unsupported"):
        self_loop_mask(AttentionPlan(), valid, backend="varlen", block_size=None)


def test_engine_reuses_flex_structure_across_batch_sizes_and_checkpoint_replay(monkeypatch):
    group, layout, modules, inputs, _ = two_streams(num_layers=2)
    plan = AttentionPlan.from_visibility(same_stream(), layout)
    engine = JointAttentionEngine(backend="flex", block_size=64, invalid_query_self_loop=True,
                                  checkpoint_mixed_attn=True, checkpoint_scope="joint_layer")
    seen = []

    def record(packed, mask, backend, score_mod):
        seen.append((mask, score_mod))
        return packed.q.sin()

    monkeypatch.setattr(engine, "_execute_attention", record)
    inputs["video"].requires_grad_()
    for batch in (1, 2):
        selected = {name: x[:batch] for name, x in inputs.items()}
        valid = torch.ones(batch, VIDEO_TOKENS, dtype=torch.bool)
        valid[:, 0] = False
        out = run(engine, group, layout, modules, selected, plan=plan, query_valid={"video": valid})
        out.require("video").hidden.sum().backward()
    assert len({id(mask) for mask, _ in seen}) == 1
    assert len({id(score) for _, score in seen}) == 2


@pytest.mark.parametrize("backend", ["dense", "sdpa"])
def test_joint_checkpoint_keeps_query_validity_when_input_storage_is_reused(backend):
    group, layout, modules, inputs, _ = two_streams()
    for x in inputs.values():
        x.requires_grad_()
    valid = torch.ones(BATCH, VIDEO_TOKENS, dtype=torch.bool)
    valid[0, 0] = valid[1, -1] = False

    def gradients(result):
        loss = sum(state.hidden.square().mean() for state in result.states.values())
        return torch.autograd.grad(loss, tuple(inputs.values()))

    queries = {"video": valid}
    expected = gradients(run(JointAttentionEngine(backend=backend), group, layout, modules, inputs,
                             query_valid=queries))
    engine = JointAttentionEngine(backend=backend, checkpoint_mixed_attn=True, checkpoint_scope="joint_layer")
    first = run(engine, group, layout, modules, inputs, query_valid=queries)
    valid.logical_not_()
    run(engine, group, layout, modules, inputs, query_valid=queries)
    torch.testing.assert_close(gradients(first), expected)
