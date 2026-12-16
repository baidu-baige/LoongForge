# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L4 output heads: all four forms build, emit the right shapes, and use the
existing key names.

Division of labour with ``test_arch_blocks.py``: that file tests the L2
four-stage stream protocol, this one runs the L4 heads on its output. It reuses
``tiny_spec`` / ``run_engine`` from there, so the hidden states the heads
consume are the ones **the engine really computed**, not a ``randn``.

Four things are checked:

1. Every head of all three providers builds, and the forward output shape equals
   the shape of that stream's raw input tensor.
2. ``state_dict`` key names (``modulation`` / ``norm`` / ``head``) match the
   existing model, and the ``identity`` head has **no parameters at all**.
3. ``needs_timestep_embedding`` and the timestep embedding passed in agree in both
   directions, and a wrong embedding width raises.
4. A wrong ``form`` and an ``identity`` head with unequal widths surface at
   **construction time** rather than drifting into a strict checkpoint load or
   into the loss.
"""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from loongforge.embodied.model.arch.batch_inputs import BatchInputHook
from loongforge.embodied.model.arch.builder import WorldModel
from loongforge.embodied.model.arch.pairs import keys_of, value_of
from loongforge.embodied.model.arch.diffusion.loss import FrameDeltaTarget
from loongforge.embodied.model.arch.factory.internw0_delta.modeling import InternW0DeltaArchModel
from loongforge.embodied.model.arch.heads.flow import (
    IdentityHead, LinearHead, NormLinearHead, PatchFlowHead, build_flow_head)
from loongforge.embodied.model.arch.heads.hidden_ref import HiddenStateRef, captures_from_refs
from loongforge.embodied.model.arch.spec.core import Spec, build
from loongforge.embodied.model.arch.spec.world import WorldModelSpec
from loongforge.embodied.model.arch.streams.engine import EngineOutput

from test_arch_blocks import (BATCH, MODEL_TYPES, build_streams, fake_bus, fake_inputs,
                              run_engine, tiny_spec)
from test_arch_world_model import fake_batch, world
from tests.embodied.unit.internw0_delta_fixtures import _tiny_spec

# The head table of each provider. The form names are an implementation detail,
# but "which head is which form" is the criterion this file checks.
HEAD_FORMS = {
    "vpp2": {"video_flow": PatchFlowHead, "action_flow": LinearHead},
    "fastwam": {"video_flow": PatchFlowHead, "action_flow": LinearHead},
    "internw0_delta": {"video_flow": PatchFlowHead, "action_flow": LinearHead,
                       "future_delta": NormLinearHead,
                       "semantic_future": IdentityHead},
}
UNBUILT_HEADS = {}


@pytest.fixture(params=MODEL_TYPES)
def spec(request) -> WorldModelSpec:
    return tiny_spec(request.param)


def build_heads(spec: WorldModelSpec) -> dict[str, torch.nn.Module]:
    """Same single call as step 3 of ``WorldModel.__init__``, skipping the heads
    that cannot be built."""
    skip = UNBUILT_HEADS.get(spec.model_type, ())
    return {head.name: build(head.impl, spec=head, geometry=spec.geometry,
                             world=spec)
            for head in spec.heads if head.name not in skip}


def run_heads(spec: WorldModelSpec):
    """Run the engine, then the heads.

    The timestep a head consumes is the source stream's
    ``extras['t_embed']``, that is the embedding rather than the scalar.
    """
    modules = build_streams(spec)
    layout, out = run_engine(spec, modules, fake_bus(spec))
    heads = build_heads(spec)
    results = {}
    for head in spec.heads:
        if head.name not in heads:
            continue
        timestep_embedding = (
            out.require(head.source_stream).extras["t_embed"]
            if head.needs_timestep_embedding else None)
        results[head.name] = heads[head.name](
            head.source.resolve(out), timestep_embedding=timestep_embedding,
            conditions={})
    return layout, heads, results


# ---- 1. heads construct, and their output shape is the stream's raw shape ----


def test_every_head_is_the_declared_form(spec):
    heads = build_heads(spec)
    want = HEAD_FORMS[spec.model_type]
    assert set(heads) == set(want)
    for name, cls in want.items():
        assert isinstance(heads[name], cls), name
        assert heads[name].output_width == spec.head(name).output_width


def test_head_output_shape_matches_the_stream_raw_tensor(spec):
    """The video head emits ``[B, C, F, H, W]``, the action head ``[B, T, D]``.

    This invariant makes the L3 regression target and the head output the same
    shape, so the loss step never reshapes. The video head's patch unfold
    happens *inside* the head, which is why the result is a latent grid rather
    than a token sequence.
    """
    geo = spec.geometry
    _, _, out = run_heads(spec)
    frames, height, width = geo.latent_grid
    assert out["video_flow"].shape == (BATCH, geo.latent_channels,
                                       frames, height, width)
    assert out["action_flow"].shape == (BATCH, geo.action_horizon,
                                        geo.action_dim)
    for tensor in out.values():
        assert torch.isfinite(tensor).all()


@pytest.mark.parametrize("value", ("False", 0))
def test_hidden_ref_requires_a_boolean_detach_flag(value):
    with pytest.raises(TypeError, match="detach"):
        HiddenStateRef("video", detach=value)


@pytest.mark.parametrize("value", (True, 8.0, -1))
def test_hidden_ref_requires_a_nonnegative_integer_layer(value):
    with pytest.raises(ValueError, match="layer"):
        HiddenStateRef("video", layer=value)


@pytest.mark.parametrize("value", ([1, 3], 3, (True, 3), (2, 2)))
def test_hidden_ref_rejects_mutable_or_invalid_token_ranges(value):
    with pytest.raises(ValueError, match="token_range"):
        HiddenStateRef("video", token_range=value)


def test_shared_capture_keeps_each_readers_gradient_policy():
    student = HiddenStateRef("video", layer=8, token_range=(2, 4))
    teacher = replace(student, token_range=(0, 2), detach=True)
    assert captures_from_refs((student, teacher)) == {"video": (8,)}
    hidden = torch.ones(1, 4, 3, requires_grad=True)
    output = EngineOutput(states={}, captured={("video", 8): hidden})
    assert not teacher.resolve(output).requires_grad
    student.resolve(output).sum().backward()
    assert hidden.grad[:, :2].eq(0).all()
    assert hidden.grad[:, 2:].eq(1).all()


def test_intermediate_layer_heads_read_the_captured_hidden(spec):
    """Intermediate-layer heads read ``captures``, shaped ``[B, L, residual_width]``."""
    if spec.model_type != "internw0_delta":
        pytest.skip("only InternW0-Delta has intermediate-layer heads")
    _, _, out = run_heads(spec)
    geo = spec.geometry
    video_width = spec.stream("video").residual_width
    # The identity head slices the delta query segment and keeps residual width.
    assert out["semantic_future"].shape == (BATCH, geo.tokens_per_frame, video_width)
    future = geo.patch_grid[0] - spec.stream("video").token_timestep.clean_prefix
    assert out["future_delta"].shape == (
        BATCH, future * geo.tokens_per_frame, spec.head("future_delta").output_width)


def test_every_head_parameter_gets_a_gradient(spec):
    _, heads, out = run_heads(spec)
    loss = sum(tensor.square().mean() for tensor in out.values())
    loss.backward()
    for name, head in heads.items():
        for param_name, param in head.named_parameters():
            assert param.grad is not None, f"{name}.{param_name}"


# ---- 2. state_dict key names ----


def test_head_state_dict_keys_match_the_existing_checkpoint(spec):
    """The three names ``modulation`` / ``norm`` / ``head`` match the old code.

    The old ``future_delta`` was an ``nn.Sequential``, so its keys were ``0.*``
    and ``1.*``. Splitting it into ``norm`` and ``head`` makes porting weights a
    *determinate* rename instead of a question ("is entry 0 the norm or the
    linear?") that can only be answered by reading the source.
    """
    heads = build_heads(spec)
    assert set(heads["video_flow"].state_dict()) == {
        "modulation", "head.weight", "head.bias"}
    assert set(heads["action_flow"].state_dict()) == {
        "head.weight", "head.bias"}
    if spec.model_type == "internw0_delta":
        assert set(heads["future_delta"].state_dict()) == {
            "norm.weight", "norm.bias", "head.weight", "head.bias"}
        # The identity head has no parameters: the old ``semantic_future``
        # computed ``1 - cos`` straight on the raw hidden state
        # (``losses.py:58-72``) and had no projection layer.
        assert not list(heads["semantic_future"].parameters())
        assert not heads["semantic_future"].state_dict()


def test_patch_flow_linear_width_includes_the_patch_volume(spec):
    """The head's Linear output width is ``output_width * prod(patch_size)``.

    The ``* prod(patch_size)`` factor stays inside the head, so
    ``HeadSpec.output_width`` only records the channel count *after* the unfold.
    One field, one meaning.
    """
    import math
    geo = spec.geometry
    head = build_heads(spec)["video_flow"]
    want = geo.latent_channels * math.prod(geo.patch_size)
    assert head.head.weight.shape[0] == want
    assert head.head.weight.shape[1] == spec.stream("video").residual_width
    # Two modulation slots, as wide as the source stream's residual width (the
    # timestep embedding is added straight onto it).
    assert head.modulation.shape == (1, 2, spec.stream("video").residual_width)
    # The norm is elementwise_affine=False: the affine part is carried by the
    # two modulation slots instead.
    assert not list(head.norm.parameters())


def test_unpatchify_is_the_exact_inverse_of_the_entry_flatten(spec):
    """The unfold axis order is the strict inverse of the entry flatten.

    Getting the order wrong here is *silent*. The test builds a tensor where
    every latent voxel holds its own linear index, pushes it through the
    inverse of the entry convolution (a hand-written patchify) and then through
    the head's ``_unpatchify``; it has to come back unchanged. The shapes agree
    either way, so only an element-wise comparison shows the time axis and the
    spatial axes being mixed up.
    """
    geo = spec.geometry
    head = build_heads(spec)["video_flow"]
    frames, height, width = geo.latent_grid
    channels = geo.latent_channels
    volume = torch.arange(BATCH * channels * frames * height * width,
                          dtype=torch.float32)
    volume = volume.reshape(BATCH, channels, frames, height, width)
    patch_t, patch_h, patch_w = geo.patch_size
    gf, gh, gw = geo.patch_grid
    # Hand-written patchify, in the same flatten order as
    # Conv3d(kernel=stride=patch): the last dim runs (pt, ph, pw, C) and the
    # token dim runs (f, h, w) in C order.
    packed = volume.reshape(BATCH, channels, gf, patch_t, gh, patch_h,
                            gw, patch_w)
    packed = packed.permute(0, 2, 4, 6, 3, 5, 7, 1)
    tokens = packed.reshape(BATCH, gf * gh * gw, -1)
    assert tokens.shape[1] == geo.video_seq_len
    assert torch.equal(head._unpatchify(tokens), volume)


# ---- 3. the timestep is declared, and checked in both directions ----


def test_timestep_declaration_is_checked_both_ways(spec):
    heads = build_heads(spec)
    video, action = heads["video_flow"], heads["action_flow"]
    video_width = spec.stream("video").residual_width
    hidden = torch.randn(BATCH, 4, video_width)
    with pytest.raises(ValueError, match="needs_timestep_embedding=True"):
        video(hidden, timestep_embedding=None, conditions={})
    with pytest.raises(ValueError, match="needs_timestep_embedding=False"):
        action(torch.randn(BATCH, 4, spec.stream("action").residual_width),
               timestep_embedding=torch.randn(BATCH, 16), conditions={})


def test_head_rejects_the_raw_timestep_scalar(spec):
    """A head consumes the timestep *embedding*, not the scalar in ``[0, 1]``.

    In the old code the ``t`` of ``Head.forward(x, t)`` was already the
    embedding: it is added straight onto the modulation. The two have different
    widths, so passing the wrong one broadcasts to a wrong shape at the
    addition *without raising*.
    """
    video = build_heads(spec)["video_flow"]
    width = spec.stream("video").residual_width
    hidden = torch.randn(BATCH, 4, width)
    with pytest.raises(ValueError, match="consumes the timestep"):
        video(hidden, timestep_embedding=torch.rand(BATCH), conditions={})
    with pytest.raises(ValueError, match="consumes the timestep"):
        video(hidden, timestep_embedding=torch.randn(BATCH, width + 1), conditions={})


def test_head_rejects_hidden_of_the_wrong_width(spec):
    """The head's input width is *looked up* (the source stream's
    ``residual_width``), not declared as a field."""
    action = build_heads(spec)["action_flow"]
    width = spec.stream("action").residual_width
    with pytest.raises(ValueError, match="consumes the hidden state of source stream"):
        action(torch.randn(BATCH, 4, width + 1), conditions={})
    with pytest.raises(ValueError, match="consumes the hidden state of source stream"):
        action(torch.randn(BATCH, width), conditions={})


# ---- 4. a wrong declaration shows up at construction time ----


def test_unknown_form_is_rejected_with_the_options(spec):
    head = spec.head("action_flow")
    with pytest.raises(ValueError, match="has unknown params"):
        build_flow_head(spec=head, geometry=spec.geometry, world=spec,
                        form="mlp")
    # ``form`` deliberately has no default: the four forms all have different
    # parameter counts, so guessing wrong surfaces as missing or unexpected
    # keys during a strict load, far away from where the form was declared.
    with pytest.raises(TypeError):
        build_flow_head(spec=head, geometry=spec.geometry, world=spec)


def test_identity_form_requires_equal_widths(spec):
    """``identity`` has no projection, so ``output_width`` must equal the
    source stream's residual width."""
    head = spec.head("action_flow")
    bad = replace(head, output_width=spec.stream("action").residual_width + 1)
    with pytest.raises(ValueError, match="identity"):
        build_flow_head(spec=bad, geometry=spec.geometry, world=spec,
                        form="identity")
    good = replace(head, output_width=spec.stream("action").residual_width)
    assert isinstance(
        build_flow_head(spec=good, geometry=spec.geometry, world=spec,
                        form="identity"), IdentityHead)


def test_patch_flow_only_accepts_the_two_slot_table(spec):
    from loongforge.embodied.model.arch.streams.spec import DEFAULT_WAN_SLOTS
    head = replace(spec.head("video_flow"), modulation_slots=DEFAULT_WAN_SLOTS)
    with pytest.raises(ValueError, match="accepts only two-slot modulation"):
        build(head.impl, spec=head, geometry=spec.geometry, world=spec)


def test_base_recipe_does_not_construct_track_alignment(spec):
    """Unused track parameters must be absent, not hidden by a zero loss weight."""
    if spec.model_type != "internw0_delta":
        pytest.skip("only InternW0-Delta has a separate track recipe")
    assert "track_align" not in {head.name for head in spec.heads}
    assert "track_align" not in {loss.name for loss in spec.losses}


@pytest.mark.parametrize("groups", (True, 0, -1, 1.5, "2"))
def test_delta_head_rejects_invalid_output_groups_at_construction(groups):
    spec = tiny_spec("internw0_delta")
    delta = spec.head("future_delta")
    impl = replace(delta.impl, params={**delta.impl.params, "output_groups": groups})
    with pytest.raises(ValueError, match="future_delta.*output_groups.*positive integer"):
        build(impl, spec=delta, geometry=spec.geometry, world=spec)


@pytest.mark.parametrize("groups", (1, 2, 3))
def test_delta_projection_orders_groups_before_query_tokens(groups):
    spec = tiny_spec("internw0_delta")
    delta = spec.head("future_delta")
    impl = replace(delta.impl, params={**delta.impl.params, "output_groups": groups})
    head = build(impl, spec=delta, geometry=spec.geometry, world=spec)
    start, stop = delta.source.token_range
    hidden = torch.randn(BATCH, stop,
                         spec.stream("video").residual_width, requires_grad=True)
    selected = hidden[:, start:stop]
    with pytest.raises(ValueError, match="consumes the hidden state"):
        head(torch.zeros(BATCH, stop - start, hidden.shape[-1] + 1), conditions={})
    with pytest.raises(ValueError, match="timestep"):
        head(selected, timestep_embedding=torch.zeros(BATCH, hidden.shape[-1]), conditions={})
    result = head(selected, conditions={})
    projected = head.head(head.norm(selected))
    expected = torch.cat(projected.split(head.output_width, dim=-1), dim=1)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    result.square().mean().backward()
    assert all(parameter.grad is not None for parameter in head.parameters())
    assert torch.count_nonzero(hidden.grad[:, :start]) == 0


def test_head_impls_use_the_common_factory(spec):
    for head in spec.heads:
        assert head.impl.impl is build_flow_head
        if spec.model_type != "internw0_delta" or head.name in ("action_flow", "semantic_future"):
            assert set(head.impl.params) == {"form"}, head.name
    if spec.model_type == "internw0_delta":
        video = spec.head("video_flow")
        assert video.source.token_range == (0, spec.geometry.video_seq_len)
        assert video.impl.params["norm_cls"] is torch.nn.LayerNorm
        delta = spec.head("future_delta")
        start = spec.geometry.padded_seq_len
        assert delta.source.token_range == (start, start + spec.geometry.tokens_per_frame)
        expected_groups = spec.geometry.latent_grid[0] - spec.stream("video").token_timestep.clean_prefix
        assert delta.impl.params["output_groups"] == expected_groups
        semantic = spec.head("semantic_future")
        assert semantic.source.token_range == (start, start + spec.geometry.tokens_per_frame)


def test_auxiliary_outputs_match_the_declared_delta_and_teacher_targets():
    spec = _tiny_spec(align_to=16)
    _, output = run_engine(spec, build_streams(spec), fake_bus(spec))
    heads = build_heads(spec)
    delta, = spec.losses_of(head="future_delta")
    teacher, = spec.losses_of(head="semantic_future")
    targets = {
        delta.head: delta.target_fn({}, fake_inputs(spec), spec),
        teacher.head: teacher.target_ref.resolve(output),
    }
    for name, target in targets.items():
        prediction = heads[name](spec.head(name).source.resolve(output), conditions={})
        assert prediction.shape == target.shape


def _expect_projection_error(spec, head, loss, message):
    with patch.object(WorldModel, "__init__", side_effect=AssertionError("invalid head allocated a core")):
        with pytest.raises(ValueError, match=message):
            InternW0DeltaArchModel.build_core(replace(spec, heads=(head,), losses=(loss,)))


@pytest.mark.parametrize("field", ("output_groups", "output_width", "token_range", "form", "detach", "layer"))
def test_future_delta_target_rejects_incompatible_projection_before_allocation(field):
    spec = _tiny_spec(align_to=16)
    delta = spec.head("future_delta")
    term, = spec.losses_of(head=delta.name)
    if field == "output_width":
        delta = replace(delta, output_width=delta.output_width + 1)
    elif field == "token_range":
        start, stop = delta.source.token_range
        delta = replace(delta, source=replace(delta.source, token_range=(start - 1, stop - 1)))
    elif field in ("detach", "layer"):
        delta = replace(delta, source=replace(delta.source, **{field: True if field == "detach" else 8}))
    else:
        value = 3 if field == "output_groups" else "linear"
        delta = replace(delta, impl=replace(delta.impl, params={**delta.impl.params, field: value}))
    _expect_projection_error(spec, delta, term, f"future_delta.*{field}")


@pytest.mark.parametrize("wrapped", [False, True])
def test_plain_frame_delta_and_direct_norm_linear_head_use_the_same_group_check(wrapped):
    spec = _tiny_spec()
    delta = spec.head("future_delta")
    term, = spec.losses_of(head=delta.name)
    def target(stream):
        fn = FrameDeltaTarget(stream=stream, frame_start=2)
        if not wrapped:
            return fn
        inner = BatchInputHook(fn, (("aux_pad", torch.bool),))
        return BatchInputHook(inner, (("extra", None),))

    with pytest.raises(ValueError, match="unknown stream"):
        replace(spec, losses=(replace(term, target_fn=target("invalid")),))
    term = replace(term, target_fn=target("video"))
    head = replace(delta, impl=Spec(NormLinearHead, {"output_groups": 3}))
    _expect_projection_error(spec, head, term, "future_delta.*output_groups")
    head = replace(head, impl=Spec(NormLinearHead, {"output_groups": 2}))
    core = InternW0DeltaArchModel.build_core(replace(spec, heads=(head,), losses=(term,)))
    assert core.heads[delta.name].output_groups == 2
    if wrapped:
        assert value_of(core.spec.batch_inputs, "aux_pad") == torch.bool
        assert "extra" in keys_of(core.spec.batch_inputs)
        assert value_of(core.spec.batch_inputs, "extra") is None


def test_other_targets_do_not_inherit_the_future_delta_projection_contract():
    spec = _tiny_spec()
    delta = spec.head("future_delta")
    impl = replace(delta.impl, params={**delta.impl.params, "output_groups": 3})
    term, = spec.losses_of(head=delta.name)
    custom = replace(term, target_fn=lambda batch, streams, world: batch["label"], loss_mask=None)
    derived = replace(spec, heads=(replace(delta, impl=impl),), losses=(custom,))
    assert InternW0DeltaArchModel.build_core(derived).heads[delta.name].output_groups == 3


@pytest.mark.parametrize("side", ("student", "teacher"))
@pytest.mark.parametrize("shorten", (False, True))
def test_semantic_future_rejects_in_bounds_but_wrong_slices_before_allocation(side, shorten):
    spec = _tiny_spec(align_to=16)
    head = spec.head("semantic_future")
    term, = spec.losses_of(head=head.name)
    ref = head.source if side == "student" else term.target_ref
    start, stop = ref.token_range
    wrong = replace(ref, token_range=(start if shorten else start - 1, stop - 1))
    if side == "student":
        head = replace(head, source=wrong, impl=Spec(IdentityHead))
    else:
        term = replace(term, target_ref=wrong)
    _expect_projection_error(spec, head, term, "semantic_future.*token_range")


@pytest.mark.parametrize("side", ("student", "teacher"))
@pytest.mark.parametrize("field", ("detach", "layer"))
def test_semantic_future_requires_capture_and_directional_gradients(side, field):
    spec = _tiny_spec()
    head = spec.head("semantic_future")
    term, = spec.losses_of(head=head.name)
    ref = head.source if side == "student" else term.target_ref
    wrong = replace(ref, detach=not ref.detach) if field == "detach" else replace(ref, layer=None)
    if side == "student":
        head = replace(head, source=wrong)
    else:
        term = replace(term, target_ref=wrong)
    _expect_projection_error(spec, head, term, f"semantic_future.*{field}")


@pytest.mark.parametrize("impl", (Spec(build_flow_head, {"form": "norm_linear", "output_groups": 2}),
                                  Spec(NormLinearHead, {"output_groups": 2}), Spec(LinearHead)))
def test_semantic_future_rejects_projection_instead_of_identity(impl):
    spec = _tiny_spec()
    head = replace(spec.head("semantic_future"), impl=impl)
    term, = spec.losses_of(head=head.name)
    _expect_projection_error(spec, head, term, "semantic_future.*identity")


def test_internw0_accepts_subset_with_a_custom_semantic_head():
    spec = _tiny_spec()
    head = spec.head("semantic_future")
    head = replace(head, source=replace(head.source, layer=3), impl=Spec(IdentityHead))
    term, = spec.losses_of(head=head.name)
    term = replace(term, target_ref=replace(term.target_ref, layer=3))
    core = InternW0DeltaArchModel.build_core(replace(spec, heads=(head,), losses=(term,)))
    assert tuple(core.heads) == (head.name,)
    assert core.captures == {"video": (3,)}


@pytest.mark.parametrize(("name", "frame_range"), (
    ("future_delta", (0, 2)), ("future_delta", (2, None)), ("semantic_future", (1, 2)),
))
def test_auxiliary_patch_mask_must_cover_the_target_frames(name, frame_range):
    spec = _tiny_spec()
    term, = spec.losses_of(head=name)
    wrong = replace(term, loss_mask=replace(term.loss_mask, frame_range=frame_range))
    _expect_projection_error(spec, spec.head(name), wrong, f"{name}.*frame_range")


def test_delta_window_override_must_match_both_projection_and_mask():
    spec = _tiny_spec()
    delta = spec.head("future_delta")
    term, = spec.losses_of(head=delta.name)
    # Only the final frame is supervised, so its mask must also drop the penultimate frame.
    term = replace(term, target_fn=FrameDeltaTarget(frame_start=3))
    delta = replace(delta, impl=Spec(NormLinearHead))
    _expect_projection_error(spec, delta, term, "future_delta.*frame_range")
    term = replace(term, loss_mask=replace(term.loss_mask, frame_range=(-1, None)))
    core = InternW0DeltaArchModel.build_core(replace(spec, heads=(delta,), losses=(term,)))
    assert core.heads[delta.name].output_groups == 1


@pytest.mark.parametrize("bounds", [(0, 2), (0, None), (-1, None)])
def test_video_stream_mask_must_select_the_future_window_before_allocation(bounds):
    spec = _tiny_spec()
    mask = replace(spec.loss_mask_of("video"), frame_range=bounds)
    invalid = replace(spec, loss_masks=(("video", mask),))
    term, = spec.losses_of(head="video_flow")
    _expect_projection_error(invalid, spec.head("video_flow"), term, "video.*frame_range")


def test_shared_frame_padding_checks_the_stream_window_before_core_allocation():
    spec = _tiny_spec()
    wrong = replace(spec.loss_mask_of("video"), window_frames=4, frame_range=(-2, None))
    invalid = replace(spec, loss_masks=(("video", wrong),))
    term, = spec.losses_of(head="video_flow")
    _expect_projection_error(invalid, spec.head("video_flow"), term, "video.*image_is_pad.*3")


@pytest.mark.parametrize(("name", "frames"), (("future_delta", 2), ("semantic_future", 1), ("video_flow", 2)))
def test_shared_frame_padding_requires_the_declared_input_window(name, frames):
    spec = _tiny_spec()
    head = spec.head(name)
    term, = spec.losses_of(head=name)
    mask = replace(spec.effective_loss_mask(term), window_frames=4, frame_range=(-frames, None))
    _expect_projection_error(spec, head, replace(term, loss_mask=mask), f"{name}.*image_is_pad.*3")
    custom = replace(term, loss_mask=replace(mask, frame_pad_key="aux_pad"))
    core = InternW0DeltaArchModel.build_core(replace(spec, heads=(head,), losses=(custom,)))
    assert value_of(core.spec.batch_inputs, "aux_pad") == torch.bool


def _with_head_conditions(base: WorldModelSpec, head: str,
                          names: tuple[str, ...]) -> WorldModelSpec:
    return replace(base, heads=tuple(
        replace(spec, conditions=names) if spec.name == head else spec
        for spec in base.heads))


def test_a_head_receives_exactly_the_conditions_it_declares(monkeypatch):
    """``HeadSpec.conditions`` is the whole of what a head sees.

    The declared head gets the step's ``Condition`` objects (value and
    ``key_valid``) for its names only; a head that declares none gets an
    empty mapping rather than None.
    """
    spec = _with_head_conditions(tiny_spec("vpp2"), "action_flow",
                                 ("text", "proprio"))
    class ConditionHead(torch.nn.Module):
        def __init__(self, *, spec, geometry, world):
            super().__init__()
            self.output_width = spec.output_width

        def forward(self, hidden, *, timestep_embedding, conditions):
            text = conditions["text"].value.mean(dim=(1, 2))
            proprio = conditions["proprio"].value.mean(dim=(1, 2))
            return (text + proprio)[:, None, None].expand(-1, hidden.shape[1], self.output_width)

    action = replace(spec.head("action_flow"), impl=Spec(ConditionHead))
    spec = replace(spec, heads=tuple(action if h.name == action.name else h for h in spec.heads))
    model = world(spec)
    seen: dict[str, dict] = {}
    for name, module in model.heads.items():
        def record(hidden, *, timestep_embedding=None, conditions,
                   _name=name, _forward=module.forward):
            seen[_name] = dict(conditions)
            return _forward(hidden, timestep_embedding=timestep_embedding,
                            conditions=conditions)
        monkeypatch.setattr(module, "forward", record)
    batch = fake_batch(spec)
    model(batch)
    assert seen["video_flow"] == {}
    assert sorted(seen["action_flow"]) == ["proprio", "text"]
    expected = model.build_conditions(batch)
    for name, condition in seen["action_flow"].items():
        want = expected.require(name)
        assert condition.name == name
        assert torch.equal(condition.value, want.value)
        assert (condition.key_valid is None) == (want.key_valid is None)
        if want.key_valid is not None:
            assert torch.equal(condition.key_valid, want.key_valid)


def test_builtin_head_rejects_unused_conditions():
    spec = _with_head_conditions(tiny_spec("vpp2"), "action_flow", ("text",))
    with pytest.raises(ValueError, match="does not consume conditions"):
        world(spec)


def test_head_conditions_are_checked_at_declaration():
    """Unknown, disabled and repeated names fail when the spec is built."""
    base = tiny_spec("vpp2")
    with pytest.raises(ValueError, match="not enabled conditions"):
        _with_head_conditions(base, "action_flow", ("missing",))
    disabled = replace(base, conditions=tuple(
        replace(cond, enabled=False) if cond.name == "proprio" else cond
        for cond in base.conditions))
    with pytest.raises(ValueError, match="not enabled conditions"):
        _with_head_conditions(disabled, "action_flow", ("proprio",))
    head = base.head("action_flow")
    with pytest.raises(ValueError, match="duplicates"):
        replace(head, conditions=("text", "text"))
    with pytest.raises(TypeError, match="tuple of non-empty condition names"):
        replace(head, conditions=["text"])
