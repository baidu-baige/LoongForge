# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for decoupled supervision losses and cross-model extensibility (T40).

Covers the four Lane C v2 §1.17 contracts:
  1. Pure non-diffusion ``WorldModelSpec(diffusion=None, losses=..., loss_masks=...)``
     runs training forward + backward with zero RNG consumption, while V5 rejects
     ``diffusion=None`` whenever any stream declares ``needs_timestep=True``.
  2. ``LossSpec.target_key`` reads explicit targets from the batch and supports
     per-term ``LossSpec.loss_mask`` (taking precedence over stream-level masks),
     with ``WorldModelSpec`` collecting both for the shell.
  3. ``LossSpec.gate`` (both built-in ``BatchGate`` and a timestep-based custom
     ``LossGate``) averages only active samples, logs detached 0-D
     ``loss_<name>_active`` metrics, and preserves autograd gradients on an
     all-False micro-batch so DDP/FSDP never stalls.
  4. Each reducer chooses how to evaluate the objective and gets aligned
     predictions, targets, weights, masks and the step context in ``ReduceInputs``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import pytest
import torch

from loongforge.models.embodied.composable import LossMaskBuilder
from loongforge.models.embodied.composable.diffusion import Bsmntw, StreamNoising, TimestepThresholdGate
from loongforge.models.embodied.composable.factory.world_model import WorldModel
from loongforge.models.embodied.composable.heads import HeadSpec
from loongforge.models.embodied.composable.losses import (
    BatchGate, FrameDeltaTarget, LossMaskSpec, LossSpec, MaskedMean, MeanSquaredError,
    PooledMaskedMean, SampleMean, TokenMeanSquaredError, VideoLossMask, WeightedSampleMaskedMean,
)
from loongforge.models.embodied.composable.losses.broadcast import BroadcastSpec
from loongforge.models.embodied.composable.losses.loss import _distributed_straight_through
from loongforge.models.embodied.composable.losses.protocols import (
    LossObjective, ReduceInputs, Reducer, ReducerContext, TimestepWeight, WeightInputs,
)
from loongforge.models.embodied.composable.spec import WorldModelSpec
from loongforge.models.embodied.composable.spec.batch_inputs import BatchInputs, DeclaresBatchInputs
from loongforge.models.embodied.composable.spec.pairs import keys_of, pairs, value_of
from loongforge.models.embodied.composable.streams.engine import JointAttentionEngine
from loongforge.models.embodied.composable.streams.spec import StreamSpec
from tests.embodied.unit.test_composable_blocks import tiny_spec
from tests.embodied.unit.test_composable_world_model import BATCH, fake_batch, world


@dataclass(frozen=True)
class DeclaredHook(DeclaresBatchInputs):
    """Test hook that forwards to ``fn`` and declares ``inputs``."""

    fn: Callable[..., Any]
    inputs: BatchInputs

    @property
    def batch_inputs(self) -> BatchInputs:
        return self.inputs

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)


def _non_diffusion_spec(
    *,
    losses: tuple[LossSpec, ...] | None = None,
    loss_masks: tuple[tuple[str, LossMaskSpec], ...] | None = None,
) -> WorldModelSpec:
    """Turn the shrunk fastwam topology into a pure non-diffusion model."""
    base = tiny_spec("fastwam_composable")
    group = base.attention_groups[0]
    streams: list[StreamSpec] = []
    for stream in group.streams:
        streams.append(replace(
            stream,
            needs_timestep=False,
            timestep_embed_width=None,
            token_timestep=None,
        ))
    heads: list[HeadSpec] = []
    for head in base.heads:
        # Non-diffusion heads take hidden states without timestep modulation.
        if head.name == "action_flow":
            heads.append(replace(head, needs_timestep_embedding=False))
        else:
            heads.append(replace(
                head,
                impl=replace(head.impl, params={"form": "linear"}),
                needs_timestep_embedding=False,
            ))
    if losses is None:
        losses = (
            LossSpec(
                name="action_reg",
                head="action_flow",
                objective=TokenMeanSquaredError(),
                target_key="action_target",
            ),
        )
    if loss_masks is None:
        loss_masks = (("action", LossMaskSpec("action_is_pad")),)
    return WorldModelSpec(
        model_type="non_diffusion_toy",
        geometry=base.geometry,
        attention_groups=(replace(group, streams=tuple(streams)),),
        diffusion=None,
        heads=tuple(heads),
        losses=losses,
        conditions=base.conditions,
        visibility=base.visibility,
        loss_masks=loss_masks,
        token_labels=base.token_labels,
        attention_backend=base.attention_backend,
        attention_block_size=base.attention_block_size,
    )


def test_non_diffusion_spec_runs_forward_backward_without_rng():
    """``WorldModelSpec(diffusion=None)`` trains end-to-end with zero RNG draws
    and applies stream-level ``loss_masks``."""
    spec = _non_diffusion_spec()
    model = WorldModel(spec, engine=JointAttentionEngine(backend="dense"),
                       layout=spec.build_layout())
    pad = torch.tensor([
        [False, False, True, True],
        [False, True, True, True],
    ])
    batch = fake_batch(
        tiny_spec("fastwam_composable"),
        action_target=torch.randn(BATCH, spec.geometry.action_horizon, spec.geometry.action_dim),
        action_is_pad=pad,
    )
    torch.manual_seed(123)
    state_before = torch.get_rng_state()
    loss, metrics = model(batch)
    state_after = torch.get_rng_state()
    assert torch.equal(state_before, state_after)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert "loss_action_reg" in metrics
    loss.backward()
    action_grads = [
        p.grad for name, p in model.named_parameters()
        if name.startswith("heads.action_flow.")
    ]
    assert action_grads and all(g is not None for g in action_grads)


def test_diffusion_none_is_rejected_when_any_stream_needs_timestep():
    """V5: omitting ``diffusion`` is only legal when every stream has ``needs_timestep=False``."""
    base = tiny_spec("fastwam_composable")
    with pytest.raises(ValueError, match="WorldModelSpec.diffusion is None"):
        replace(base, diffusion=None)


def test_non_diffusion_rejects_sample_and_timestep_weights():
    """``sample()`` and ``weight_of`` require a ``DiffusionSpec``."""
    base = _non_diffusion_spec()
    with pytest.raises(ValueError, match="weight_of"):
        replace(base, losses=(
            LossSpec(name="bad", head="action_flow", target_key="action_target", weight_of=Bsmntw()),
        ))
    model = WorldModel(base, engine=JointAttentionEngine(backend="dense"),
                       layout=base.build_layout())
    with pytest.raises(NotImplementedError, match="has no DiffusionSpec"):
        model.sample(fake_batch(tiny_spec("fastwam_composable")))


@pytest.mark.parametrize("on_stream", [False, True], ids=["term", "stream"])
@pytest.mark.parametrize("mask_type", ["full", "cropped", "canvas"])
def test_video_flow_mask_excludes_the_clean_prefix_once(mask_type, on_stream):
    base = tiny_spec("fastwam_composable")
    mask = LossMaskSpec("term_pad", unit="video_frame")
    assert isinstance(mask, LossMaskBuilder)
    objective = TokenMeanSquaredError(axis=2)
    reducer = SampleMean()
    if mask_type == "canvas":
        mask = VideoLossMask(base.geometry, frame_pad_key="term_pad")
        objective, reducer = MeanSquaredError(), MaskedMean()
    term = LossSpec(name="video", head="video_flow", objective=objective, loss_mask=mask, reducer=reducer)
    spec = replace(base, losses=(term,))
    if on_stream:
        spec = replace(spec, losses=(replace(term, loss_mask=None),), loss_masks=(("video", mask),))
    model = world(spec)
    # Only the middle of three supervised latent frames is valid.
    pad = torch.ones(BATCH, 9 if mask_type == "cropped" else 13, dtype=torch.bool)
    pad[:, -8:-4] = False
    batch = fake_batch(spec, term_pad=pad, image_is_pad=torch.ones(BATCH, 13, dtype=torch.bool))
    runtime = model.add_noise(batch, model.draw(batch))
    target = runtime.targets["video"]
    prediction = target + 10.0
    prediction[:, :, 2] = target[:, :, 2] + 2.0
    outputs = {"video_flow": prediction}
    value, _ = model.compute_losses(runtime, outputs, step=0, batch=batch)
    torch.testing.assert_close(value, torch.tensor(4.0))
    if on_stream:
        cached, _ = model.compute_losses(runtime, outputs, step=0)
        torch.testing.assert_close(cached, value)
    else:
        with pytest.raises(ValueError, match="batch"):
            model.compute_losses(runtime, outputs, step=0)


@pytest.mark.parametrize("on_stream", [False, True], ids=["term", "stream"])
def test_video_flow_rejects_a_shifted_subwindow_of_the_right_length(on_stream):
    base = tiny_spec("fastwam_composable")
    mask = VideoLossMask(base.geometry, "image_is_pad", frame_range=(0, 3))
    term = LossSpec(name="video", head="video_flow", loss_mask=mask, reducer=MaskedMean())
    spec = replace(base, losses=(term,))
    if on_stream:
        spec = replace(spec, losses=(replace(term, loss_mask=None),), loss_masks=(("video", mask),))
    batch = fake_batch(spec, image_is_pad=torch.zeros(BATCH, 13, dtype=torch.bool))
    with pytest.raises(ValueError, match="frame_range.*end of the flow window"):
        world(spec)(batch)


def test_loss_window_resolution_does_not_mutate_the_term_on_first_use():
    base = tiny_spec("fastwam_composable")
    mask = VideoLossMask(base.geometry, "image_is_pad", frame_range=(1, None))
    term = LossSpec(name="video", head="video_flow", loss_mask=mask, reducer=MaskedMean())
    spec = replace(base, losses=(term,))
    model = world(spec)
    before = vars(term).copy()
    model(fake_batch(spec, image_is_pad=torch.zeros(BATCH, 13, dtype=torch.bool)))
    assert vars(term) == before


def test_mask_windows_follow_the_active_loss_set():
    base = tiny_spec("fastwam_composable")
    term = LossSpec(name="video", head="video_flow", loss_mask=VideoLossMask(
        base.geometry, "image_is_pad", frame_range=(1, None)), reducer=MaskedMean())
    spec = replace(base, losses=(term, base.losses_of(head="action_flow")[0]))
    model = WorldModel(spec, engine=JointAttentionEngine(backend="dense"),
                       layout=spec.build_layout(), active_streams=("action",))
    assert "video" not in model._term_mask_windows


@pytest.mark.parametrize("on_stream", [True, False])
def test_mask_window_is_selected_per_batch_on_the_same_model(on_stream):
    seen = []

    class DynamicWindow:
        batch_keys = ("full",)

        def covers_stream(self, batch, *, frames, temporal_stride):
            return batch["full"]

        def valid(self, batch, raw, *, stream, temporal_stride):
            seen.append(raw.shape[2])
            return raw.new_ones((raw.shape[0], raw.shape[2]), dtype=torch.bool)

    mask = DynamicWindow()
    term = LossSpec(name="video", head="video_flow", objective=TokenMeanSquaredError(axis=2),
                    loss_mask=None if on_stream else mask)
    spec = replace(tiny_spec("fastwam_composable"), losses=(term,), loss_masks=(("video", mask),) if on_stream else ())
    model = world(spec)
    batch = fake_batch(spec)
    for full in (True, False):
        value, _ = model({**batch, "full": full})
        assert torch.isfinite(value)
    assert seen == [4, 3]


def test_latent_window_cannot_exceed_the_stream_without_a_clean_prefix():
    spec = tiny_spec("fastwam_composable")
    frames = spec.geometry.latent_grid[0]
    mask = VideoLossMask(spec.geometry, "image_is_pad", window_frames=frames + 1, frame_range=(1, None))
    model = world(replace(spec, loss_masks=(("video", mask),), losses=(
        LossSpec("video", head="video_flow", reducer=MaskedMean()),)))
    with pytest.raises(ValueError, match="flow window"):
        model._loss_valid_mask({}, "video", fake_batch(spec)["video"], prefix=0)


@pytest.mark.parametrize("axis", [1, 2])
@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_token_mse_ignores_nonfinite_padding_and_exposes_nonfinite_valid_tokens(axis, bad):
    values = torch.tensor([[[2.0], [bad]]]).transpose(1, axis).requires_grad_()
    target = torch.zeros_like(values)
    valid = torch.tensor([[True, False]])
    objective = TokenMeanSquaredError(axis=axis)
    loss = SampleMean()(objective, ReduceInputs(values, target, valid_mask=valid))
    assert loss.item() == 4.0
    loss.backward()
    assert values.grad.flatten().tolist() == [4.0, 0.0]
    assert not torch.isfinite(objective(values, target, valid_mask=~valid)).all()


def test_video_masks_without_a_window_keep_their_declared_scope():
    seen = []

    class Mask:
        batch_keys = ()

        def valid(self, batch, raw, *, stream, temporal_stride=1):
            seen.append(raw.shape[2])
            return None

    base = tiny_spec("fastwam_composable")
    term = LossSpec("video", head="video_flow", loss_mask=Mask())
    spec = replace(base, losses=(term,), loss_masks=(("video", Mask()),))
    world(spec)(fake_batch(spec))
    # The stream sees all four frames. The per-term override sees only the three targets.
    assert seen == [4, 3]

    class InvalidWindow(Mask):
        covers_stream = False

    with pytest.raises(ValueError, match="covers_stream must be callable"):
        replace(spec, loss_masks=(("video", InvalidWindow()),))
    with pytest.raises(TypeError, match="covers_stream must be callable"):
        replace(term, loss_mask=InvalidWindow())


def test_sample_reduction_rejects_per_frame_weights_even_for_one_sample():
    base = tiny_spec("fastwam_composable")
    term = LossSpec(name="video", head="video_flow", weight_of=Bsmntw())
    spec = replace(base, losses=(term,), loss_masks=())
    model = world(spec)
    batch = {key: value[:1] for key, value in fake_batch(spec).items()}
    runtime = model.add_noise(batch, model.draw(batch))
    outputs = {"video_flow": runtime.targets["video"] + 1}
    value, _ = model.compute_losses(runtime, outputs, step=0)
    assert value.ndim == 0
    runtime = replace(runtime, model_timesteps={"video": torch.tensor([[250.0, 500.0]])})
    with pytest.raises(ValueError, match="weight"):
        model.compute_losses(runtime, outputs, step=0)
    inputs = ReduceInputs(torch.ones(1, 1, 3), torch.zeros(1, 1, 3), weight=torch.ones(1, 2))
    with pytest.raises(ValueError, match="weight"):
        MaskedMean()(MeanSquaredError(), inputs)


@pytest.mark.parametrize("frames", (4, 16))
def test_masked_mean_uses_declared_video_frame_axis_even_when_channels_equal_frames(frames):
    class FrameWeights(TimestepWeight):
        def __call__(self, inputs: WeightInputs):
            weights = torch.ones(inputs.t.shape[0], frames)
            weights[:, 0] = 10
            return weights

    base = tiny_spec("vpp2_composable")
    term = LossSpec("video", head="video_flow", reducer=MaskedMean(), weight_of=FrameWeights(),
                    broadcast=BroadcastSpec(("frame",)))
    spec = replace(base, geometry=replace(base.geometry, num_frames=1 + 4 * (frames - 1)), losses=(term,))
    model = world(spec)
    batch = fake_batch(spec)
    runtime = model.add_noise(batch, model.draw(batch))
    target = runtime.targets["video"]
    prediction = target.clone()
    prediction[:, 0] += 1
    prediction.requires_grad_()
    loss, _ = model.compute_losses(runtime, {"video_flow": prediction}, step=0, batch=batch)
    assert target.shape[1:3] == (16, frames)
    torch.testing.assert_close(loss, torch.tensor((frames + 9) / (frames * 16)))
    grad, = torch.autograd.grad(loss, prediction)
    torch.testing.assert_close(grad[:, 0, 0], 10 * grad[:, 0, 1])
    token_term = replace(term, objective=TokenMeanSquaredError(axis=2))
    token_model = world(replace(spec, losses=(token_term,)))
    token_loss, _ = token_model.compute_losses(runtime, {"video_flow": prediction}, step=0, batch=batch)
    torch.testing.assert_close(token_loss, loss)
    with pytest.raises(ValueError, match="axis=2"):
        replace(term, objective=TokenMeanSquaredError(axis=1))
    with pytest.raises(ValueError, match="frme"):
        replace(spec, losses=(replace(term, broadcast=BroadcastSpec(("frme",))),))


class _AbsoluteError(LossObjective):
    def unreduced(self, prediction, target):
        return (prediction - target).abs()

    def __call__(self, prediction, target, *, valid_mask=None):
        assert valid_mask is None
        return self.unreduced(prediction, target).flatten(1).mean(1)


def test_sample_mean_accepts_custom_objectives():
    term = LossSpec("action", head="action_flow", objective=_AbsoluteError())
    assert term.weight_of is None
    spec = replace(tiny_spec("vpp2_composable"), losses=(term,))
    assert spec.effective_loss_mask(term) is spec.loss_mask_of("action")
    inputs = ReduceInputs(torch.full((2, 3), -2.0), torch.zeros(2, 3))
    torch.testing.assert_close(term.reducer(term.objective, inputs), torch.tensor(2.0))


def test_sample_mean_checks_custom_objective_only_for_effective_masks():
    class NoMaskedSamples(_AbsoluteError):
        def check_mask(self, mask, *, loss, stream):
            raise ValueError(f"{loss} cannot mask {stream}")

    base = tiny_spec("vpp2_composable")
    term = LossSpec("custom", head="action_flow", objective=NoMaskedSamples())
    with pytest.raises(ValueError, match="custom cannot mask action"):
        replace(base, losses=(term,))
    # No mask is inherited by an offline target on a diffusion stream.
    replace(base, losses=(replace(term, target_key="teacher"),))
    # MaskedMean consumes the mask itself and calls only the unreduced objective.
    replace(base, losses=(replace(term, reducer=MaskedMean(), loss_mask=LossMaskSpec("pad", valid_key="cells")),))


def test_custom_reducer_checks_declaration_and_effective_mask_at_construction():
    class CellMean(Reducer):
        def check(self, loss: LossSpec) -> None:
            if loss.gate is not None:
                raise ValueError(f"{loss.name} cannot gate individual samples")

        def check_mask(self, loss: LossSpec, mask: LossMaskBuilder | None, *, stream: str) -> None:
            if not isinstance(mask, LossMaskSpec) or not mask.is_cell_mask:
                raise ValueError(f"{loss.name} requires a cell mask on {stream}")

        def __call__(self, objective, inputs):
            return MaskedMean()(objective, inputs)

    base = tiny_spec("vpp2_composable")
    term = LossSpec("custom", head="action_flow", reducer=CellMean())
    with pytest.raises(ValueError, match="custom cannot gate"):
        replace(term, gate=BatchGate("enabled"))
    with pytest.raises(ValueError, match="custom requires a cell mask on action"):
        replace(base, losses=(term,))

    mask = LossMaskSpec("pad", valid_key="cells")
    spec = replace(base, losses=(term,), loss_masks=(("action", mask),))
    with pytest.raises(ValueError, match="custom requires a cell mask on action"):
        replace(spec, losses=(replace(term, target_key="teacher"),))
    explicit = replace(term, target_key="teacher", loss_mask=mask)
    model = world(replace(base, losses=(explicit,)))
    batch = fake_batch(base)
    target = torch.zeros_like(batch["action"])
    cells = torch.ones_like(target, dtype=torch.bool)
    cells[:, :, -1] = False
    prediction = torch.ones_like(target)
    prediction[:, :, -1] = 100.0
    runtime = model.add_noise(batch, model.draw(batch))
    value, _ = model.compute_losses(
        runtime, {"action_flow": prediction}, step=0, batch={"teacher": target, "cells": cells},
    )
    torch.testing.assert_close(value, torch.tensor(1.0))


def test_sample_mean_applies_declared_weight_once():
    class DoubleWeight(TimestepWeight):
        def __call__(self, inputs: WeightInputs):
            return torch.full_like(inputs.t, 2.0)

    base = tiny_spec("fastwam_composable")
    term = LossSpec("video", head="video_flow", weight_of=DoubleWeight())
    model = world(replace(base, losses=(term,), loss_masks=()))
    batch = fake_batch(model.spec)
    runtime = model.add_noise(batch, model.draw(batch))
    outputs = {"video_flow": runtime.targets["video"] + 1}
    value, _ = model.compute_losses(runtime, outputs, step=0)
    torch.testing.assert_close(value, torch.tensor(2.0))


def test_declared_weight_cannot_silently_disable_weighting():
    class MissingWeight(TimestepWeight):
        def __call__(self, inputs: WeightInputs):
            return None

    term = LossSpec("action", head="action_flow", weight_of=MissingWeight())
    model = world(replace(tiny_spec("vpp2_composable"), losses=(term,)))
    batch = fake_batch(model.spec)
    runtime = model.add_noise(batch, model.draw(batch))
    with pytest.raises(TypeError, match="action.*weight_of must return a Tensor"):
        model.compute_losses(runtime, {"action_flow": runtime.targets["action"]}, step=0, batch=batch)


@pytest.mark.parametrize("numerator", (1.0, 1.0e38))
def test_global_mean_is_exact_when_one_of_four_ranks_has_all_valid_cells(numerator):
    total = torch.tensor(numerator)
    count = torch.tensor(3.0)
    for contribution in (numerator, 0.0):
        local = torch.tensor(contribution, requires_grad=True)
        result = _distributed_straight_through(local, total, count, 4)
        torch.testing.assert_close(result, total / count, atol=0, rtol=0)
        grad, = torch.autograd.grad(result, local)
        torch.testing.assert_close(grad, 4 / count, atol=0, rtol=0)


def test_sample_mean_accumulates_gated_fp16_values_in_fp32():
    pred = torch.full((2, 1), 40000.0, dtype=torch.float16, requires_grad=True)
    inputs = ReduceInputs(pred, torch.zeros_like(pred), active=torch.ones(2, dtype=torch.bool))
    value = SampleMean()(_AbsoluteError(), inputs)
    torch.testing.assert_close(value, torch.tensor(40000.0))
    grad, = torch.autograd.grad(value, pred)
    torch.testing.assert_close(grad, torch.full_like(pred, 0.5))


def test_reducer_selects_sample_or_token_denominator_for_the_same_objective():
    term = LossSpec(name="action", head="action_flow", objective=TokenMeanSquaredError())
    assert isinstance(term.reducer, SampleMean)
    prediction = torch.tensor([[[1.0], [20.0]], [[3.0], [3.0]]], requires_grad=True)
    inputs = ReduceInputs(
        prediction, torch.zeros_like(prediction), weight=torch.tensor([2.0, 1.0]),
        valid_mask=torch.tensor([[True, False], [True, True]]),
    )
    # Sample weights multiply the errors but do not change either denominator.
    sample = term.reducer(term.objective, inputs)
    token = MaskedMean()(term.objective, inputs)
    torch.testing.assert_close(sample, torch.tensor((2.0 + 9.0) / 2))
    torch.testing.assert_close(token, torch.tensor((2.0 + 9.0 + 9.0) / 3))
    sample_grad, = torch.autograd.grad(sample, prediction)
    token_grad, = torch.autograd.grad(token, prediction)
    torch.testing.assert_close(sample_grad[..., 0], torch.tensor([[2.0, 0.0], [1.5, 1.5]]))
    torch.testing.assert_close(token_grad[..., 0], torch.tensor([[4.0 / 3, 0.0], [2.0, 2.0]]))


def test_target_key_and_per_term_loss_mask_override_stream_mask():
    """``LossSpec.target_key`` reads directly from batch and ``LossSpec.loss_mask``
    takes precedence over stream-level ``WorldModelSpec.loss_masks``."""
    base = tiny_spec("vpp2_composable")
    losses = (
        LossSpec(name="video_flow", head="video_flow", enabled=False),
        LossSpec(
            name="aux_action",
            head="action_flow",
            objective=TokenMeanSquaredError(),
            target_key="teacher_action",
            loss_mask=LossMaskSpec("aux_is_pad"),
        ),
    )
    spec = replace(base, losses=losses)
    model = world(spec)
    horizon = spec.geometry.action_horizon
    dim = spec.geometry.action_dim
    teacher = torch.zeros(BATCH, horizon, dim)
    aux_pad = torch.tensor([[False, False, True, True], [False, True, True, True]])
    # Stream-level mask marks everything padded; per-term mask must win.
    stream_pad = torch.ones(BATCH, horizon, dtype=torch.bool)
    batch = fake_batch(spec, teacher_action=teacher, aux_is_pad=aux_pad, action_is_pad=stream_pad)
    runtime = model.add_noise(batch, model.draw(batch))
    pred = torch.ones(BATCH, horizon, dim)
    pred[:, 2:, :] = 100.0
    pred[1, 1:, :] = 100.0
    outputs = {
        "video_flow": torch.zeros_like(runtime.targets["video"]),
        "action_flow": pred,
    }
    loss, metrics = model.compute_losses(runtime, outputs, step=0, batch=batch)
    # Every unmasked element has pred=1, teacher=0 -> MSE == 1.0 exactly.
    assert torch.allclose(metrics["loss_aux_action"], torch.tensor(1.0))
    assert torch.allclose(loss, torch.tensor(1.0))

    # Missing target_key fails loudly with KeyError naming the key.
    batch_missing = {k: v for k, v in batch.items() if k != "teacher_action"}
    with pytest.raises(KeyError, match="teacher_action"):
        model.compute_losses(runtime, outputs, step=0, batch=batch_missing)


def test_batch_gate_and_timestep_gate_preserve_grad_when_all_false():
    """``LossSpec.gate`` averages active samples, logs detached ``loss_<name>_active``,
    and keeps parameter gradients alive when the whole micro-batch is gated off."""
    base = tiny_spec("vpp2_composable")
    losses = (
        LossSpec(name="video_flow", head="video_flow", enabled=False),
        LossSpec(
            name="action_flow",
            head="action_flow",
            objective=MeanSquaredError(),
            gate=BatchGate("has_real_action"),
        ),
    )
    spec = replace(base, losses=losses)
    model = world(spec)

    # 1. Partial activation: only sample 0 is active.
    batch = fake_batch(spec, has_real_action=torch.tensor([True, False]))
    runtime = model.add_noise(batch, model.draw(batch))
    target = runtime.targets["action"]
    pred = target.clone().detach().requires_grad_(True)
    with torch.no_grad():
        pred[0].add_(2.0)   # error^2 = 4.0
        pred[1].add_(10.0)  # gated out
    outputs = {
        "video_flow": torch.zeros_like(runtime.targets["video"]),
        "action_flow": pred,
    }
    loss, metrics = model.compute_losses(runtime, outputs, step=0, batch=batch)
    assert torch.allclose(loss, torch.tensor(4.0))
    assert metrics["loss_action_flow_active"].ndim == 0
    assert not metrics["loss_action_flow_active"].requires_grad
    assert torch.allclose(metrics["loss_action_flow_active"], torch.tensor(0.5))
    with pytest.raises(ValueError, match="gate requires the encoded batch"):
        model.compute_losses(runtime, outputs, step=0)

    # 2. All-False micro-batch: exact 0.0 loss, but grad_fn stays attached (DDP/FSDP safe).
    batch_none = fake_batch(spec, has_real_action=torch.tensor([False, False]))
    # A full FP16 sum would overflow before the graph-preserving zero is added.
    pred_zero = torch.full_like(target, 2000.0, dtype=torch.float16, requires_grad=True)
    outputs_zero = {
        "video_flow": torch.zeros_like(runtime.targets["video"]),
        "action_flow": pred_zero,
    }
    loss_zero, metrics_zero = model.compute_losses(
        runtime, outputs_zero, step=0, batch=batch_none)
    assert loss_zero.item() == 0.0
    assert loss_zero.requires_grad
    assert metrics_zero["loss_action_flow_active"].item() == 0.0
    loss_zero.backward()
    assert pred_zero.grad is not None and torch.equal(pred_zero.grad, torch.zeros_like(pred_zero))

    # 3. Timestep-based custom gate (no batch keys).
    t_spec = replace(base, losses=(
        LossSpec(name="video_flow", head="video_flow", enabled=False),
        LossSpec(
            name="action_flow",
            head="action_flow",
            objective=MeanSquaredError(),
            gate=TimestepThresholdGate(stream="action", max_timestep=500.0),
        ),
    ))
    t_model = world(t_spec)
    runtime_t = replace(
        runtime,
        model_timesteps={**runtime.model_timesteps, "action": torch.tensor([200.0, 800.0])},
    )
    loss_t, metrics_t = t_model.compute_losses(runtime_t, outputs, step=0, batch=batch_none)
    assert torch.allclose(loss_t, torch.tensor(4.0))
    assert torch.allclose(metrics_t["loss_action_flow_active"], torch.tensor(0.5))


@pytest.mark.parametrize("reducer", (SampleMean(), MaskedMean()))
def test_gate_excludes_overflow_and_logs_zero_for_an_empty_batch(reducer):
    base = tiny_spec("vpp2_composable")
    term = LossSpec(name="gated", head="action_flow", gate=BatchGate("enabled"), target_key="label", reducer=reducer)
    model = world(replace(base, losses=(term,)))
    batch = fake_batch(base)
    runtime = model.add_noise(batch, model.draw(batch))
    # The first prediction is finite, but its squared error overflows FP32.
    for enabled, expected, fraction, gradient in (
        ([False, True], 9.0, 0.5, [0.0, 6.0]),
        ([False, False], 0.0, 0.0, [0.0, 0.0]),
        ([], 0.0, 0.0, []),
    ):
        prediction = torch.tensor([[1e20], [3.0]])[:len(enabled)].requires_grad_()
        data = {"enabled": torch.tensor(enabled, dtype=torch.bool), "label": torch.zeros_like(prediction)}
        value, metrics = model.compute_losses(runtime, {"action_flow": prediction}, step=0, batch=data)
        assert value.item() == expected
        assert metrics["loss_gated_active"].item() == fraction
        grad, = torch.autograd.grad(value, prediction)
        assert torch.equal(grad[:, 0], torch.tensor(gradient))


@pytest.mark.parametrize("requires_grad", (False, True))
def test_custom_reducer_must_return_scalar_and_gated_heads_stay_connected(requires_grad):
    @dataclass(frozen=True)
    class FixedReducer(Reducer):
        result: torch.Tensor | None

        def __call__(self, objective, inputs):
            return self.result

    base = tiny_spec("vpp2_composable")
    term = LossSpec(name="custom", head="action_flow", gate=BatchGate("enabled"),
                    reducer=FixedReducer(torch.tensor(0.0, requires_grad=requires_grad)))
    model = world(replace(base, losses=(term,)))
    batch = fake_batch(base, enabled=torch.zeros(BATCH, dtype=torch.bool))
    runtime = model.add_noise(batch, model.draw(batch))
    prediction = torch.full_like(runtime.targets["action"], 2000.0, dtype=torch.float16, requires_grad=True)
    outputs = {"action_flow": prediction}
    value, _ = model.compute_losses(runtime, outputs, step=0, batch=batch)
    assert value.item() == 0
    grad, = torch.autograd.grad(value, prediction)
    assert torch.count_nonzero(grad) == 0

    bad = replace(term, reducer=FixedReducer(prediction))
    with pytest.raises(ValueError, match="custom.*scalar"):
        world(replace(base, losses=(bad,))).compute_losses(runtime, outputs, step=0, batch=batch)
    missing = replace(term, reducer=FixedReducer(None))
    with pytest.raises(TypeError, match="custom.*scalar Tensor.*NoneType"):
        world(replace(base, losses=(missing,))).compute_losses(runtime, outputs, step=0, batch=batch)


def test_reducer_chooses_unreduced_error_and_per_frame_weights():
    """``LossSpec.reducer`` multiplies per-frame ``[B, F]`` weights before collapsing frames."""
    seen: dict[str, object] = {}

    class PerFrameReducer(Reducer):
        def __call__(self, objective, inputs: ReduceInputs):
            if inputs.valid_mask is not None or inputs.active is not None:
                raise ValueError("PerFrameReducer only supports unmasked frames and active samples")
            error = objective.unreduced(inputs.prediction, inputs.target)
            weight = inputs.weight
            seen["error_shape"] = tuple(error.shape)
            seen["weight_shape"] = None if weight is None else tuple(weight.shape)
            seen["has_layout"] = inputs.layout is not None
            # error is [B, C, F, H, W]; collapse non-frame axes then multiply [B, F] weight.
            per_frame = error.mean(dim=(1, 3, 4))
            assert weight is not None
            return (per_frame * weight).mean()

    class PerFrameWeight(TimestepWeight):
        def __call__(self, inputs: WeightInputs):
            return inputs.t

    base = tiny_spec("vpp2_composable")
    losses = (
        LossSpec(
            name="video_flow",
            head="video_flow",
            objective=MeanSquaredError(),
            broadcast=BroadcastSpec(axes=("frame",)),
            weight_of=PerFrameWeight(),
            reducer=PerFrameReducer(),
        ),
        LossSpec(name="action_flow", head="action_flow", enabled=False),
    )
    spec = replace(base, losses=losses)
    model = world(spec)
    batch = fake_batch(spec)
    runtime = model.add_noise(batch, model.draw(batch))
    frames = runtime.targets["video"].shape[2]
    frame_weights = torch.arange(1, frames + 1, dtype=torch.float32).unsqueeze(0).expand(BATCH, -1)
    runtime = replace(
        runtime,
        model_timesteps={**runtime.model_timesteps, "video": frame_weights},
    )
    target = runtime.targets["video"]
    # Frame f has squared error (f + 1)^2, weight (f + 1) -> product (f + 1)^3.
    pred = target.clone()
    for f in range(frames):
        pred[:, :, f] += float(f + 1)
    outputs = {
        "video_flow": pred,
        "action_flow": torch.zeros_like(runtime.targets["action"]),
    }
    loss, _ = model.compute_losses(runtime, outputs, step=0, batch=batch)
    expected = torch.tensor([(f + 1) ** 3 for f in range(frames)], dtype=torch.float32).mean()
    assert seen["error_shape"] == tuple(target.shape)
    assert seen["weight_shape"] == (BATCH, frames)
    assert seen["has_layout"] is True
    assert torch.allclose(loss, expected)


def test_one_hook_cannot_declare_two_dtype_policies_for_a_key():
    hook = DeclaredHook(tuple, (("count", None), ("count", torch.bool)))
    with pytest.raises(ValueError, match="count.*None.*torch.bool"):
        replace(tiny_spec("vpp2_composable"), attention_masks=hook)


@pytest.fixture
def pooled_mean() -> PooledMaskedMean:
    return PooledMaskedMean(
        dim_weight_key="dim_weight", sample_weight_key="sample_weight",
        weighted_cells_key="policy", pool_key="membership", pool_count_key="count",
    )


def test_spec_collects_batch_input_policies_and_target_keys(pooled_mean):
    base = tiny_spec("vpp2_composable")
    reducer = pooled_mean
    noiser = partial(lambda batch, raw, *, key: batch.get(key), key="aux_is_pad")
    spec = replace(
        base,
        losses=(
            LossSpec(
                name="action_flow",
                head="action_flow",
                objective=TokenMeanSquaredError(),
                loss_mask=LossMaskSpec("aux_is_pad"),
                gate=BatchGate("has_real_action"),
            ),
            LossSpec(
                name="teacher",
                head="action_flow",
                target_key="teacher_action",
                enabled=False,
                reducer=reducer,
            ),
        ),
        attention_masks=DeclaredHook(
            lambda batch, spec, layout, clean_streams: (None, {}),
            (("context_mask", torch.bool), ("memory_pad", torch.bool)),
        ),
        diffusion=replace(base.diffusion, stream_noising=(
            ("action", StreamNoising(
                value_mask=DeclaredHook(noiser, (("aux_is_pad", torch.bool), ("canvas", torch.bool))),
            )),
        )),
    )

    assert spec.batch_inputs == (
        ("action_is_pad", torch.bool),
        ("action_terminal_mask", torch.bool),
        ("aux_is_pad", torch.bool),
        ("has_real_action", torch.bool),
        ("dim_weight", torch.float32),
        ("sample_weight", torch.float32),
        ("policy", torch.bool),
        ("membership", torch.bool),
        ("count", None),
        ("context_mask", torch.bool),
        ("memory_pad", torch.bool),
        ("canvas", torch.bool),
    )
    assert spec.target_keys == ("teacher_action",)
    with pytest.raises(TypeError):
        spec.batch_inputs[0] = ("count", torch.bool)

    gated, loss = spec.losses
    updated = replace(spec, losses=(gated, replace(
        loss, reducer=replace(reducer, dim_weight_key="renamed"), target_key="new_teacher",
    ),))
    assert value_of(updated.batch_inputs, "renamed") == torch.float32
    assert "dim_weight" not in keys_of(updated.batch_inputs) and "dim_weight" in keys_of(spec.batch_inputs)
    assert updated.target_keys == ("new_teacher",)

    def bare_attention(batch, spec, layout, clean_streams):
        return None, {}

    bare_spec = replace(
        spec,
        losses=(gated, replace(loss, reducer=MaskedMean())),
        attention_masks=bare_attention,
        diffusion=replace(base.diffusion, stream_noising=(("action", StreamNoising(value_mask=noiser)),)),
    )
    assert keys_of(bare_spec.batch_inputs) == (
        "action_is_pad", "action_terminal_mask", "aux_is_pad", "has_real_action", "context_mask",
    )
    mask = torch.tensor([False, True])
    assert spec.diffusion.noising_for("action").value_mask({"aux_is_pad": mask}, mask) is mask


def test_explicit_targets_take_precedence_over_legacy_masks_at_construction():
    base = tiny_spec("vpp2_composable")
    loss = LossSpec(name="first", head="action_flow", target_key="teacher", loss_mask=LossMaskSpec("teacher"))
    other = replace(loss, name="second", target_key="context_mask")
    spec = replace(base, losses=(loss, other, replace(loss, name="third")))
    assert spec.target_keys == ("teacher", "context_mask")
    assert set(spec.target_keys).isdisjoint(keys_of(spec.batch_inputs))
    updated = replace(spec, losses=(replace(loss, target_key="new_target"),))
    assert updated.target_keys == ("new_target",)
    assert value_of(updated.batch_inputs, "teacher") == torch.bool
    assert value_of(updated.batch_inputs, "context_mask") == torch.bool
    hook = DeclaredHook(lambda *args: None, (("teacher", torch.bool),))
    with pytest.raises(ValueError, match="teacher.*attention_masks.*target_key"):
        replace(spec, attention_masks=hook)


@pytest.mark.parametrize("dtype", (torch.float32, None))
def test_batch_input_conflict_with_stream_mask_names_both_sources(dtype):
    base = tiny_spec("vpp2_composable")
    hook = DeclaredHook(lambda *args: None, (("action_is_pad", dtype),))
    with pytest.raises(ValueError, match="action_is_pad.*loss_masks.*attention_masks"):
        replace(base, attention_masks=hook)


def test_batch_input_conflict_from_aliased_reducer_keys(pooled_mean):
    base = tiny_spec("vpp2_composable")
    reducer = replace(pooled_mean, dim_weight_key="shared", pool_count_key="shared")
    loss = LossSpec(name="action_flow", head="action_flow", reducer=reducer)
    with pytest.raises(ValueError, match="shared.*torch.float32.*action_flow.*None"):
        replace(base, losses=(loss,), loss_masks=())


@pytest.mark.parametrize("source", ("trainer step", "stream", "condition", "target_key"))
def test_hook_batch_inputs_cannot_claim_keys_with_existing_encoding(source):
    base = tiny_spec("vpp2_composable")
    keys = {
        "trainer step": "global_step",
        "stream": base.stream("action").batch_key,
        "condition": next(cond.source_key for cond in base.conditions if cond.enabled),
        "target_key": "teacher_action",
    }
    key = keys[source]
    hook = DeclaredHook(lambda *args: None, ((key, None),))
    loss = LossSpec(name="action_flow", head="action_flow", target_key="teacher_action")
    with pytest.raises(ValueError, match=f"batch input {key!r}.*attention_masks.*{source}"):
        replace(base, losses=(loss,), attention_masks=hook)


@pytest.mark.parametrize("key", ["global_step", "action", "context"])
def test_masks_and_gates_cannot_overwrite_encoded_batch_keys(key):
    base = tiny_spec("vpp2_composable")
    for change in (
        dict(loss_mask=LossMaskSpec("pad", valid_key=key), objective=MeanSquaredError(), reducer=MaskedMean()),
        dict(gate=BatchGate(key)),
        dict(target_key=key),
    ):
        with pytest.raises(ValueError, match=f"{key}.*reserved"):
            replace(base, losses=(replace(base.losses[1], **change),))
    conditions = tuple(replace(c, mask_key=key) if c.name == "text" else c for c in base.conditions)
    with pytest.raises(ValueError, match=f"{key}.*reserved"):
        replace(base, conditions=conditions)


def test_loss_spec_and_gate_validation_errors():
    """Invalid ``target_key``, ``target_fn``, ``loss_mask`` or gate arguments fail."""
    with pytest.raises(ValueError, match="requires a reducer"):
        LossSpec(name="x", head="h", broadcast=BroadcastSpec(axes=("frame",)))
    with pytest.raises(TypeError, match="reducer"):
        LossSpec(name="x", head="h", reducer=None)
    for field in ("objective", "gate", "weight_of", "reducer"):
        with pytest.raises(TypeError, match=field):
            LossSpec(name="x", head="h", **{field: lambda *args: None})
    with pytest.raises(ValueError, match="target_key"):
        LossSpec(name="x", head="h", target_key="")
    with pytest.raises(TypeError, match="target_fn"):
        LossSpec(name="x", head="h", target_fn="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mutually exclusive"):
        LossSpec(name="x", head="h", target_key="y", target_fn=lambda b, c, s: c["video"])
    with pytest.raises(TypeError, match="LossMaskBuilder"):
        LossSpec(name="x", head="h", loss_mask="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="BatchGate.key"):
        BatchGate("")
    with pytest.raises(ValueError, match="TimestepThresholdGate.stream"):
        TimestepThresholdGate("", 500.0)
    with pytest.raises(ValueError, match="TimestepThresholdGate.max_timestep"):
        TimestepThresholdGate("video", float("nan"))


def test_loss_spec_accepts_custom_loss_mask_protocol():
    """Any object implementing ``LossMaskBuilder`` works on ``LossSpec.loss_mask``."""

    @dataclass(frozen=True)
    class _FirstHalfMask:
        batch_keys: tuple[str, ...] = ("custom_flag",)

        def valid(self, batch, raw, *, stream, temporal_stride=1):
            assert stream == "action"
            mask = torch.zeros(raw.shape[:2], dtype=torch.bool, device=raw.device)
            mask[:, : raw.shape[1] // 2] = True
            return mask

    base = tiny_spec("vpp2_composable")
    spec = replace(
        base,
        losses=(
            LossSpec(
                name="action_custom",
                head="action_flow",
                objective=TokenMeanSquaredError(axis=1),
                loss_mask=_FirstHalfMask(),
            ),
        ),
    )
    model = world(spec)
    batch = fake_batch(spec)
    runtime = model.add_noise(batch, model.draw(batch))
    pred = runtime.targets["action"].clone()
    pred[:, pred.shape[1] // 2 :] += 100.0
    loss, _ = model.compute_losses(runtime, {"action_flow": pred}, step=0, batch=batch)
    assert float(loss) == 0.0


def test_loss_spec_target_fn_derives_target_from_clean_streams():
    """``LossSpec.target_fn`` derives a supervision target in ``add_noise``."""
    base = tiny_spec("vpp2_composable")
    spec = replace(
        base,
        losses=(
            LossSpec(
                name="action_scaled",
                head="action_flow",
                target_fn=lambda batch, clean, s: clean["action"] * 2.0,
            ),
        ),
    )
    model = world(spec)
    batch = fake_batch(spec)
    runtime = model.add_noise(batch, model.draw(batch))
    assert torch.equal(runtime.derived_targets["action_scaled"], batch["action"] * 2.0)
    with pytest.raises(KeyError, match="action_scaled.*derived_targets"):
        model.compute_losses(replace(runtime, derived_targets={}), {"action_flow": batch["action"]}, step=0)


@pytest.mark.parametrize("diffusion", [False, True])
def test_target_fn_must_return_a_tensor_during_add_noise(diffusion):
    loss = LossSpec(name="scaled", head="action_flow", target_fn=lambda *args: None)
    spec = (replace(tiny_spec("vpp2_composable"), losses=(loss,)) if diffusion
            else _non_diffusion_spec(losses=(loss,)))
    model = world(spec)
    batch = fake_batch(spec)
    with pytest.raises(TypeError, match=r"scaled.*target_fn.*Tensor.*NoneType"):
        model.add_noise(batch, model.draw(batch))


def test_undeclared_derived_target_cannot_override_flow_or_head_targets():
    loss = LossSpec(name="action", head="action_flow")
    spec = replace(tiny_spec("vpp2_composable"), losses=(loss,))
    model = world(spec)
    batch = fake_batch(spec)
    runtime = model.add_noise(batch, model.draw(batch))
    flow = runtime.targets["action"]
    stale = replace(runtime, derived_targets={"action": flow + 5})
    outputs = {"action_flow": flow}
    total, _ = model.compute_losses(stale, outputs, step=0, batch=batch)
    assert total == 0
    override = replace(stale, targets={**stale.targets, "action_flow": flow + 3})
    total, _ = model.compute_losses(override, outputs, step=0, batch=batch)
    torch.testing.assert_close(total, flow.new_tensor(9.0))


def test_derived_target_can_declare_a_batch_input_on_the_wan_shell():
    from test_composable_gate import make_shell, pixel_batch

    base = tiny_spec("vpp2_composable")
    target = DeclaredHook(
        lambda batch, clean, spec: clean["action"] * batch["scale"],
        (("scale", torch.float32),),
    )
    loss = LossSpec(name="action_scaled", head="action_flow", target_fn=target)
    shell = make_shell(replace(base, losses=(loss,)))
    encoded = shell.encode_batch({**pixel_batch(shell), "scale": torch.tensor(2, dtype=torch.int32)})
    runtime = shell.core.add_noise(encoded, shell.core.draw(encoded))
    assert encoded["scale"].dtype == torch.float32
    assert torch.equal(runtime.derived_targets["action_scaled"], encoded["action"] * 2)


def test_frame_delta_target_orders_patches_and_checks_window():
    spec = tiny_spec("vpp2_composable")
    video = torch.arange(32, dtype=torch.float32).square().reshape(1, 2, 4, 2, 2)
    delta = FrameDeltaTarget(stream="video", frame_start=1)({}, {"video": video}, spec)
    assert delta.shape == (1, 2, 8)
    expected_f0 = (video[:, :, 2] - video[:, :, 1]).reshape(1, 8)
    expected_f1 = (video[:, :, 3] - video[:, :, 2]).reshape(1, 8)
    assert torch.equal(delta[:, 0], expected_f0)
    assert torch.equal(delta[:, 1], expected_f1)
    with pytest.raises(ValueError, match="at least 2 frames"):
        FrameDeltaTarget(stream="video", frame_start=3)({}, {"video": video}, spec)
    with pytest.raises(ValueError, match="FrameDeltaTarget.stream"):
        FrameDeltaTarget(stream="")
    with pytest.raises(ValueError, match="FrameDeltaTarget.frame_start"):
        FrameDeltaTarget(frame_start=-1)


def test_pooled_masked_mean_rejects_gates_and_per_unit_weights(pooled_mean):
    loss = LossSpec("pooled", head="action_flow", reducer=pooled_mean)
    with pytest.raises(ValueError, match="pooled.*gate.*PooledMaskedMean"):
        replace(loss, gate=BatchGate("enabled"), enabled=False)
    with pytest.raises(ValueError, match="pooled.*broadcast.*PooledMaskedMean"):
        replace(loss, broadcast=BroadcastSpec(("frame",)))

    # Direct reducer calls can bypass LossSpec construction.
    inputs = ReduceInputs(torch.ones(2, 3, 4), torch.zeros(2, 3, 4))
    with pytest.raises(ValueError, match="pool membership"):
        pooled_mean(loss.objective, replace(inputs, active=torch.ones(2, dtype=torch.bool)))
    with pytest.raises(ValueError, match="per-sample"):
        pooled_mean(loss.objective, replace(inputs, weight_axes=("frame",)))


def test_zero_pool_columns_match_omitted_membership_and_gradients(pooled_mean):
    x = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3).requires_grad_()
    empty = torch.empty(2, 0, dtype=torch.bool)

    def reduce(batch):
        inputs = ReduceInputs(x, torch.zeros_like(x), context=ReducerContext(batch=batch))
        return pooled_mean(MeanSquaredError(), inputs)

    ref = reduce({"count": 0})
    actual = reduce({"count": 0, "membership": empty})
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(torch.autograd.grad(actual, x)[0], torch.autograd.grad(ref, x)[0])
    for invalid in ({}, {"count": 1}, {"count": 0, "policy": torch.ones(2, dtype=torch.bool)}):
        with pytest.raises(ValueError, match="membership"):
            reduce({**invalid, "membership": empty})


def test_pooled_masked_mean_reads_configured_pool_count(pooled_mean):
    objective = MeanSquaredError()

    def inputs(batch):
        return ReduceInputs(torch.ones(2, 3, 4), torch.zeros(2, 3, 4), context=ReducerContext(batch=batch))

    with pytest.raises(ValueError, match="count"):
        pooled_mean(objective, inputs({"count": True}))
    for count in (0, 2):
        out = pooled_mean(objective, inputs({"count": count, "policy": torch.tensor([False, False])}))
        torch.testing.assert_close(out, torch.tensor(1.0))
        with pytest.raises(ValueError, match="membership"):
            pooled_mean(objective, inputs({"count": count, "policy": torch.tensor([True, False])}))


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("has_valid_cell", (True, False))
def test_masked_reducers_exclude_overflowed_padding(pooled_mean, dtype, has_valid_cell):
    # The input is finite but its squared error overflows even in FP32.
    prediction = torch.tensor([[[1e20], [3.0]]], dtype=dtype, requires_grad=True)
    valid_mask = torch.tensor([[[False], [has_valid_cell]]])
    for reducer, batch in (
        (MaskedMean(), {}),
        (pooled_mean, {}),
        (pooled_mean, {"membership": torch.tensor([[True, False]])}),
    ):
        inputs = ReduceInputs(
            prediction, torch.zeros_like(prediction), valid_mask=valid_mask, context=ReducerContext(batch=batch),
        )
        value = reducer(MeanSquaredError(), inputs)
        torch.testing.assert_close(value, torch.tensor(9.0 if has_valid_cell else 0.0))
        grad, = torch.autograd.grad(value, prediction)
        torch.testing.assert_close(grad, torch.tensor([[[0.0], [6.0 if has_valid_cell else 0.0]]], dtype=dtype))


def test_masked_mean_rejects_a_shared_batch_row():
    prediction = torch.ones(2, 3, 4)
    inputs = ReduceInputs(prediction, torch.zeros_like(prediction), valid_mask=torch.ones(1, 3, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="loss mask shape"):
        MaskedMean()(MeanSquaredError(), inputs)


def test_masked_means_keep_noncontiguous_error_reduction_order(pooled_mean):
    generator = torch.Generator().manual_seed(1)
    prediction = torch.randn(3, 32, 7, generator=generator).transpose(1, 2)
    valid = torch.rand(3, 7, 32, generator=generator) > 0.5
    inputs = ReduceInputs(prediction, torch.zeros_like(prediction), valid_mask=valid)
    counted = prediction.square() * valid
    expected = counted.sum() / valid.sum()
    per_sample = counted.sum((1, 2)) / valid.sum((1, 2))
    torch.testing.assert_close(MaskedMean()(MeanSquaredError(), inputs), expected, rtol=0, atol=0)
    torch.testing.assert_close(pooled_mean(MeanSquaredError(), inputs), per_sample.mean(), rtol=0, atol=0)


def test_pooled_masked_mean_combines_weights_only_on_unpooled_rows(pooled_mean):
    prediction = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]], requires_grad=True)
    batch = {
        "dim_weight": torch.tensor([[2.0, 1.0], [2.0, 4.0]]),
        "sample_weight": torch.tensor([3.0, 2.0]),
        "membership": torch.tensor([[False, False], [False, True]]),
        "count": 2,
    }
    inputs = ReduceInputs(prediction, torch.zeros_like(prediction), context=ReducerContext(batch=batch))
    # The first row contributes (2 + 4) / 2 * 3. The second pool contributes (18 + 64) / (1 + 2).
    result = pooled_mean(MeanSquaredError(), inputs)
    torch.testing.assert_close(result, torch.tensor((9.0 + 82.0 / 3.0) / 2.0))
    grad, = torch.autograd.grad(result, prediction)
    torch.testing.assert_close(grad, torch.tensor([[[3.0, 3.0]], [[2.0, 16.0 / 3.0]]]))
    override = replace(pooled_mean, nonunit_sample_overrides_dim=True)
    torch.testing.assert_close(override(MeanSquaredError(), inputs), torch.tensor((7.5 + 82.0 / 3.0) / 2.0))


def test_video_loss_mask_latent_patch_defaults_and_validation():
    """``VideoLossMask`` folds causal frame padding and projects optional canvas masks."""
    spec = tiny_spec("fastwam_composable")
    geo = spec.geometry
    frames, h, w = geo.latent_grid
    default_mask = VideoLossMask(geo, frame_pad_key="padding")
    assert isinstance(default_mask, LossMaskBuilder)
    assert default_mask.resolved_window_frames == frames and default_mask.batch_keys == ("padding",)
    longer = replace(geo, num_frames=geo.num_frames + geo.vae_temporal_stride)
    assert replace(default_mask, geometry=longer).resolved_window_frames == frames + 1
    explicit = replace(default_mask, window_frames=frames)
    assert replace(explicit, geometry=longer).resolved_window_frames == frames
    raw_full = torch.zeros(2, geo.latent_channels, frames, h, w)
    assert default_mask.valid({}, raw_full, stream="video_flow", temporal_stride=geo.vae_temporal_stride) is None
    sub_mask = VideoLossMask(geo, "image_is_pad", frame_range=(1, None))
    assert sub_mask.valid({}, raw_full[:, :, 1:], stream="video_flow", temporal_stride=geo.vae_temporal_stride) is None
    pad_all = torch.zeros(2, 1 + geo.vae_temporal_stride * (frames - 1), dtype=torch.bool)
    sub_valid = sub_mask.valid(
        {"image_is_pad": pad_all}, raw_full[:, :, 1:], stream="video_flow", temporal_stride=geo.vae_temporal_stride,
    )
    assert sub_valid.shape == raw_full[:, :, 1:].shape and sub_valid.all()

    patch_mask = VideoLossMask(geo, "padding", window_frames=frames, frame_range=(-1, None),
                                   canvas_key="canvas", output="patch")
    pixel = torch.ones(2, h * 2, w * 2, dtype=torch.bool)
    pixel[0, h:, :] = False
    raw_patch = torch.zeros(2, geo.tokens_per_frame, 4)
    out = patch_mask.valid(
        {"canvas": pixel}, raw_patch,
        stream="semantic_future", temporal_stride=geo.vae_temporal_stride,
    )
    assert out.shape == (2, geo.tokens_per_frame)
    assert out[1].all() and not out[0].all()
    assert patch_mask.valid({}, torch.zeros(2, geo.tokens_per_frame), stream="s") is None

    with pytest.raises(ValueError, match="distinct"):
        VideoLossMask(geo, frame_pad_key="same", canvas_key="same")
    with pytest.raises(ValueError, match="frame_range"):
        VideoLossMask(geo, "padding", frame_range=(1,))
    with pytest.raises(ValueError, match="selects no frames"):
        VideoLossMask(geo, "padding", window_frames=2, frame_range=(2, 2))
    with pytest.raises(ValueError, match="latent loss mask expects"):
        default_mask.valid({}, torch.zeros(2, geo.latent_channels, frames + 1, h, w), stream="video_flow")
    with pytest.raises(ValueError, match="patch loss mask expects"):
        patch_mask.valid({}, torch.zeros(2, geo.tokens_per_frame + 1, 4), stream="semantic_future")


def test_reducer_context_forwards_per_step_batch_and_group():
    """``WorldModel`` passes a typed ``ReducerContext`` with each step's batch and DP group."""
    seen: list[ReducerContext] = []

    class RecordingReducer(Reducer):
        def __call__(self, objective, inputs):
            assert isinstance(inputs, ReduceInputs)
            assert isinstance(inputs.context, ReducerContext)
            seen.append(inputs.context)
            return SampleMean()(objective, inputs)

    base = tiny_spec("vpp2_composable")
    losses = (
        LossSpec(name="video_flow", head="video_flow", reducer=RecordingReducer()),
        LossSpec(name="action_flow", head="action_flow", reducer=RecordingReducer()),
    )
    model = world(replace(base, losses=losses))
    sentinel_group = object()
    model.loss_process_group = sentinel_group
    batch_a = {**fake_batch(model.spec), "marker": "step_a"}
    batch_b = {**fake_batch(model.spec), "marker": "step_b"}
    model(batch_a)
    model(batch_b)
    assert len(seen) == 4
    assert seen[0] is seen[1] and seen[2] is seen[3]
    assert all(context.group is sentinel_group for context in seen)
    assert seen[0].batch is batch_a and seen[2].batch is batch_b


def test_window_value_mask_evaluates_once_and_updates_runtime_noise():
    """Window-shaped ``value_mask`` caches once and masks clean_streams, noise, and targets."""
    from loongforge.models.embodied.composable.diffusion.spec import StreamNoising

    calls = 0
    seen_target_clean: list[torch.Tensor] = []
    seen_attn_clean: list[torch.Tensor] = []

    def window_mask(batch, raw):
        nonlocal calls
        del batch
        calls += 1
        mask = torch.ones((raw.shape[0], 1, raw.shape[2] - 1, 1, 1), dtype=torch.bool, device=raw.device)
        mask[:, :, 0] = False
        return mask

    def record_target(_batch, clean_streams, _spec):
        seen_target_clean.append(clean_streams["video"].clone())
        return clean_streams["video"]

    def record_attn(_batch, _spec, _layout, clean_streams):
        seen_attn_clean.append(clean_streams["video"].clone())
        return None, {}

    base = tiny_spec("fastwam_composable")
    spec = replace(
        base,
        diffusion=replace(
            base.diffusion,
            stream_noising=(("video", StreamNoising(frame_start=1, value_mask=window_mask)),),
        ),
        losses=(replace(base.losses[0], target_fn=record_target), *base.losses[1:]),
        attention_masks=record_attn,
    )
    model = world(spec)
    batch = fake_batch(spec)
    batch["video"] = torch.ones_like(batch["video"]) * 2.0
    draw = model.draw(batch)
    assert calls == 1
    runtime = model.add_noise(batch, draw)
    assert calls == 1
    assert torch.equal(runtime.noised["video"][:, :, :1], batch["video"][:, :, :1])
    assert not runtime.noise["video"][:, :, 1].any()
    assert not runtime.targets["video"][:, :, 1].any()
    assert not seen_target_clean[0][:, :, 1].any()
    assert torch.equal(seen_target_clean[0][:, :, :1], batch["video"][:, :, :1])
    assert not seen_attn_clean[0][:, :, 1].any()


def test_stream_loss_masks_use_valid_and_masked_mean_broadcasts_same_rank():
    """Stream cell/dim mask works end-to-end with a reducer and fails fast with TokenMSE."""
    base = tiny_spec("vpp2_composable")
    mask = LossMaskSpec("action_is_pad", dim_pad_key="action_dim_is_pad")
    with pytest.raises(ValueError, match="TokenMeanSquaredError"):
        replace(base, loss_masks=(("action", mask),))

    # Latent VideoLossMask (5-D element mask) + TokenMeanSquaredError without reducer fails fast.
    with pytest.raises(ValueError, match="TokenMeanSquaredError"):
        replace(
            base,
            losses=(
                LossSpec(
                    name="video_flow",
                    head="video_flow",
                    objective=TokenMeanSquaredError(axis=2),
                    loss_mask=VideoLossMask(base.geometry, "padding"),
                ),
                *base.losses[1:],
            ),
        )

    # Diffusion stream target_key auxiliary loss does NOT inherit stream loss_masks,
    # so pairing it with TokenMeanSquaredError remains legal.
    aux_losses = (
        base.losses[0],
        replace(base.losses[1], objective=MeanSquaredError(), reducer=MaskedMean()),
        LossSpec(
            name="action_aux",
            head="action_flow",
            objective=TokenMeanSquaredError(),
            target_key="aux_action_target",
        ),
    )
    aux_spec = replace(base, losses=aux_losses, loss_masks=(("action", mask),))
    assert aux_spec.effective_loss_mask(aux_spec.losses[2]) is None

    losses = tuple(
        replace(loss, objective=MeanSquaredError(), reducer=MaskedMean())
        if loss.name == "action_flow" else loss
        for loss in base.losses
    )
    spec = replace(base, losses=losses, loss_masks=(("action", mask),))
    model = world(spec)
    batch = fake_batch(spec)
    dim_pad = torch.zeros((batch["action"].shape[0], batch["action"].shape[-1]), dtype=torch.bool)
    dim_pad[:, -1] = True
    batch["action_dim_is_pad"] = dim_pad
    runtime = model.add_noise(batch, model.draw(batch))
    assert runtime.loss_valid_mask["action"].shape == batch["action"].shape
    assert not runtime.loss_valid_mask["action"][:, :, -1].any()
    loss, _ = model(batch)
    assert torch.isfinite(loss)

    prediction = torch.tensor([[[[1.0, 2.0]], [[3.0, 4.0]]]])
    valid = torch.tensor([[[[1, 0]]]], dtype=torch.uint8)
    inputs = ReduceInputs(prediction, torch.zeros_like(prediction), valid_mask=valid, active=torch.tensor([True]))
    torch.testing.assert_close(MaskedMean()(MeanSquaredError(), inputs), torch.tensor(5.0))


@pytest.mark.parametrize("axes", [("row",), ("col",), ("chunk",), ("frame", "row")])
def test_masked_mean_rejects_unsupported_weight_axes_before_forward(axes):
    with pytest.raises(ValueError, match=f"MaskedMean.*{axes[-1]}"):
        LossSpec("weighted", head="video_flow", reducer=MaskedMean(),
                 weight_of=Bsmntw(), broadcast=BroadcastSpec(axes))


def test_unweighted_masked_mean_allows_declared_layout_axes():
    base = tiny_spec("fastwam_composable")
    loss = LossSpec("video", head="video_flow", reducer=MaskedMean(), broadcast=BroadcastSpec(("row",)))
    spec = replace(base, losses=(loss,), loss_masks=())
    model = world(spec)
    batch = fake_batch(spec)
    runtime = model.add_noise(batch, model.draw(batch))
    value, _ = model.compute_losses(runtime, {"video_flow": runtime.targets["video"] + 1}, step=0)
    torch.testing.assert_close(value, torch.tensor(1.0))
    with pytest.raises(ValueError, match="not in the layout"):
        replace(spec, losses=(replace(loss, broadcast=BroadcastSpec(("missing_axis",))),))


def test_pointwise_weight_cannot_supply_frame_weights_from_sample_timesteps():
    term = LossSpec("video", head="video_flow", reducer=MaskedMean(),
                    weight_of=Bsmntw(), broadcast=BroadcastSpec(("frame",)))
    with pytest.raises(ValueError, match="frame.*timestep axes.*Bsmntw"):
        replace(tiny_spec("fastwam_composable"), losses=(term,))


@pytest.mark.parametrize("reducer", [SampleMean(), MaskedMean()])
def test_pointwise_frame_weights_require_a_matching_loss_axis(reducer):
    base = tiny_spec("fastwam_composable")
    axes = BroadcastSpec(("frame",))
    samplers = dict(base.diffusion.timesteps)
    samplers["video"] = replace(samplers["video"], broadcast=axes)
    diffusion = replace(base.diffusion, timesteps=pairs(samplers))
    term = LossSpec("video", head="video_flow", reducer=reducer, weight_of=Bsmntw())
    with pytest.raises(ValueError, match="video.*timestep axes.*frame.*Bsmntw.*L3/V6"):
        replace(base, diffusion=diffusion, losses=(term,), loss_masks=())


def test_pointwise_frame_weights_accept_a_matching_masked_mean():
    base = tiny_spec("fastwam_composable")
    axes = BroadcastSpec(("frame",))
    samplers = dict(base.diffusion.timesteps)
    samplers["video"] = replace(samplers["video"], broadcast=axes)
    diffusion = replace(base.diffusion, timesteps=pairs(samplers))
    term = LossSpec("video", head="video_flow", reducer=MaskedMean(), weight_of=Bsmntw(), broadcast=axes)
    spec = replace(base, diffusion=diffusion, losses=(term,), loss_masks=())
    assert spec.losses[0].broadcast == spec.diffusion.sampler_for("video").broadcast


def test_reducers_check_known_error_and_mask_granularities(pooled_mean):
    spec = tiny_spec("fastwam_composable")
    with pytest.raises(ValueError, match="PooledMaskedMean.*unit"):
        replace(spec.losses[1], reducer=pooled_mean)
    term = LossSpec("pooled", head="action_flow", reducer=pooled_mean)
    with pytest.raises(ValueError, match="PooledMaskedMean.*element"):
        replace(spec, losses=(term,))
    # Explicit targets suppress the stream mask. An explicit cell mask is also legal.
    replace(spec, losses=(replace(term, target_key="teacher"),))
    cells = LossMaskSpec("pad", valid_key="cells")
    replace(spec, losses=(replace(term, loss_mask=cells),))
    token = replace(spec.losses[1], reducer=MaskedMean(), loss_mask=cells)
    with pytest.raises(ValueError, match="unit"):
        replace(spec, losses=(token,))
    # A [B, T] unit mask cannot broadcast to unreduced [B, T, D] errors.
    term = replace(term, reducer=MaskedMean())
    with pytest.raises(ValueError, match="element mask"):
        replace(spec, losses=(term,))
    replace(spec, losses=(replace(term, loss_mask=cells),))
    replace(spec, losses=(replace(term, target_key="teacher"),))


def test_masked_mean_frame_weight_uses_accumulation_dtype():
    x = torch.ones(2, 3, 4, 2, 2, dtype=torch.bfloat16)
    inputs = ReduceInputs(x, torch.zeros_like(x), weight=torch.ones(2, 4, dtype=torch.float64),
                          weight_axes=("frame",))
    torch.testing.assert_close(MaskedMean()(MeanSquaredError(), inputs), torch.tensor(1.0))


def test_masked_mean_uses_accumulation_dtype_for_sample_weights():
    x = torch.ones(2, 3, 4, 2, 2, dtype=torch.bfloat16)
    inputs = ReduceInputs(x, torch.zeros_like(x), weight=torch.ones(2, dtype=torch.float64))
    torch.testing.assert_close(MaskedMean()(MeanSquaredError(), inputs), torch.tensor(1.0))


@pytest.mark.parametrize("field", ["dim_weight", "sample_weight", "policy", "membership"])
def test_pool_metadata_rejects_non_tensors(pooled_mean, field):
    x = torch.ones(2, 3, 4)
    inputs = ReduceInputs(x, x, context=ReducerContext(batch={field: [1, 2]}))
    with pytest.raises(TypeError, match=field):
        pooled_mean(MeanSquaredError(), inputs)


@pytest.mark.parametrize("frame_range", [(0, 999), (-999, None), (True, 2), (0, 2.0)])
def test_video_mask_rejects_invalid_slice_bounds(frame_range):
    with pytest.raises(ValueError, match="frame_range"):
        VideoLossMask(tiny_spec("fastwam_composable").geometry, "padding", frame_range=frame_range)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_weighted_sample_mean_masks_both_operands_before_the_objective(bad):
    prediction = torch.tensor([[[2., bad, 1.]], [[bad, bad, bad]]], requires_grad=True)
    target = torch.tensor([[[0., 0., bad]], [[bad, bad, bad]]], requires_grad=True)
    mask = torch.zeros_like(prediction, dtype=torch.bool)
    mask[0, 0, 0] = True
    loss = WeightedSampleMaskedMean()(MeanSquaredError(), ReduceInputs(prediction, target, valid_mask=mask))
    loss.backward()
    assert loss.item() == 2
    assert torch.equal(prediction.grad, mask.float() * 2)
    assert torch.equal(target.grad, mask.float() * -2)
    mask.fill_(True)
    unmasked = WeightedSampleMaskedMean()(MeanSquaredError(), ReduceInputs(prediction, target, valid_mask=mask))
    assert not torch.isfinite(unmasked)


def test_weighted_sample_mean_excludes_nonfinite_padding_after_the_objective():
    class LogError(MeanSquaredError):
        def unreduced(self, prediction, target):
            return (prediction.log() - target.log()).square()

    prediction = torch.tensor([[2., 4.]], requires_grad=True)
    target = torch.tensor([[1., 8.]], requires_grad=True)
    inputs = ReduceInputs(prediction, target, valid_mask=torch.tensor([[True, False]]))
    loss = WeightedSampleMaskedMean()(LogError(), inputs)
    expected = torch.tensor(2.).log()
    torch.testing.assert_close(loss, expected.square())
    loss.backward()
    torch.testing.assert_close(prediction.grad, torch.tensor([[expected, 0.]]))
    torch.testing.assert_close(target.grad, torch.tensor([[-2 * expected, 0.]]))


def test_weighted_sample_mean_uses_each_samples_valid_weight_sum():
    reducer = WeightedSampleMaskedMean(dim_weight_key="features")
    assert reducer.batch_inputs == (("features", torch.float32),)
    prediction = torch.tensor([[[1., 2.]], [[3., 10.]]], requires_grad=True)
    mask = torch.tensor([[[True, True]], [[True, False]]])
    batch = {"features": torch.tensor([2., 1.])}
    inputs = ReduceInputs(prediction, torch.zeros_like(prediction), valid_mask=mask,
                          context=ReducerContext(batch=batch))
    result = reducer(MeanSquaredError(), inputs)
    assert result.item() == 5.5
    result.backward()
    torch.testing.assert_close(prediction.grad, torch.tensor([[[2 / 3, 2 / 3]], [[3., 0.]]]))
    assert reducer(MeanSquaredError(), replace(inputs, context=ReducerContext())).item() == 5.75
    assert WeightedSampleMaskedMean().batch_inputs == ()


@pytest.mark.parametrize("shape", [(2, 1), (2, 2, 1), (2, 2, 3, 1)])
def test_weighted_sample_mean_keeps_denominator_floor_and_empty_samples(shape):
    reducer = WeightedSampleMaskedMean(dim_weight_key="w")
    x = torch.full(shape, 2., dtype=torch.bfloat16, requires_grad=True)
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[0].flatten()[0] = True
    inputs = ReduceInputs(x, torch.zeros_like(x), valid_mask=mask,
                          context=ReducerContext(batch={"w": torch.tensor([0.25])}))
    loss = reducer(MeanSquaredError(), inputs)
    assert loss.dtype == torch.float32 and loss.item() == 0.5
    loss.backward()
    assert torch.equal(x.grad, mask.float() * 0.5)
    assert WeightedSampleMaskedMean()(MeanSquaredError(), replace(inputs, valid_mask=None)).item() == 4


@pytest.mark.parametrize("dims", [torch.tensor([1., -3.]), torch.tensor([0., 1.]),
                                  torch.tensor([float("nan"), 1.]), torch.tensor([float("inf"), 1.]),
                                  torch.ones(2, dtype=torch.bfloat16), torch.ones(1, 2), [1, 1]])
def test_weighted_sample_mean_validates_dimension_weights(dims):
    x = torch.ones(1, 1, 2)
    inputs = ReduceInputs(x, -x, context=ReducerContext(batch={"dims": dims}))
    with pytest.raises(TypeError if isinstance(dims, list) else ValueError, match="dims"):
        WeightedSampleMaskedMean("dims")(MeanSquaredError(), inputs)


def test_weighted_sample_mean_rejects_unsupported_policies_and_unit_masks():
    reducer = WeightedSampleMaskedMean()
    with pytest.raises(ValueError, match="dim_weight_key"):
        WeightedSampleMaskedMean("")
    with pytest.raises(ValueError, match="elementwise"):
        LossSpec("test", head="action_flow", reducer=reducer, objective=TokenMeanSquaredError())
    for overrides in (dict(gate=BatchGate("enabled")), dict(weight_of=Bsmntw())):
        with pytest.raises(ValueError, match="gates or timestep weights"):
            LossSpec("test", head="action_flow", reducer=reducer, **overrides)
    term = LossSpec("test", head="action_flow", reducer=reducer)
    with pytest.raises(ValueError, match="element mask"):
        _non_diffusion_spec(losses=(term,))
    x = torch.ones(2, 2, 3)
    for value in (torch.zeros(()), torch.zeros(2)):
        with pytest.raises(ValueError, match="at least 2 dims"):
            reducer(MeanSquaredError(), ReduceInputs(value, value))
    for options in (dict(weight=torch.ones(2)), dict(active=torch.ones(2, dtype=torch.bool))):
        with pytest.raises(ValueError, match="gates or timestep weights"):
            reducer(MeanSquaredError(), ReduceInputs(x, x, **options))
    with pytest.raises(ValueError, match="elementwise"):
        reducer(TokenMeanSquaredError(), ReduceInputs(x, x))
    class CollapsedError(MeanSquaredError):
        def unreduced(self, prediction, target):
            return (prediction - target).square().mean(-1)

    with pytest.raises(ValueError, match="one error per element"):
        reducer(CollapsedError(), ReduceInputs(x, x))
    for mask in (torch.ones(2, 2, dtype=torch.bool), torch.ones(2, 3, dtype=torch.bool), torch.ones_like(x)):
        with pytest.raises(ValueError, match="element mask"):
            reducer(MeanSquaredError(), ReduceInputs(x, x, valid_mask=mask))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_weighted_sample_mean_promotes_custom_errors_and_moves_weights(device, dtype):
    class HalfError(MeanSquaredError):
        def unreduced(self, prediction, target):
            return (prediction - target).square()

    x = torch.tensor([[2., 1.]], dtype=dtype, device=device, requires_grad=True)
    inputs = ReduceInputs(x, torch.zeros_like(x), valid_mask=torch.ones(1, 2, dtype=torch.bool))
    reducer = WeightedSampleMaskedMean("dims")
    for batch in (None, {}, {"dims": None}, {"dims": torch.ones(2)}):
        result = reducer(HalfError(), replace(inputs, context=ReducerContext(batch=batch)))
        assert result.dtype == torch.float32 and result.item() == 2.5
    ctx = ReducerContext(batch={"dims": torch.tensor([0.25, 0.75])})
    loss = reducer(HalfError(), replace(inputs, context=ctx))
    assert loss.item() == 1.75
    loss.backward()
    torch.testing.assert_close(x.grad, x.new_tensor([[1., 1.5]]))


def test_weighted_sample_mean_with_declared_cell_mask_outside_vap():
    mask = LossMaskSpec("steps", valid_key="cells")
    loss = LossSpec("weighted", head="action_flow", target_key="labels", reducer=WeightedSampleMaskedMean("features"))
    spec = _non_diffusion_spec(losses=(loss,), loss_masks=(("action", mask),))
    model = world(spec)
    batch = fake_batch(tiny_spec("fastwam_composable"))
    x = batch["action"]
    batch["cells"] = torch.zeros_like(x, dtype=torch.bool)
    batch["cells"][0, :2, :2] = True
    batch["steps"] = torch.zeros(x.shape[:2], dtype=torch.bool)
    batch["steps"][:, 1] = True
    batch["labels"] = torch.zeros_like(x)
    batch["features"] = torch.ones(x.shape[-1])
    batch["features"][0] = 2
    runtime = model.add_noise(batch, model.draw(batch))
    prediction = torch.full_like(x, 99.)
    prediction[0, 0, :2] = torch.tensor([1., 2.])
    prediction.requires_grad_()
    value, _ = model.compute_losses(runtime, {"action_flow": prediction}, step=0, batch=batch)
    torch.testing.assert_close(value, torch.tensor(2.0 / BATCH))
    value.backward()
    expected = torch.zeros_like(prediction)
    expected[0, 0, :2] = 4 / (3 * BATCH)
    torch.testing.assert_close(prediction.grad, expected)
