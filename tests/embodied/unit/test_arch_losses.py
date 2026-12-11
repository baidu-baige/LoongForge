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
  4. ``LossSpec.reducer`` receives unreduced errors alongside per-frame
     ``[B, F]`` timestep weights, ``valid``, ``active`` and ``layout`` so models
     can weight before reducing across frames.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

import pytest
import torch

from loongforge.embodied.model.arch.batch_inputs import BatchInputHook
from loongforge.embodied.model.arch.broadcast import BroadcastSpec
from loongforge.embodied.model.arch.builder import WorldModel
from loongforge.embodied.model.arch.loss_proto import ReducerContext
from loongforge.embodied.model.arch.diffusion.loss import Bsmntw
from loongforge.embodied.model.arch.streams.engine import JointAttentionEngine
from loongforge.embodied.model.arch.heads import HeadSpec
from loongforge.embodied.model.arch.diffusion.loss import (
    BatchGate,
    FrameDeltaTarget,
    LossMaskSpec,
    LossSpec,
    MeanSquaredError,
    TimestepThresholdGate,
    TokenMeanSquaredError,
    VideoLossMask,
    unfold_frame_delta,
)
from loongforge.embodied.model.arch.diffusion.spec import StreamNoisingSpec
from loongforge.embodied.model.arch.factory.internw0_delta.losses import (
    PooledMaskedMean,
    validate_pool_order,
)
from loongforge.embodied.model.arch.spec import WorldModelSpec
from loongforge.embodied.model.arch.streams.spec import StreamSpec
from tests.embodied.unit.test_arch_blocks import tiny_spec
from tests.embodied.unit.test_arch_world_model import BATCH, fake_batch, world


def _non_diffusion_spec(
    *,
    losses: tuple[LossSpec, ...] | None = None,
    loss_masks: dict[str, LossMaskSpec] | None = None,
) -> WorldModelSpec:
    """Turn the shrunk fastwam topology into a pure non-diffusion model."""
    base = tiny_spec("fastwam")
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
        loss_masks = {"action": LossMaskSpec("action_is_pad")}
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
        tiny_spec("fastwam"),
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
    base = tiny_spec("fastwam")
    with pytest.raises(ValueError, match="WorldModelSpec.diffusion is None"):
        replace(base, diffusion=None)


def test_non_diffusion_rejects_sample_and_timestep_weights():
    """``sample()`` and non-uniform ``weight_of`` require a ``DiffusionSpec``."""
    base = _non_diffusion_spec()
    with pytest.raises(ValueError, match="weight_of"):
        replace(base, losses=(
            LossSpec(name="bad", head="action_flow", target_key="action_target", weight_of=Bsmntw()),
        ))
    model = WorldModel(base, engine=JointAttentionEngine(backend="dense"),
                       layout=base.build_layout())
    with pytest.raises(NotImplementedError, match="has no DiffusionSpec"):
        model.sample(fake_batch(tiny_spec("fastwam")))


def test_target_key_and_per_term_loss_mask_override_stream_mask():
    """``LossSpec.target_key`` reads directly from batch and ``LossSpec.loss_mask``
    takes precedence over stream-level ``WorldModelSpec.loss_masks``."""
    base = tiny_spec("vpp2")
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
    loss, metrics = model.compute_losses(None, runtime, outputs, step=0, batch=batch)
    # Every unmasked element has pred=1, teacher=0 -> MSE == 1.0 exactly.
    assert torch.allclose(metrics["loss_aux_action"], torch.tensor(1.0))
    assert torch.allclose(loss, torch.tensor(1.0))

    # Missing target_key fails loudly with KeyError naming the key.
    batch_missing = {k: v for k, v in batch.items() if k != "teacher_action"}
    with pytest.raises(KeyError, match="teacher_action"):
        model.compute_losses(None, runtime, outputs, step=0, batch=batch_missing)


@dataclass(frozen=True)
class _TimestepThresholdGate:
    """Example model-owned gate: active only where ``t <= threshold`` (e.g. InternW0-Delta t <= 500)."""

    stream: str
    threshold: float

    @property
    def batch_keys(self) -> tuple[str, ...]:
        return ()

    def __call__(self, batch, *, timesteps):
        del batch
        return timesteps[self.stream] <= self.threshold


def test_batch_gate_and_timestep_gate_preserve_grad_when_all_false():
    """``LossSpec.gate`` averages active samples, logs detached ``loss_<name>_active``,
    and keeps parameter gradients alive when the whole micro-batch is gated off."""
    base = tiny_spec("vpp2")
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
    loss, metrics = model.compute_losses(None, runtime, outputs, step=0, batch=batch)
    assert torch.allclose(loss, torch.tensor(4.0))
    assert metrics["loss_action_flow_active"].ndim == 0
    assert not metrics["loss_action_flow_active"].requires_grad
    assert torch.allclose(metrics["loss_action_flow_active"], torch.tensor(0.5))

    # 2. All-False micro-batch: exact 0.0 loss, but grad_fn stays attached (DDP/FSDP safe).
    batch_none = fake_batch(spec, has_real_action=torch.tensor([False, False]))
    pred_zero = target.clone().detach().requires_grad_(True)
    outputs_zero = {
        "video_flow": torch.zeros_like(runtime.targets["video"]),
        "action_flow": pred_zero,
    }
    loss_zero, metrics_zero = model.compute_losses(
        None, runtime, outputs_zero, step=0, batch=batch_none)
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
            gate=_TimestepThresholdGate(stream="action", threshold=500.0),
        ),
    ))
    t_model = world(t_spec)
    runtime_t = replace(
        runtime,
        model_timesteps={**runtime.model_timesteps, "action": torch.tensor([200.0, 800.0])},
    )
    loss_t, metrics_t = t_model.compute_losses(None, runtime_t, outputs, step=0, batch=batch_none)
    assert torch.allclose(loss_t, torch.tensor(4.0))
    assert torch.allclose(metrics_t["loss_action_flow_active"], torch.tensor(0.5))


def test_reducer_receives_unreduced_error_and_per_frame_weights():
    """``LossSpec.reducer`` multiplies per-frame ``[B, F]`` weights before collapsing frames."""
    seen: dict[str, object] = {}

    def per_frame_reducer(error, *, weight=None, valid=None, active=None, layout=None, context=None):
        del valid, active, context
        seen["error_shape"] = tuple(error.shape)
        seen["weight_shape"] = None if weight is None else tuple(weight.shape)
        seen["has_layout"] = layout is not None
        # error is [B, C, F, H, W]; collapse non-frame axes then multiply [B, F] weight.
        per_frame = error.mean(dim=(1, 3, 4))
        assert weight is not None
        return (per_frame * weight).mean()

    @dataclass(frozen=True)
    class _PerFrameWeight:
        def check(self, sampler, *, loss: str) -> None:
            del sampler, loss

        def __call__(self, t, *, sampler, num_train_timesteps: int):
            del sampler, num_train_timesteps
            return t

    base = tiny_spec("vpp2")
    losses = (
        LossSpec(
            name="video_flow",
            head="video_flow",
            objective=MeanSquaredError(),
            broadcast=BroadcastSpec(axes=("frame",)),
            weight_of=_PerFrameWeight(),
            reducer=per_frame_reducer,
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
    loss, _ = model.compute_losses(None, runtime, outputs, step=0, batch=batch)
    expected = torch.tensor([(f + 1) ** 3 for f in range(frames)], dtype=torch.float32).mean()
    assert seen["error_shape"] == tuple(target.shape)
    assert seen["weight_shape"] == (BATCH, frames)
    assert seen["has_layout"] is True
    assert torch.allclose(loss, expected)


def test_spec_collects_batch_input_policies_and_target_keys():
    base = tiny_spec("vpp2")
    reducer = PooledMaskedMean(
        dim_weight_key="dim_weight", sample_weight_key="sample_weight",
        weighted_cells_key="policy", pool_key="membership", pool_count_key="count",
    )
    noiser = partial(lambda batch, raw, *, key: batch.get(key), key="aux_is_pad")
    spec = replace(
        base,
        losses=(
            LossSpec(
                name="action_flow",
                head="action_flow",
                target_key="teacher_action",
                loss_mask=LossMaskSpec("aux_is_pad"),
                gate=BatchGate("has_real_action"),
                enabled=False,
                reducer=reducer,
            ),
        ),
        attention_masks=BatchInputHook(
            lambda batch, spec, layout, clean_streams: None,
            (("context_mask", torch.bool), ("memory_pad", torch.bool)),
        ),
        diffusion=replace(base.diffusion, stream_noising={"action": StreamNoisingSpec(
            value_mask=BatchInputHook(noiser, (("aux_is_pad", torch.bool), ("canvas", torch.bool))),
        )}),
    )

    assert tuple(spec.batch_inputs.items()) == (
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
        spec.batch_inputs["count"] = torch.bool

    loss, = spec.losses
    updated = replace(spec, losses=(replace(
        loss, reducer=replace(reducer, dim_weight_key="renamed"), target_key="new_teacher",
    ),))
    assert updated.batch_inputs["renamed"] == torch.float32
    assert "dim_weight" not in updated.batch_inputs and "dim_weight" in spec.batch_inputs
    assert updated.target_keys == ("new_teacher",)

    def bare_attention(batch, spec, layout, clean_streams):
        return None

    bare_spec = replace(
        spec,
        losses=(replace(loss, reducer=lambda error, **kwargs: error.mean()),),
        attention_masks=bare_attention,
        diffusion=replace(base.diffusion, stream_noising={"action": StreamNoisingSpec(value_mask=noiser)}),
    )
    assert tuple(bare_spec.batch_inputs) == (
        "action_is_pad", "action_terminal_mask", "aux_is_pad", "has_real_action", "context_mask",
    )
    mask = torch.tensor([False, True])
    assert spec.diffusion.stream_noising["action"].value_mask({"aux_is_pad": mask}, mask) is mask


@pytest.mark.parametrize("dtype", (torch.float32, None))
def test_batch_input_conflict_with_stream_mask_names_both_sources(dtype):
    base = tiny_spec("vpp2")
    hook = BatchInputHook(lambda *args: None, (("action_is_pad", dtype),))
    with pytest.raises(ValueError, match="action_is_pad.*loss_masks.*attention_masks"):
        replace(base, attention_masks=hook)


def test_batch_input_conflict_from_aliased_reducer_keys():
    base = tiny_spec("vpp2")
    reducer = PooledMaskedMean(dim_weight_key="shared", pool_count_key="shared")
    loss = LossSpec(name="action_flow", head="action_flow", reducer=reducer)
    with pytest.raises(ValueError, match="shared.*torch.float32.*action_flow.*None"):
        replace(base, losses=(loss,))


@pytest.mark.parametrize("source", ("trainer step", "stream", "condition", "target_key"))
def test_hook_batch_inputs_cannot_claim_keys_with_existing_encoding(source):
    base = tiny_spec("vpp2")
    keys = {
        "trainer step": "global_step",
        "stream": base.stream("action").batch_key,
        "condition": next(cond.source_key for cond in base.conditions if cond.enabled),
        "target_key": "teacher_action",
    }
    key = keys[source]
    hook = BatchInputHook(lambda *args: None, ((key, None),))
    loss = LossSpec(name="action_flow", head="action_flow", target_key="teacher_action")
    with pytest.raises(ValueError, match=f"batch input {key!r}.*attention_masks.*{source}"):
        replace(base, losses=(loss,), attention_masks=hook)


def test_loss_spec_and_gate_validation_errors():
    """Invalid ``target_key``, ``target_fn``, ``loss_mask`` or gate arguments fail."""
    with pytest.raises(ValueError, match="target_key"):
        LossSpec(name="x", head="h", target_key="")
    with pytest.raises(TypeError, match="target_fn"):
        LossSpec(name="x", head="h", target_fn="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mutually exclusive"):
        LossSpec(name="x", head="h", target_key="y", target_fn=lambda b, c, s: c["video"])
    with pytest.raises(TypeError, match="LossMask"):
        LossSpec(name="x", head="h", loss_mask="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="BatchGate.key"):
        BatchGate("")
    with pytest.raises(ValueError, match="TimestepThresholdGate.stream"):
        TimestepThresholdGate("", 500.0)
    with pytest.raises(ValueError, match="TimestepThresholdGate.max_timestep"):
        TimestepThresholdGate("video", float("nan"))


def test_loss_spec_accepts_custom_loss_mask_protocol():
    """Any object implementing ``LossMask`` works on ``LossSpec.loss_mask``."""

    @dataclass(frozen=True)
    class _FirstHalfMask:
        batch_keys: tuple[str, ...] = ("custom_flag",)

        def valid(self, batch, raw, *, stream, temporal_stride=1):
            del batch, stream, temporal_stride
            mask = torch.zeros(raw.shape[:2], dtype=torch.bool, device=raw.device)
            mask[:, : raw.shape[1] // 2] = True
            return mask

    base = tiny_spec("vpp2")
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
    loss, _ = model.compute_losses(None, runtime, {"action_flow": pred}, step=0, batch=batch)
    assert float(loss) == 0.0


def test_loss_spec_target_fn_derives_target_from_clean_streams():
    """``LossSpec.target_fn`` derives a supervision target in ``add_noise``."""
    base = tiny_spec("vpp2")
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


def test_unfold_frame_delta_and_pool_count_helpers():
    """``unfold_frame_delta``, ``validate_pool_order`` and ``PooledMaskedMean`` batch count."""
    video = torch.arange(1 * 2 * 4 * 2 * 2, dtype=torch.float32).reshape(1, 2, 4, 2, 2)
    delta = unfold_frame_delta(video, patch_size=(2, 2), frame_start=1)
    assert delta.shape == (1, 2, 8)
    expected_f0 = (video[:, :, 2] - video[:, :, 1]).reshape(1, 8)
    expected_f1 = (video[:, :, 3] - video[:, :, 2]).reshape(1, 8)
    assert torch.equal(delta[:, 0], expected_f0)
    assert torch.equal(delta[:, 1], expected_f1)
    with pytest.raises(ValueError, match="at least 2 frames"):
        unfold_frame_delta(video, patch_size=(2, 2), frame_start=3)
    assert validate_pool_order(("a", "b"), None) == 2

    target_builder = FrameDeltaTarget(stream="video", frame_start=1)
    assert torch.equal(
        target_builder({}, {"video": video}, tiny_spec("vpp2")),
        unfold_frame_delta(video, patch_size=(2, 2), frame_start=1),
    )
    with pytest.raises(ValueError, match="FrameDeltaTarget.stream"):
        FrameDeltaTarget(stream="")
    with pytest.raises(ValueError, match="FrameDeltaTarget.frame_start"):
        FrameDeltaTarget(frame_start=-1)

    reducer = PooledMaskedMean()
    raw = torch.ones(2, 3, 4)
    with pytest.raises(ValueError, match="action_loss_pool_count"):
        reducer(raw, context=ReducerContext(batch={"action_loss_pool_count": True}))
    out = reducer(
        raw,
        context=ReducerContext(
            batch={
                "action_loss_pool_count": 2,
                "action_loss_weighted_valid_cells": torch.tensor([False, False]),
            },
        ),
    )
    assert torch.allclose(out, torch.tensor(1.0))

    custom_reducer = PooledMaskedMean(
        dim_weight_key="custom_dim_w",
        sample_weight_key="custom_sample_w",
        weighted_cells_key="custom_pooled",
        pool_key="custom_pools",
        pool_count_key="custom_pool_count",
    )
    custom_out = custom_reducer(
        raw,
        context=ReducerContext(
            batch={
                "custom_pool_count": 2,
                "custom_pooled": torch.tensor([False, False]),
                "custom_sample_w": torch.tensor([1.0, 1.0]),
            },
        ),
    )
    assert torch.allclose(custom_out, torch.tensor(1.0))
    with pytest.raises(ValueError, match="PooledMaskedMean.pool_key"):
        PooledMaskedMean(pool_key="")


def test_video_loss_mask_latent_patch_defaults_and_validation():
    """``VideoLossMask`` folds causal frame padding and projects optional canvas masks."""
    spec = tiny_spec("fastwam")
    geo = spec.geometry
    frames, h, w = geo.latent_grid
    default_mask = VideoLossMask(geo, canvas_key=None)
    assert default_mask.window_frames == frames and default_mask.batch_keys == ("image_is_pad",)
    raw_full = torch.zeros(2, geo.latent_channels, frames, h, w)
    assert default_mask.valid({}, raw_full, stream="video_flow", temporal_stride=geo.vae_temporal_stride) is None
    sub_mask = VideoLossMask(geo, frame_range=(1, None), canvas_key=None)
    assert sub_mask.valid({}, raw_full[:, :, 1:], stream="video_flow", temporal_stride=geo.vae_temporal_stride) is None
    pad_all = torch.zeros(2, 1 + geo.vae_temporal_stride * (frames - 1), dtype=torch.bool)
    sub_valid = sub_mask.valid(
        {"image_is_pad": pad_all}, raw_full[:, :, 1:], stream="video_flow", temporal_stride=geo.vae_temporal_stride,
    )
    assert sub_valid.shape == raw_full[:, :, 1:].shape and sub_valid.all()

    patch_mask = VideoLossMask(geo, window_frames=frames, frame_range=(-1, None), output="patch")
    pixel = torch.ones(2, h * 2, w * 2, dtype=torch.bool)
    pixel[0, h:, :] = False
    raw_patch = torch.zeros(2, geo.tokens_per_frame, 4)
    out = patch_mask.valid(
        {"video_spatial_valid_mask": pixel}, raw_patch,
        stream="semantic_future", temporal_stride=geo.vae_temporal_stride,
    )
    assert out.shape == (2, geo.tokens_per_frame)
    assert out[1].all() and not out[0].all()
    assert patch_mask.valid({}, torch.zeros(2, geo.tokens_per_frame), stream="s") is None

    with pytest.raises(ValueError, match="distinct"):
        VideoLossMask(geo, frame_pad_key="same", canvas_key="same")
    with pytest.raises(ValueError, match="frame_range"):
        VideoLossMask(geo, frame_range=(1,))
    with pytest.raises(ValueError, match="selects no frames"):
        VideoLossMask(geo, window_frames=2, frame_range=(2, 2))
    with pytest.raises(ValueError, match="latent loss mask expects"):
        default_mask.valid({}, torch.zeros(2, geo.latent_channels, frames + 1, h, w), stream="video_flow")
    with pytest.raises(ValueError, match="patch loss mask expects"):
        patch_mask.valid({}, torch.zeros(2, geo.tokens_per_frame + 1, 4), stream="semantic_future")


def test_reducer_context_forwards_per_step_batch_and_group():
    """``WorldModel`` passes a typed ``ReducerContext`` with each step's batch and DP group."""
    seen: list[ReducerContext] = []

    def recording_reducer(error, *, weight=None, valid=None, active=None, layout=None, context=None):
        del weight, valid, active, layout
        assert isinstance(context, ReducerContext)
        seen.append(context)
        return error.mean()

    base = tiny_spec("vpp2")
    losses = (
        LossSpec(name="video_flow", head="video_flow", enabled=False),
        LossSpec(name="action_flow", head="action_flow", reducer=recording_reducer),
    )
    model = world(replace(base, losses=losses))
    sentinel_group = object()
    model.loss_process_group = sentinel_group
    batch_a = {**fake_batch(model.spec), "marker": "step_a"}
    batch_b = {**fake_batch(model.spec), "marker": "step_b"}
    model(batch_a)
    model(batch_b)
    assert len(seen) == 2
    assert seen[0].group is sentinel_group and seen[1].group is sentinel_group
    assert seen[0].batch is batch_a and seen[1].batch is batch_b
    assert seen[0].batch is not seen[1].batch


def test_window_value_mask_evaluates_once_and_updates_runtime_noise():
    """Window-shaped ``value_mask`` caches once and masks clean_streams, noise, and targets."""
    from loongforge.embodied.model.arch.diffusion.spec import StreamNoisingSpec
    from loongforge.embodied.model.arch.visibility.mask import AttentionMasks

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
        return AttentionMasks()

    base = tiny_spec("fastwam")
    spec = replace(
        base,
        diffusion=replace(
            base.diffusion,
            stream_noising={"video": StreamNoisingSpec(frame_start=1, value_mask=window_mask)},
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
    from loongforge.embodied.model.arch.diffusion.loss import MaskedMean

    base = tiny_spec("vpp2")
    mask = LossMaskSpec("action_is_pad", dim_pad_key="action_dim_is_pad")
    with pytest.raises(ValueError, match="TokenMeanSquaredError"):
        replace(base, loss_masks={"action": mask})

    # Latent VideoLossMask (5-D element mask) + TokenMeanSquaredError without reducer fails fast.
    with pytest.raises(ValueError, match="TokenMeanSquaredError"):
        replace(
            base,
            losses=(
                LossSpec(
                    name="video_flow",
                    head="video_flow",
                    objective=TokenMeanSquaredError(axis=2),
                    loss_mask=VideoLossMask(base.geometry),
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
    aux_spec = replace(base, losses=aux_losses, loss_masks={"action": mask})
    assert aux_spec.effective_loss_mask(aux_spec.losses[2]) is None

    losses = tuple(
        replace(loss, objective=MeanSquaredError(), reducer=MaskedMean())
        if loss.name == "action_flow" else loss
        for loss in base.losses
    )
    spec = replace(base, losses=losses, loss_masks={"action": mask})
    model = world(spec)
    batch = fake_batch(spec)
    dim_pad = torch.zeros((batch["action"].shape[0], batch["action"].shape[-1]), dtype=torch.bool)
    dim_pad[:, -1] = True
    batch["action_dim_is_pad"] = dim_pad
    runtime = model.add_noise(batch, model.draw(batch))
    assert runtime.loss_valid["action"].shape == batch["action"].shape
    assert not runtime.loss_valid["action"][:, :, -1].any()
    loss, _ = model(batch)
    assert torch.isfinite(loss)

    error = torch.tensor([[[[1.0, 2.0]], [[3.0, 4.0]]]])
    valid = torch.tensor([[[[1, 0]]]], dtype=torch.uint8)
    reduced = MaskedMean()(error, valid=valid, active=torch.tensor([True]))
    torch.testing.assert_close(reduced, torch.tensor(2.0))
