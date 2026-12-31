# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``StreamCore``'s seven training steps: a real provider spec in, (loss, metrics) out.

Division of labour with ``test_composable_blocks.py``: that file drives the engine's
four-stage protocol by hand, while this one goes through
``StreamCore.forward``, the **single public entry point** (interface I4), and
checks six things:
  1. both buildable providers produce a 0-dim loss, and after backward every
     parameter has a gradient;
  2. the metrics key set **does not vary with configuration**: disabling a loss
     term only drives its weight to 0;
  3. ``WeightRamp`` reads ``global_step`` out of the batch, not from a counter
     the model keeps itself;
  4. weights live only on ``LossSpec``: a ``HeadSpec.weight`` other than 1.0
     is rejected when the spec is built;
  5. raw tensors are keyed by ``StreamSpec.batch_key``, and a missing key names
     that key in the error message;
  6. three paths that **raise on purpose** (per-axis noising, stream-side loss,
     no regression target found).

Geometry and widths always come from ``test_composable_blocks.tiny_spec``: the real
providers are 40 layers at width 5120, so a whole-model forward will not run on
CPU, and the seven-step orchestration is width independent.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import pytest
import torch

from loongforge.models.embodied.composable.diffusion.loss import Bsmntw
from loongforge.models.embodied.composable.diffusion.runtime import DiffusionDraw, DiffusionRuntime
from loongforge.models.embodied.composable.diffusion.spec import DiffusionSpec, StreamNoising
from loongforge.models.embodied.composable.diffusion.timesteps import RngPolicy, TimestepSampler
from loongforge.models.embodied.composable.factory.stream_core import STEP_HOOK_EVENTS, StreamCore
from loongforge.models.embodied.composable.losses.broadcast import BroadcastSpec
from loongforge.models.embodied.composable.losses.loss import FrameDeltaTarget, LossMaskSpec, LossSpec, WeightRamp
from loongforge.models.embodied.composable.spec.core import Spec
from loongforge.models.embodied.composable.spec.pairs import pairs
from loongforge.models.embodied.composable.spec.arch import ArchSpec
from loongforge.models.embodied.composable.streams.conditions import ConditionSpec, InjectionKind
from loongforge.models.embodied.composable.streams.engine import AttentionGroup, JointAttentionEngine
from loongforge.models.embodied.composable.visibility.mask import pack_key_masks

from test_composable_blocks import BATCH, CONTEXT_LEN, tiny_spec

# InternW0's four-term forward needs static delta queries and multi-frame memory;
# its training semantics are covered by test_composable_internw0_delta_training.py.
BUILDABLE = ("vpp2_composable", "fastwam_composable")


@pytest.fixture(params=BUILDABLE)
def spec(request) -> ArchSpec:
    """A production spec shrunk to test widths, for each buildable model."""
    return tiny_spec(request.param)


def world(spec: ArchSpec) -> StreamCore:
    """Assemble exactly as production does: spec plus engine plus layout.

    The backend is dense; backend negotiation is covered by the L1 cases.
    """
    return StreamCore(spec, engine=JointAttentionEngine(backend="dense"),
                      layout=spec.build_layout())


def fake_batch(spec: ArchSpec, **extra) -> dict:
    """The two key classes a batch owes: per-stream raw tensors and conditions.

    Stream keys are ``StreamSpec.batch_key`` (neither provider sets
    ``source_key``, so it falls back to the stream name). Condition keys follow
    ``ConditionSpec.source_key`` and widths follow ``ConditionSpec.width``,
    both being the only basis on which the consumer builds weights.

    A condition with an ``encoder`` is the **exception**: its width in the
    batch is ``source_width`` (the encoder's input width) while ``width`` is
    the post-encoder width. The shape given is ``[B, source_width]`` rather
    than ``[B, 1, source_width]`` because the legacy call site slices to two
    dimensions (``proprio[:, 0, :]`` at ``vpp2.py:845``); adding the token axis
    back is ``TokenEncoder``'s job.
    """
    geo = spec.geometry
    frames, height, width = geo.latent_grid
    batch: dict = {
        stream.batch_key: (
            torch.randn(BATCH, geo.latent_channels, frames, height, width)
            if stream.name == "video"
            else torch.randn(BATCH, geo.action_horizon, geo.action_dim))
        for stream in spec.streams
    }
    for cond in spec.conditions:
        if cond.kind is InjectionKind.CHANNEL_CONCAT and cond.encoder is not None:
            # The i2v encoder takes the conditioning-frame latents only
            batch[cond.source_key] = torch.randn(
                BATCH, geo.latent_channels, 1, height, width)
        elif cond.encoder is not None:
            batch[cond.source_key] = torch.randn(BATCH, cond.source_width)
        elif cond.kind is InjectionKind.CROSS_ATTENTION:
            batch[cond.source_key] = torch.randn(BATCH, CONTEXT_LEN,
                                                 cond.width)
        elif cond.kind is InjectionKind.CHANNEL_CONCAT:
            batch[cond.source_key] = torch.randn(BATCH, cond.width, frames,
                                                 height, width)
    batch.update(extra)
    return batch


def with_losses(spec: ArchSpec, *losses: LossSpec) -> ArchSpec:
    """Swap the loss table, keep the rest; ``replace`` re-runs V1-V9."""
    return replace(spec, losses=tuple(losses))


# ---- 1. it runs ----


@pytest.mark.parametrize("width", [2, 4])
def test_narrow_rope_heads_can_use_temporal_pairs_only(width):
    base = tiny_spec("fastwam_composable")
    group, = base.attention_groups
    streams = tuple(replace(stream, head_dim=width) for stream in group.streams)
    spec = replace(base, attention_groups=(replace(group, streams=streams),))
    model = world(spec)
    loss, _ = model(fake_batch(spec))
    assert torch.isfinite(loss)
    loss.backward()
    assert model.blocks["video"]._freqs.shape[-1] == width // 2


def test_forward_returns_a_scalar_loss_and_one_metric_per_term(spec):
    """I4's signature: ``(loss, metrics)`` with a 0-dim loss, not [B], not a dict.

    Every declared loss term also contributes a 0-dim metric and a recorded
    weight, and ``metrics["loss"]`` is the detached total.
    """
    loss, metrics = world(spec)(fake_batch(spec))
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    for term in spec.losses:
        assert metrics[f"loss_{term.name}"].ndim == 0
        assert metrics[f"{term.name}/weight"] == term.weight
    assert torch.equal(metrics["loss"], loss.detach())
    # The trainer averages over ranks only the keys that contain "loss" (T23).
    weights = {f"{term.name}/weight" for term in spec.losses}
    assert all("loss" in key for key in set(metrics) - weights)


def test_metrics_hold_tensors_not_python_floats(spec):
    """metrics carry detached tensors; ``float()`` would force a D2H sync a step.

    Formatting belongs to the trainer (I4'). What this case pins down is who
    is responsible for calling ``.item()``.
    """
    _, metrics = world(spec)(fake_batch(spec))
    for term in spec.losses:
        value = metrics[f"loss_{term.name}"]
        assert isinstance(value, torch.Tensor)
        assert not value.requires_grad


def test_backward_reaches_every_parameter(spec):
    """One backward must leave a gradient on every ``StreamCore`` parameter.

    Streams and heads are checked together. A missing gradient usually means a
    head was built but never called during the head step of the forward, or a
    loss term's weight is permanently 0. The forward shows nothing: the
    parameters still enter ``state_dict`` and still occupy memory.
    """
    model = world(spec)
    loss, _ = model(fake_batch(spec))
    loss.backward()
    missing = [name for name, param in model.named_parameters()
               if param.grad is None]
    assert not missing, missing


def test_condition_encoders_are_the_third_parameter_namespace(spec):
    """A condition with an ``encoder`` owns a ``condition_encoders.<name>`` level.

    Hanging it under a stream has two failure modes: one copy per target
    stream (that is a different model), or picking one stream as an arbitrary
    host (whose removal breaks the whole chain). The legacy checkpoint stores
    these weights as a top-level payload key beside ``mot``
    (``vpp2.py:1800-1801``), which says the same thing: they belong to no
    expert. Each of the two widths has one source: input is ``source_width``,
    output is the host slot's ``width``.
    """
    model = world(spec)
    want = {cond.name for cond in spec.conditions if cond.encoder is not None}
    assert set(model.condition_encoders) == want
    assert want - {"cond_latent"} == {"proprio"}
    # The i2v channel block owns no parameters, so only proprio has weights
    assert {key for key in model.state_dict()
            if key.startswith("condition_encoders.")} == \
        {"condition_encoders.proprio.weight", "condition_encoders.proprio.bias"}
    # Each of the two widths has one source: input is source_width, output is
    # the host slot's width
    assert tuple(model.condition_encoders["proprio"].weight.shape) == \
        (spec.condition("text").width, spec.condition("proprio").source_width)


def test_head_without_declared_conditions_receives_an_empty_read_only_mapping():
    class UnconditionalHead(torch.nn.Module):
        def __init__(self, *, spec, geometry, world):
            super().__init__()
            self.output_width = spec.output_width

        def forward(self, hidden, *, timestep_embedding, conditions):
            assert dict(conditions) == {}
            with pytest.raises(TypeError):
                conditions["text"] = None
            return hidden[..., :self.output_width]

    base = tiny_spec("fastwam_composable")
    action = replace(base.head("action_flow"), impl=Spec(UnconditionalHead))
    spec = replace(base, heads=(base.head("video_flow"), action))
    world(spec)(fake_batch(spec))


def test_head_reads_only_declared_conditions_with_masks_and_gradients():
    class TextHead(torch.nn.Module):
        def __init__(self, *, spec, geometry, world):
            super().__init__()
            self.output_width = spec.output_width

        def forward(self, hidden, *, timestep_embedding, conditions):
            assert tuple(conditions) == ("text",)
            text = conditions["text"]
            with pytest.raises(TypeError):
                conditions["other"] = text
            value = (text.value[:, :, 0] * text.key_valid).sum(dim=1)
            return value[:, None, None].expand(-1, hidden.shape[1], self.output_width)

    base = tiny_spec("fastwam_composable")
    text = replace(base.condition("text"), mask_key="context_mask")
    action = replace(base.head("action_flow"), impl=Spec(TextHead), conditions=("text",))
    loss = LossSpec(name="action", head=action.name, target_key="teacher")
    spec = replace(base, heads=(action,), conditions=(text, base.condition("proprio")), losses=(loss,))
    batch = fake_batch(spec)
    batch["teacher"] = torch.zeros_like(batch["action"])
    batch["context"] = torch.ones_like(batch["context"], requires_grad=True)
    batch["context_mask"] = torch.zeros(BATCH, CONTEXT_LEN, dtype=torch.bool)
    batch["context_mask"][:, 0] = True
    value, _ = world(spec)(batch)
    torch.testing.assert_close(value, torch.tensor(1.0))
    value.backward()
    grad = batch["context"].grad
    assert (grad[:, 0, 0] > 0).all()
    assert torch.count_nonzero(grad[:, 1:]) == 0


def test_head_condition_names_are_validated_at_construction():
    base = tiny_spec("fastwam_composable")
    head = base.head("action_flow")
    with pytest.raises(TypeError, match="conditions"):
        replace(head, conditions="text")
    with pytest.raises(ValueError, match="duplicates"):
        replace(head, conditions=("text", "text"))
    with pytest.raises(ValueError, match="does not consume conditions"):
        world(replace(base, heads=(base.head("video_flow"), replace(head, conditions=("text",)))))
    for name in ("missing", "proprio"):
        conditions = tuple(replace(cond, enabled=False) if cond.name == name else cond for cond in base.conditions)
        heads = (base.head("video_flow"), replace(head, conditions=(name,)))
        with pytest.raises(ValueError, match=f"HeadSpec.*{name}"):
            replace(base, heads=heads, conditions=conditions)


def test_loss_override_receives_runtime_and_head_outputs():
    class CustomModel(StreamCore):
        def compute_losses(self, runtime, outputs, *, step, batch=None):
            assert set(outputs) == {"video_flow", "action_flow"}
            return super().compute_losses(runtime, outputs, step=step, batch=batch)

    spec = tiny_spec("fastwam_composable")
    model = CustomModel(spec, engine=JointAttentionEngine(backend="dense"), layout=spec.build_layout())
    loss, _ = model(fake_batch(spec))
    assert torch.isfinite(loss)


def test_head_outputs_have_the_shape_of_the_raw_tensor(spec):
    """A head's output shape equals its stream's raw tensor shape, so no reshape.

    With differing shapes, MSE would broadcast and still return a number (see
    ``_check_same_shape``), so this invariant has to hold at the assembly
    layer rather than being patched up in the loss.
    """
    model = world(spec)
    batch = fake_batch(spec)
    runtime = model.add_noise(batch, model.draw(batch))
    for head in spec.heads:
        assert head.source_stream in runtime.targets
    loss, _ = model(batch)
    assert loss.ndim == 0


def test_timestep_dtype_follows_the_raw_tensor(spec):
    """Sigma and the training t follow the raw tensor's dtype (bf16), ``[B]``.

    Otherwise ``(1-t) * x_0`` would silently promote a bf16 tensor to fp32
    (``RngPolicy.sigma_dtype="like_sample"``, the default). Only streams with
    ``needs_timestep`` get a timestep at all.
    """
    model = world(spec)
    batch = fake_batch(spec)
    batch = {key: (value.to(torch.bfloat16)
                   if isinstance(value, torch.Tensor)
                   and value.is_floating_point() else value)
             for key, value in batch.items()}
    draw = model.draw(batch)
    expected = {name for name in spec.stream_names if spec.stream(name).needs_timestep}
    assert set(draw.sigma) == set(draw.model_timesteps) == set(draw.noise) == expected
    for value in (*draw.sigma.values(), *draw.model_timesteps.values()):
        assert value.dtype == torch.bfloat16
        assert value.shape == (BATCH,)


def test_float32_sigma_runs_a_bf16_forward_without_promoting_x_t(spec):
    """``sigma_dtype="float32"`` keeps sigma and t in float32 through a bf16 step.

    x_t stays bf16, and the time embedding takes the float32 t the way master's
    ``pre_dit`` does: cast to the weights' dtype.
    """
    timesteps = {name: replace(sampler, rng=RngPolicy(sigma_dtype="float32"))
                 for name, sampler in spec.diffusion.timesteps}
    spec = replace(spec, diffusion=replace(spec.diffusion, timesteps=pairs(timesteps)))
    model = world(spec).to(torch.bfloat16)
    batch = {key: (value.to(torch.bfloat16)
                   if isinstance(value, torch.Tensor) and value.is_floating_point() else value)
             for key, value in fake_batch(spec).items()}
    seen = {}
    model.register_step_hook(lambda m, event, value: seen.setdefault(event, value))
    loss, _ = model(batch)
    assert torch.isfinite(loss)
    draw, runtime = seen["draw"], seen["runtime"]
    for name in draw.sigma:
        assert draw.sigma[name].dtype == draw.model_timesteps[name].dtype == torch.float32
        assert runtime.noised[name].dtype == torch.bfloat16


# ---- 2 / 3. loss weights and the metric key set ----


def test_disabled_loss_keeps_its_metric_key_at_weight_zero():
    """Disabling a loss does not drop it from ``metrics``.

    Dropping the key would break downstream dashboards. Weight goes to 0 while
    the key stays, so a dashboard reads "this term is off" rather than "this
    term vanished".
    """
    spec = with_losses(
        tiny_spec("fastwam_composable"),
        LossSpec(name="video_flow", head="video_flow", enabled=False),
        LossSpec(name="action_flow", head="action_flow"))
    loss, metrics = world(spec)(fake_batch(spec))
    assert "loss_video_flow" in metrics
    assert metrics["video_flow/weight"] == 0.0
    assert metrics["action_flow/weight"] == 1.0
    # The disabled term still enters the sum, at weight 0, so the total equals
    # the remaining term.
    assert torch.allclose(loss, metrics["loss_action_flow"])


def test_weight_ramp_reads_the_global_step_from_the_batch():
    """``WeightRamp`` is a function of the ``global_step`` carried in the batch.

    A counter kept by the model itself would diverge from the trainer's step in
    two places: gradient accumulation (several forwards per step) and resuming
    from a checkpoint. Both show up as a weight curve that disagrees with the
    step numbers in the log.
    """
    ramp = WeightRamp(start_step=0, end_step=10, start_value=0.0,
                      end_value=1.0)
    spec = with_losses(
        tiny_spec("fastwam_composable"),
        LossSpec(name="video_flow", head="video_flow", ramp=ramp),
        LossSpec(name="action_flow", head="action_flow"))
    model, batch = world(spec), fake_batch(spec)
    for step, want in ((0, 0.0), (5, 0.5), (10, 1.0), (99, 1.0)):
        _, metrics = model({**batch, "global_step": step})
        assert metrics["video_flow/weight"] == pytest.approx(want)
    # No ``global_step`` means step 0, not an error: the evaluation path goes
    # through this same forward.
    model.eval()
    _, metrics = model(batch)
    assert metrics["video_flow/weight"] == pytest.approx(0.0)


def test_training_a_ramped_loss_without_a_step_is_rejected():
    """Without ``global_step`` the ramp would stay at step 0, silently (v2 §1.9)."""
    ramp = WeightRamp(start_step=0, end_step=10, start_value=0.0, end_value=1.0)
    spec = with_losses(
        tiny_spec("fastwam_composable"),
        LossSpec(name="video_flow", head="video_flow", ramp=ramp),
        LossSpec(name="action_flow", head="action_flow"))
    model = world(spec)
    with pytest.raises(ValueError, match="no global_step"):
        model(fake_batch(spec))


def test_weight_written_on_the_head_is_rejected():
    """The weight belongs to ``LossSpec``. Writing one in each of two places
    would leave only one of them in effect, with nothing to show which.

    The providers already follow this ruling (all five weights live on
    ``LossSpec``). This test turns "somebody moved it back onto ``HeadSpec``"
    into a failure when the spec is built, before any step runs, instead of a
    silent reweighting.
    """
    base = tiny_spec("fastwam_composable")
    heads = tuple(replace(head, weight=0.5) if head.name == "video_flow"
                  else head for head in base.heads)
    with pytest.raises(ValueError, match="HeadSpec.weight must stay 1.0"):
        replace(base, heads=heads)


# ---- 5. the batch keys of the raw tensors ----


def test_missing_raw_tensor_names_the_batch_key(spec):
    """A missing key must put the ``batch_key`` itself in the error message.

    The old code did ``batch["latents"]`` directly, so the message carried only
    ``'latents'`` and did not say which stream asked for it. With two streams
    both pulling raw tensors out of the batch, that left guessing.
    """
    model = world(spec)
    batch = fake_batch(spec)
    key = spec.stream("action").batch_key
    del batch[key]
    with pytest.raises(KeyError, match=key):
        model(batch)


def test_stream_names_come_from_the_spec_not_the_batch(spec):
    """Extra, unrelated keys are not an error: a real batch also carries
    training-side entries such as labels and masks."""
    loss, _ = world(spec)(fake_batch(spec, task_description="pick up the cube"))
    assert loss.ndim == 0


# ---- 6. the three paths that raise on purpose ----


def _unweighted_fastwam_spec():
    # Sampler and layout checks should exercise their own contracts independently of timestep weights.
    spec = tiny_spec("fastwam_composable")
    return replace(spec, losses=tuple(replace(loss, weight_of=None) for loss in spec.losses))


def test_per_axis_noising_raises_instead_of_broadcasting():
    """A per-frame timestep *raises* in the default ``add_noise``.

    It does not broadcast itself into a shape that happens to multiply.
    ``BroadcastSpec.expand`` produces the token shape ``[B, total, 1]``, while
    noising happens on the raw tensor ``[B, C, F, H, W]``. The axes do not line
    up, yet ``[B, 1, 1]`` multiplies a 5-D tensor just fine, which would
    silently downgrade per-frame noise to per-sample noise.
    """
    base = _unweighted_fastwam_spec()
    per_frame = TimestepSampler(
        distribution=base.diffusion.sampler_for("video").distribution,
        broadcast=BroadcastSpec(axes=("frame",)))
    spec = replace(base, diffusion=replace(
        base.diffusion,
        timesteps=pairs({**dict(base.diffusion.timesteps), "video": per_frame})))
    with pytest.raises(NotImplementedError, match="samples its timestep per axis"):
        world(spec)(fake_batch(spec))


def test_stream_side_loss_raises_until_the_semantics_are_settled():
    """The ``LossSpec.stream`` side (loss on the residual itself) is still
    missing an unpatchify step.

    The residual is token-shaped while the target is raw-tensor-shaped, and who
    owns the step in between has not been settled, so the code raises instead
    of guessing.
    """
    spec = with_losses(
        tiny_spec("fastwam_composable"),
        LossSpec(name="video_flow", stream="video"),
        LossSpec(name="action_flow", head="action_flow"))
    with pytest.raises(NotImplementedError, match="The semantics of a stream-side loss"):
        world(spec)(fake_batch(spec))


def test_loss_target_error_lists_both_candidate_keys():
    """When no regression target is found, the message lists both candidate
    keys: the head name and the source stream name.

    If a missing target degraded to a zero tensor, the symptom would be a loss
    that is identically 0, which reads on a dashboard as "this term converged
    beautifully". So the code raises, and names both keys worth checking.
    """
    spec = tiny_spec("fastwam_composable")
    model = world(spec)
    loss = spec.losses[0]
    head = spec.head(str(loss.head))
    empty = DiffusionRuntime(timesteps={}, noised={}, noise={}, targets={})
    with pytest.raises(KeyError) as info:
        model._loss_target(loss, head, empty)
    message = str(info.value)
    assert str(loss.head) in message
    assert head.source_stream in message


def test_internw0_delta_base_heads_build_without_track():
    model = world(tiny_spec("internw0_delta"))
    assert set(model.heads) == {"video_flow", "action_flow", "future_delta", "semantic_future"}


# ---- step 1: one draw, in the declared order ----


def _replay(model: StreamCore, batch: dict, draws: tuple[str, str]) -> dict:
    """Draw by hand, stream by stream in the declared key order."""
    out = {}
    for name, sampler in model.spec.diffusion.timesteps:
        raw = batch[model.spec.stream(name).batch_key]
        for kind in draws:
            out[name, kind] = (torch.randn_like(raw) if kind == "noise" else
                               sampler.sample(raw.shape[0], device=raw.device, dtype=torch.float32))
    return out


@pytest.mark.parametrize("order", ["noise_first", "t_first"])
def test_draw_follows_the_declared_order(order):
    """Streams in ``DiffusionSpec.timesteps`` key order, ``RngPolicy.order`` within.

    Either order leaves the generator in the same state (same draws, other
    sequence), so the values are compared, and the opposite order must miss.
    """
    spec = tiny_spec("vpp2_composable")
    rng = RngPolicy(order=order)
    spec = replace(spec, diffusion=replace(spec.diffusion, timesteps=tuple(
        (name, replace(sampler, rng=rng)) for name, sampler in spec.diffusion.timesteps)))
    model = world(spec)
    batch = fake_batch(spec)
    torch.manual_seed(3)
    draw = model.draw(batch)
    torch.manual_seed(3)
    manual = _replay(model, batch, rng.draws)
    torch.manual_seed(3)
    swapped = _replay(model, batch, rng.draws[::-1])
    steps = spec.diffusion.schedule.num_train_timesteps
    for name in spec.diffusion.timestep_streams:
        sigma, t = rng.quantize(manual[name, "timestep"], num_train_timesteps=steps,
                                sample_dtype=batch[name].dtype)
        assert torch.equal(draw.noise[name], manual[name, "noise"])
        assert torch.equal(draw.sigma[name], sigma)
        assert torch.equal(draw.model_timesteps[name], t)
    assert not torch.equal(draw.noise["action"], swapped["action", "noise"])


def test_add_noise_consumes_the_draw_and_draws_nothing(spec):
    model = world(spec)
    batch = fake_batch(spec)
    draw = model.draw(batch)
    state = torch.get_rng_state()
    runtime = model.add_noise(batch, draw)
    assert torch.equal(torch.get_rng_state(), state)
    for name in draw.noise:
        assert runtime.noise[name] is draw.noise[name]
        assert runtime.timesteps[name] is draw.sigma[name]
        assert runtime.model_timesteps[name] is draw.model_timesteps[name]


def test_engine_receives_the_training_timestep_not_sigma():
    """The time embeddings read ``sigma * num_train_timesteps`` (Wan: 0..1000)."""
    spec = tiny_spec("vpp2_composable")
    model = world(spec)
    seen = {}
    for name, block in model.blocks.items():
        def prepare(x, *, timestep=None, _name=name, _prepare=block.prepare, **kwargs):
            seen[_name] = timestep
            return _prepare(x, timestep=timestep, **kwargs)
        block.prepare = prepare
    batch = fake_batch(spec)
    torch.manual_seed(1)
    draw = model.draw(batch)
    torch.manual_seed(1)
    model(batch)
    for name in spec.diffusion.timestep_streams:
        assert torch.equal(seen[name], draw.model_timesteps[name])
    assert bool((seen["video"] == 1000).all())


def test_overriding_the_removed_sample_timesteps_is_rejected():
    """forward no longer calls it, so an override would silently be dead code."""
    with pytest.raises(TypeError, match="replaced by draw"):
        class Legacy(StreamCore):  # noqa: F841 -- definition itself must fail
            def sample_timesteps(self, batch):
                return {}


def test_bsmntw_on_a_constant_timestep_stream_is_rejected():
    """At sigma=1 the bsmntw weight is exactly 0: a dead loss term (v2 T24)."""
    with pytest.raises(ValueError, match="exactly 0"):
        with_losses(tiny_spec("vpp2_composable"),
                    LossSpec(name="video_flow", head="video_flow", weight_of=Bsmntw()),
                    LossSpec(name="action_flow", head="action_flow"))


def test_timestep_weight_on_a_stream_without_timesteps_is_rejected():
    """compute_losses only weights a stream that draws a timestep; elsewhere the
    weight would be skipped without a word."""
    base = tiny_spec("fastwam_composable")
    group = base.attention_groups[0]
    streams = tuple(replace(stream, needs_timestep=False, timestep_embed_width=None)
                    if stream.name == "action" else stream for stream in group.streams)
    timesteps = {name: sampler for name, sampler in base.diffusion.timesteps
                 if name != "action"}
    losses = tuple(replace(loss, weight_of=Bsmntw()) if loss.head == "action_flow" else loss
                   for loss in base.losses)
    with pytest.raises(ValueError, match="draws none"):
        replace(base, attention_groups=(replace(group, streams=streams),),
                diffusion=replace(base.diffusion, timesteps=pairs(timesteps)),
                losses=losses)


def _no_timestep_action_spec():
    """fastwam with the action stream a pure condition stream (needs_timestep=False)."""
    base = tiny_spec("fastwam_composable")
    group = base.attention_groups[0]
    streams = tuple(replace(stream, needs_timestep=False, timestep_embed_width=None)
                    if stream.name == "action" else stream for stream in group.streams)
    timesteps = {name: sampler for name, sampler in base.diffusion.timesteps if name != "action"}
    losses = tuple(replace(loss, weight_of=None) if loss.head == "action_flow" else loss
                   for loss in base.losses)
    return replace(base, attention_groups=(replace(group, streams=streams),),
                   diffusion=replace(base.diffusion, timesteps=pairs(timesteps)),
                   losses=losses)


def test_no_timestep_stream_carries_its_batch_tensor_in_runtime_raw():
    """A ``needs_timestep=False`` stream is not noised; its clean batch tensor
    rides ``DiffusionRuntime.raw`` and the default ``stream_inputs`` feeds it."""
    spec = _no_timestep_action_spec()
    model = world(spec)
    batch = fake_batch(spec)
    runtime = model.add_noise(batch, model.draw(batch))
    assert set(runtime.noised) == {"video"}
    assert runtime.raw["action"] is batch["action"]
    assert runtime.sample is batch
    inputs = model.stream_inputs(runtime)
    assert inputs["action"] is batch["action"]
    assert torch.equal(inputs["video"], runtime.noised["video"])


def test_no_timestep_stream_missing_from_batch_still_raises():
    """``stream_inputs`` only synthesizes an input from ``batch_key``; absent
    from both ``noised`` and the batch it still names the stream."""
    spec = replace(_no_timestep_action_spec(), loss_masks=())
    model = world(spec)
    batch = fake_batch(spec)
    batch.pop("action")
    runtime = model.add_noise(batch, model.draw(batch))
    with pytest.raises(KeyError, match="have no raw tensor"):
        model.stream_inputs(runtime)


def test_stream_core_forwards_the_batch_to_every_prepare():
    """Step 5 hands ``runtime.sample`` (the whole batch) to every stream."""
    spec = tiny_spec("fastwam_composable")
    model = world(spec)
    seen = {}
    for name, block in model.blocks.items():
        def prepare(x, *, timestep=None, sample=None, _name=name, _prepare=block.prepare, **kwargs):
            seen[_name] = sample
            return _prepare(x, timestep=timestep, sample=sample, **kwargs)
        block.prepare = prepare
    batch = fake_batch(spec)
    model(batch)
    assert set(seen) == set(model.blocks)
    assert all(sample is batch for sample in seen.values())


# ---- step hook: read-only observation of steps 1, 3, 6 and 7 ----


def test_step_hook_reports_each_stage_once_in_order(spec):
    model = world(spec)
    seen = []
    handle = model.register_step_hook(lambda m, event, value: seen.append((m, event, value)))
    batch = fake_batch(spec)
    loss, metrics = model(batch)
    assert [event for _, event, _ in seen] == list(STEP_HOOK_EVENTS)
    assert all(m is model for m, _, _ in seen)
    draw, runtime, outputs, (hook_loss, hook_metrics) = (value for _, _, value in seen)
    assert isinstance(draw, DiffusionDraw) and isinstance(runtime, DiffusionRuntime)
    assert all(runtime.noise[name] is draw.noise[name] for name in draw.noise)
    assert set(outputs) == {head.name for head in spec.heads}
    assert hook_loss is loss and dict(hook_metrics) == metrics
    handle.remove()
    model(batch)
    assert len(seen) == len(STEP_HOOK_EVENTS)


def test_step_hook_is_read_only_and_leaves_the_step_unchanged(spec):
    """Same seed, same loss and generator state with or without an observer."""
    model = world(spec)
    batch = fake_batch(spec)
    torch.manual_seed(5)
    expected, _ = model(batch)
    state = torch.get_rng_state()

    def hook(m, event, value):
        if event == "outputs":
            with pytest.raises(TypeError):
                value["extra"] = None
        return "ignored"

    model.register_step_hook(hook)
    torch.manual_seed(5)
    loss, _ = model(batch)
    assert torch.equal(loss, expected)
    assert torch.equal(torch.get_rng_state(), state)


# ---- clean prefix frames and batch padding (Lane C v2 §1.3, §1.16, T36, T37) ----


def _zero_outputs(runtime: DiffusionRuntime) -> dict:
    return {"video_flow": torch.zeros_like(runtime.targets["video"]),
            "action_flow": torch.zeros_like(runtime.targets["action"])}


def _video_loss(model: StreamCore, runtime: DiffusionRuntime, outputs: dict) -> torch.Tensor:
    return model.compute_losses(runtime, outputs, step=0)[1]["loss_video_flow"]


def test_clean_prefix_frames_go_in_as_x0_and_stay_out_of_the_loss():
    """fastwam's first latent frame (``TokenTimestep(clean_prefix=1)``): x_t is
    x_0 there and the plain noising elsewhere, the target is untouched, and the
    video loss never sees frame 0 (``mot/fastwam.py:529``, ``:597-600``)."""
    spec = tiny_spec("fastwam_composable")
    assert spec.stream("video").token_timestep.clean_prefix == 1
    model = world(spec)
    batch = fake_batch(spec)
    runtime = model.add_noise(batch, model.draw(batch))
    clean, eps = batch["video"], runtime.noise["video"]
    sigma = runtime.timesteps["video"].to(clean.dtype).view(-1, 1, 1, 1, 1)
    schedule = spec.diffusion.schedule
    assert torch.equal(runtime.noised["video"][:, :, :1], clean[:, :, :1])
    assert torch.equal(runtime.noised["video"][:, :, 1:],
                       schedule.add_noise(clean, eps, sigma)[:, :, 1:])
    assert torch.equal(runtime.targets["video"], schedule.target(clean, eps, sigma))
    outputs = _zero_outputs(runtime)
    base = _video_loss(model, runtime, outputs)
    outputs["video_flow"][:, :, :1] = 1e3
    assert torch.equal(_video_loss(model, runtime, outputs), base)
    outputs["video_flow"][:, :, 1:] = 1.0
    assert not torch.equal(_video_loss(model, runtime, outputs), base)


def test_clean_prefix_needs_the_raw_video_shape():
    spec = tiny_spec("fastwam_composable")
    model = world(spec)
    batch = fake_batch(spec)
    batch["video"] = batch["video"][:, :, :1]
    with pytest.raises(ValueError, match="keeps its first 1 latent frames clean"):
        model.add_noise(batch, model.draw(batch))


def test_padded_action_steps_drop_out_except_the_kept_ones():
    """vpp2 counts ``~(action_is_pad & ~action_terminal_mask)`` (master
    ``_training_loss_action_only``); a batch without the keys masks nothing."""
    spec = tiny_spec("vpp2_composable")
    model = world(spec)
    pad = torch.tensor([[False, False, True, True], [False, True, True, True]])
    keep = torch.tensor([[False, False, True, False], [False] * 4])
    batch = fake_batch(spec, action_is_pad=pad, action_terminal_mask=keep)
    runtime = model.add_noise(batch, model.draw(batch))
    assert torch.equal(runtime.loss_valid_mask["action"], ~(pad & ~keep))
    plain = fake_batch(spec)
    assert model.add_noise(plain, model.draw(plain)).loss_valid_mask == {}


def test_all_padded_action_steps_give_a_zero_action_loss():
    """A sample with no valid step contributes 0, not NaN (v2 T21)."""
    spec = tiny_spec("vpp2_composable")
    pad = torch.ones(BATCH, spec.geometry.action_horizon, dtype=torch.bool)
    _, metrics = world(spec)(fake_batch(spec, action_is_pad=pad))
    assert metrics["loss_action_flow"].item() == 0.0


def test_video_frame_padding_drops_the_clean_prefix_column():
    """``image_is_pad`` folds onto latent frames, then the clean first frame's
    column goes, as fastwam's video loss does (``mot/fastwam.py:487-499``).

    13 pixel frames make 4 latent frames: the first alone, then 4 pixel frames
    each. Padding pixel frames 7-12 pads only latent frame 3, since latent
    frame 2 (pixel frames 5-8) is padding only when all of its frames are.
    """
    base = tiny_spec("fastwam_composable")
    masks = (("video", LossMaskSpec("image_is_pad", unit="video_frame")),)
    spec = replace(base, loss_masks=masks)
    model = world(spec)
    assert (spec.geometry.num_frames, spec.geometry.latent_grid[0]) == (13, 4)
    pad = torch.zeros(BATCH, spec.geometry.num_frames, dtype=torch.bool)
    pad[1, 7:] = True
    batch = fake_batch(spec, image_is_pad=pad)
    full = spec.loss_mask_of("video").valid(
        batch, model._raw_tensor(batch, spec.stream("video")), stream="video",
        temporal_stride=spec.geometry.vae_temporal_stride)
    assert full.tolist() == [[True] * 4, [True, True, True, False]]
    runtime = model.add_noise(batch, model.draw(batch))
    assert runtime.loss_valid_mask["video"].tolist() == [[True, True, True], [True, True, False]]


def test_loss_mask_on_an_unknown_stream_is_rejected():
    base = tiny_spec("vpp2_composable")
    with pytest.raises(ValueError, match="loss_masks names unknown streams"):
        replace(base, loss_masks=(("text", LossMaskSpec("context_mask")),))


@pytest.mark.parametrize("bad", [
    {"video": StreamNoising()},
    [("video", StreamNoising())],
    (["video", StreamNoising()],),
    (("video",),),
    ((1, StreamNoising()),),
    (("video", object()),),
])
def test_stream_noising_rejects_invalid_declarations(bad):
    with pytest.raises(TypeError, match="stream_noising"):
        DiffusionSpec(timesteps=(), stream_noising=bad)


def test_stream_noising_rejects_duplicate_and_unknown_streams():
    base = tiny_spec("fastwam_composable")
    with pytest.raises(ValueError, match="stream_noising.*duplicate.*video"):
        replace(base.diffusion, stream_noising=(
            ("video", StreamNoising()), ("video", StreamNoising(frame_start=1)),
        ))
    with pytest.raises(ValueError, match="stream_noising.*unknown.*timesteps"):
        replace(base, diffusion=replace(base.diffusion, stream_noising=(("unknown", StreamNoising()),)))


def test_stream_noising_preserves_declaration_order_and_default_policy():
    base = tiny_spec("fastwam_composable").diffusion
    video = StreamNoising(frame_start=1)
    action = StreamNoising()
    policies = (("action", action), ("video", video))
    spec = replace(base, stream_noising=policies)
    assert spec.stream_noising == policies
    assert spec.noising_for("video") is video
    assert spec.noising_for("action") is action
    assert base.stream_noising == ()
    assert base.noising_for("video") == StreamNoising()


@pytest.mark.parametrize("policy", (StreamNoising(), StreamNoising(value_mask=lambda batch, raw: None)))
def test_empty_noising_policy_preserves_noncontiguous_draws(policy):
    spec = tiny_spec("vpp2_composable")
    batch = fake_batch(spec)
    batch["action"] = batch["action"].transpose(0, 1).contiguous().transpose(0, 1)
    assert not batch["action"].is_contiguous()
    plain = world(spec)
    # Policy lookup must not change the sampler's draw order.
    policies = (("action", policy), ("video", StreamNoising()))
    scoped = world(replace(spec, diffusion=replace(spec.diffusion, stream_noising=policies)))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        expected = plain.draw(batch)
        rng = torch.get_rng_state()
        torch.manual_seed(17)
        actual = scoped.draw(batch)
        assert torch.equal(torch.get_rng_state(), rng)
    torch.testing.assert_close(actual.noise["action"], expected.noise["action"], rtol=0, atol=0, check_stride=True)
    assert torch.equal(actual.model_timesteps["action"], expected.model_timesteps["action"])


@pytest.mark.parametrize("stream", ("video", "action"))
def test_add_noise_rejects_broadcastable_epsilon(stream):
    base = tiny_spec("fastwam_composable")
    spec = replace(base, diffusion=replace(
        base.diffusion, stream_noising=(("video", StreamNoising(frame_start=1)),)))
    model = world(spec)
    batch = fake_batch(spec)
    draw = model.draw(batch)
    eps = draw.noise[stream]
    # After slicing off frame zero, one remaining frame would broadcast to the window.
    short = eps[:, :, :2] if stream == "video" else eps[:1]
    with pytest.raises(ValueError, match=rf"{stream}.*DiffusionDraw.noise.*shape"):
        model.add_noise(batch, replace(draw, noise={**draw.noise, stream: short}))


def test_external_draw_zeros_memory_and_preserves_the_callers_noise():
    base = tiny_spec("fastwam_composable")
    calls = []

    def all_valid(batch, raw):
        calls.append(None)
        return None

    policy = StreamNoising(frame_start=1, value_mask=all_valid)
    spec = replace(base, diffusion=replace(base.diffusion, stream_noising=(("video", policy),)))
    model = world(spec)
    batch = fake_batch(spec)
    draw = model.draw(batch)
    model.add_noise(batch, draw)
    assert len(calls) == 1
    eps = torch.ones_like(batch["video"])
    manual = DiffusionDraw({**draw.noise, "video": eps}, draw.sigma, draw.model_timesteps)
    rng = torch.get_rng_state()
    runtime = model.add_noise(batch, manual)
    assert len(calls) == 2
    assert torch.equal(torch.get_rng_state(), rng)
    assert eps.eq(1).all()
    assert not runtime.noise["video"][:, :, :1].any()
    assert runtime.noise["video"][:, :, 1:].eq(1).all()
    assert not runtime.targets["video"][:, :, :1].any()


@pytest.mark.parametrize("bad", [True, torch.tensor([float("nan")])])
def test_value_mask_requires_bool_tensor_or_none(bad):
    base = tiny_spec("fastwam_composable")
    policy = StreamNoising(value_mask=lambda batch, raw: bad)
    spec = replace(base, diffusion=replace(base.diffusion, stream_noising=(("action", policy),)))
    with pytest.raises(TypeError, match="action.*value_mask.*bool"):
        world(spec).draw(fake_batch(spec))


def test_frame_operations_reject_incompatible_streams_at_construction():
    spec = tiny_spec("vpp2_composable")
    with pytest.raises(ValueError, match="action.*frame_start.*5-D"):
        policy = StreamNoising(frame_start=1)
        replace(spec, diffusion=replace(spec.diffusion, stream_noising=(("action", policy),)))
    with pytest.raises(ValueError, match="video.*frame_start.*must leave"):
        policy = StreamNoising(frame_start=spec.geometry.latent_grid[0])
        replace(spec, diffusion=replace(spec.diffusion, stream_noising=(("video", policy),)))
    with pytest.raises(ValueError, match="FrameDeltaTarget.*5-D.*action"):
        replace(spec, losses=(replace(spec.losses[0], target_fn=FrameDeltaTarget(stream="action")),))


def test_stream_noising_window_and_value_mask_preserve_clean_prefix_and_rng():
    """``StreamNoising`` draws window-only noise, zeros invalid cells and keeps prefix clean."""
    base = tiny_spec("fastwam_composable")
    diffusion = replace(
        base.diffusion,
        stream_noising=(
            ("video", StreamNoising(frame_start=1, value_mask=lambda batch, raw: batch["video_valid"])),
            ("action", StreamNoising(value_mask=lambda batch, raw: batch["action_valid"])),
        ),
    )
    spec = replace(base, diffusion=diffusion)
    model = world(spec)
    batch = fake_batch(spec)
    video_valid = torch.ones((BATCH, 1, 1, *batch["video"].shape[-2:]), dtype=torch.bool)
    video_valid[:, :, :, -1:, :] = False
    action_valid = torch.ones_like(batch["action"], dtype=torch.bool)
    action_valid[:, -1:, :] = False
    batch["video_valid"] = video_valid
    batch["action_valid"] = action_valid

    torch.manual_seed(0)
    draw = model.draw(batch)
    runtime = model.add_noise(batch, draw)
    assert torch.equal(draw.noise["video"][:, :, :1], torch.zeros_like(batch["video"][:, :, :1]))
    assert torch.equal(runtime.targets["video"][:, :, :1], torch.zeros_like(batch["video"][:, :, :1]))
    expected_prefix = batch["video"][:, :, :1].masked_fill(~video_valid, 0.0)
    assert torch.equal(runtime.noised["video"][:, :, :1], expected_prefix)
    assert (runtime.noised["video"][:, :, :, -1:, :] == 0).all()
    assert (runtime.targets["video"][:, :, :, -1:, :] == 0).all()
    assert (runtime.noised["action"][:, -1:, :] == 0).all()
    assert (runtime.targets["action"][:, -1:, :] == 0).all()

    with pytest.raises(ValueError, match="frame_start=2 exceeds TokenTimestep.clean_prefix=1"):
        bad_diffusion = replace(
            base.diffusion,
            stream_noising=(("video", StreamNoising(frame_start=2)),),
        )
        replace(base, diffusion=bad_diffusion)


def test_noising_window_without_clean_prefix_cannot_create_zero_supervision():
    base = tiny_spec("vpp2_composable")
    with pytest.raises(ValueError, match="frame_start.*requires TokenTimestep.clean_prefix"):
        policy = StreamNoising(frame_start=1)
        replace(base, diffusion=replace(base.diffusion, stream_noising=(("video", policy),)))


def test_invalid_layout_and_attention_results_name_the_hook():
    base = tiny_spec("fastwam_composable")
    with pytest.raises(ValueError, match="layout_transform must return TokenLayout"):
        replace(base, layout_transform=lambda layout: None)
    spec = replace(base, attention_masks=lambda *args: None)
    model = world(spec)
    batch = fake_batch(spec)
    with pytest.raises(TypeError, match="attention_masks must return.*key_valid.*query_valid"):
        model.add_noise(batch, model.draw(batch))


def test_layout_transform_must_preserve_the_declared_stream_order():
    def swap_names(layout):
        first, second = layout.segments
        return replace(layout, segments=(
            replace(first, stream=second.stream), replace(second, stream=first.stream),
        ))

    with pytest.raises(ValueError, match="layout_transform.*stream order"):
        replace(tiny_spec("fastwam_composable"), layout_transform=swap_names)


def test_sampler_axes_are_checked_against_the_final_layout_at_construction():
    base = _unweighted_fastwam_spec()
    samplers = dict(base.diffusion.timesteps)
    samplers["video"] = replace(samplers["video"], broadcast=BroadcastSpec(("extra",)))
    diffusion = replace(base.diffusion, timesteps=pairs(samplers))
    with pytest.raises(ValueError, match="extra"):
        replace(base, diffusion=diffusion)

    def add_label(layout):
        return layout.with_labels(extra=torch.arange(layout.total))

    with torch.device("meta"):
        spec = replace(base, diffusion=diffusion, layout_transform=add_label)
    layout = spec.build_layout()
    assert layout.labels_of("extra").device.type == "cpu"
    assert not base.build_layout().has_label("extra")
    with pytest.raises(ValueError, match="extra"):
        replace(spec, layout_transform=None)


def test_stream_loss_masks_reject_mutable_or_duplicate_declarations():
    base = tiny_spec("vpp2_composable")
    with pytest.raises(TypeError, match="loss_masks.*tuple"):
        replace(base, loss_masks=dict(base.loss_masks))
    with pytest.raises(ValueError, match="loss_masks.*duplicate"):
        replace(base, loss_masks=base.loss_masks * 2)
    assert base.loss_mask_of("video") is None


def test_invalid_stream_loss_mask_is_a_spec_error():
    with pytest.raises(ValueError, match="loss_masks.*action.*LossMaskBuilder"):
        replace(tiny_spec("vpp2_composable"), loss_masks=(("action", object()),))


@pytest.mark.parametrize("bad", ("short_batch", "wrong_length", "key_dtype", "query_dtype", "query_batch", "unknown"))
def test_attention_masks_are_validated_before_group_slicing(bad):
    base = tiny_spec("fastwam_composable")
    layout = base.build_layout()
    if bad == "short_batch":
        keys = pack_key_masks(layout, {s.stream: torch.ones(1, s.length, dtype=torch.bool) for s in layout.segments})
        masks = keys, {}
    elif bad == "wrong_length":
        masks = torch.ones(BATCH, layout.total + 1, dtype=torch.bool), {}
    elif bad == "key_dtype":
        masks = torch.ones(BATCH, layout.total), {}
    elif bad == "query_batch":
        masks = None, {"video": torch.ones(1, layout.range_of("video").length, dtype=torch.bool)}
    else:
        name = "video" if bad == "query_dtype" else "unknown"
        masks = None, {name: torch.ones(BATCH, layout.range_of("video").length)}
    spec = replace(base, attention_masks=lambda *args: masks)
    model = world(spec)
    batch = fake_batch(spec)
    with pytest.raises((ValueError, KeyError), match="key_valid|query_valid|unknown"):
        model.add_noise(batch, model.draw(batch))


@pytest.mark.parametrize("bad", [(None,), (None, None), (None, []), (None, {}, {})])
def test_attention_masks_require_a_pair_with_a_query_mapping(bad):
    spec = replace(tiny_spec("fastwam_composable"), attention_masks=lambda *args: bad)
    model = world(spec)
    batch = fake_batch(spec)
    with pytest.raises(TypeError, match="attention_masks.*query_valid"):
        model.add_noise(batch, model.draw(batch))


def test_query_only_attention_masks_snapshot_the_hook_mapping():
    base = tiny_spec("fastwam_composable")
    valid = torch.ones(BATCH, base.geometry.action_horizon, dtype=torch.bool)
    source = {"action": valid}
    spec = replace(base, attention_masks=lambda *args: (None, source))
    model = world(spec)
    batch = fake_batch(spec)
    runtime = model.add_noise(batch, model.draw(batch))
    source.clear()
    assert runtime.key_valid is None
    assert runtime.query_valid["action"] is valid


def test_stream_core_attention_masks_populates_runtime_masks():
    """Attention masks populate key and query validity independently of the loss mask."""
    base = tiny_spec("vpp2_composable")

    def build_masks(batch, model_spec, layout, clean_streams):
        del batch, model_spec
        bsz = clean_streams["video"].shape[0]
        return (
            torch.ones(bsz, layout.total, dtype=torch.bool),
            {"video": torch.ones(bsz, layout.range_of("video").length, dtype=torch.bool)},
        )

    spec = replace(base, attention_masks=build_masks)
    model = world(spec)
    batch = fake_batch(spec)
    runtime = model.add_noise(batch, model.draw(batch))
    assert runtime.key_valid is not None and runtime.key_valid.shape == (BATCH, model.layout.total)
    assert "video" in runtime.query_valid
    assert runtime.loss_valid_mask == {}


def test_attention_groups_slice_static_and_runtime_masks_in_layout_order(monkeypatch):
    base = tiny_spec("fastwam_composable")
    groups = tuple(AttentionGroup((stream,), num_layers=stream.num_layers) for stream in base.streams)
    layout = base.build_layout()
    keys = torch.ones(BATCH, layout.total, dtype=torch.bool)
    keys[0, 1] = False
    keys[1, -1] = False
    queries = torch.ones(BATCH, layout.range_of("action").length, dtype=torch.bool)
    queries[0, -1] = False
    spec = replace(base, attention_groups=groups,
                   attention_masks=lambda *args: (keys, {"action": queries}))
    model = world(spec)
    reference = world(base).plans[0]
    seen = []
    run = model.engine.run

    def check_run(group, inputs, modules, plan, group_layout, **kwargs):
        name, = group.stream_names
        segment = layout.range_of(name)
        region = slice(segment.start, segment.stop)
        assert group_layout.stream_names == (name,) and group_layout is plan.layout
        assert torch.equal(plan.structural, reference.structural[region, region])
        assert torch.equal(plan.key_valid, keys[:, region])
        assert kwargs.get("query_valid") == ({"action": queries} if name == "action" else None)
        seen.append(name)
        return run(group, inputs, modules, plan, group_layout, **kwargs)

    monkeypatch.setattr(model.engine, "run", check_run)
    loss, _ = model(fake_batch(spec))
    assert loss.isfinite() and seen == ["video", "action"]
    loss.backward()
    assert all(plan.key_valid is None for plan in model.plans.values())


def test_diffusion_spec_validates_samplers_freezes_snapshot_and_preserves_order():
    """``DiffusionSpec`` validates ``TimestepSampler`` values, freezes maps and preserves RNG order."""
    base = tiny_spec("fastwam_composable")
    with pytest.raises(TypeError, match=r"DiffusionSpec\.timesteps\['video'\] must be a TimestepSampler"):
        DiffusionSpec(timesteps=(("video", "not-a-sampler"),))  # type: ignore[arg-type]

    source = dict(base.diffusion.timesteps)
    with pytest.raises(TypeError, match="tuple"):
        replace(base.diffusion, timesteps=source)
    diff = replace(base.diffusion, timesteps=pairs(source))
    source["extra"] = source["video"]
    assert "extra" not in diff.timestep_streams
    with pytest.raises(TypeError):
        diff.timesteps["extra"] = source["video"]  # type: ignore[index]

    reversed_samplers = tuple(reversed(base.diffusion.timesteps))
    rev_spec = replace(base, diffusion=replace(base.diffusion, timesteps=reversed_samplers))
    model = world(rev_spec)
    batch = fake_batch(rev_spec)
    torch.manual_seed(17)
    draw = model.draw(batch)
    torch.manual_seed(17)
    manual = _replay(model, batch, ("noise", "timestep"))
    steps = rev_spec.diffusion.schedule.num_train_timesteps
    for name, _ in reversed_samplers:
        sigma, t = rev_spec.diffusion.sampler_for(name).rng.quantize(
            manual[name, "timestep"], num_train_timesteps=steps, sample_dtype=batch[name].dtype,
        )
        assert torch.equal(draw.noise[name], manual[name, "noise"])
        assert torch.equal(draw.sigma[name], sigma)
        assert torch.equal(draw.model_timesteps[name], t)


def test_existing_positional_spec_arguments_retain_their_meaning():
    cond = ConditionSpec("text", InjectionKind.CROSS_ATTENTION, ("video",), 16, None, None,
                         "context", None, None, "text_mask", False, 0.25)
    assert not cond.enabled and cond.dropout_prob == 0.25 and not cond.require_mask

    base = tiny_spec("fastwam_composable")
    original = base.losses[0]
    mask = LossMaskSpec("term_pad", unit="video_frame")
    loss = LossSpec(original.name, None, original.head, original.objective, original.weight,
                    original.ramp, original.broadcast, True, original.weight_of, None, mask)
    assert loss.loss_mask is mask and loss.target_ref is None
    spec = ArchSpec(base.model_type, base.geometry, base.attention_groups,
                          base.diffusion, base.heads, (loss,), base.conditions, base.visibility,
                          base.loss_masks, base.token_labels, "sdpa", None)
    assert spec.attention_backend == "sdpa" and spec.layout_transform is None


def test_missing_optional_masks_do_not_insert_batch_fields():
    base = tiny_spec("fastwam_composable")
    model = world(base)
    batch = defaultdict(lambda: torch.ones(1, 1, dtype=torch.bool), fake_batch(base))
    keys = tuple(batch)
    loss, _ = model(batch)
    assert torch.isfinite(loss)
    assert tuple(batch) == keys


def test_forward_and_direct_hooks_receive_the_same_encoded_batch():
    base = tiny_spec("vpp2_composable")
    seen = []

    def value_mask(batch, raw):
        seen.append(batch)
        return None

    def target(batch, clean, spec):
        seen.append(batch)
        return clean["action"]

    def attention(batch, spec, layout, clean):
        seen.append(batch)
        return None, {}

    policy = StreamNoising(value_mask=value_mask)
    spec = replace(base, attention_masks=attention,
                   diffusion=replace(base.diffusion, stream_noising=(("action", policy),)),
                   losses=(LossSpec("action", head="action_flow", target_fn=target),))
    model = world(spec)
    batch = fake_batch(spec)
    model.add_noise(batch, model.draw(batch))
    model(batch)
    assert len(seen) == 6 and all(value is batch for value in seen)


def test_noising_policy_owns_window_draw_and_schedule_application():
    spec = tiny_spec("fastwam_composable")
    raw = torch.arange(2 * 3 * 5 * 4 * 2, dtype=torch.float32).reshape(2, 3, 5, 4, 2)
    valid = torch.ones(2, 1, 3, 1, 1, dtype=torch.bool)
    valid[0, :, 1] = False
    policy = StreamNoising(frame_start=2)
    sigma = torch.tensor([0.25, 0.75])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(581)
        eps = torch.randn_like(raw[:, :, 2:].contiguous()).masked_fill(~valid, 0)
        after_draw = torch.get_rng_state()
        torch.manual_seed(581)
        noise = policy.draw_noise(raw, stream="video", valid_mask=valid)
        clean, noised, effective_eps, target = policy.add_noise(
            raw, noise, sigma, stream="video", schedule=spec.diffusion.schedule, clean_prefix=3, valid_mask=valid,
        )
        assert torch.equal(after_draw, torch.get_rng_state())
    assert torch.equal(noise, effective_eps)
    assert torch.equal(noise[:, :, 2:], eps)
    assert not noise[:, :, :2].any() and not target[:, :, :2].any()
    assert torch.equal(clean[:, :, :2], raw[:, :, :2])
    assert torch.equal(noised[:, :, :3], clean[:, :, :3])
    assert not noised[0, :, 3].any() and not target[0, :, 3].any()
    torch.testing.assert_close(target[:, :, 2:], eps - clean[:, :, 2:], rtol=0, atol=0)


@pytest.mark.parametrize("shape,start,prefix", [
    ((1, 2, 3), None, 1),
    ((1, 2, 3, 4, 4), 2, 1),
    ((1, 2, 3, 4, 4), 0, 3),
    ((1, 2, 3, 4, 4), None, -1),
    ((1, 2, 3, 4, 4), None, True),
])
def test_noising_policy_rejects_invalid_clean_prefix(shape, start, prefix):
    raw = torch.ones(shape)
    policy = StreamNoising(frame_start=start)
    with pytest.raises(ValueError, match="clean_prefix"):
        policy.add_noise(raw, torch.zeros_like(raw), torch.tensor([0.5]), stream="sensor",
                         schedule=tiny_spec("fastwam_composable").diffusion.schedule, clean_prefix=prefix)
