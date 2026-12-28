# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Small paired VAP training runs using the real streams, head dispatch and joint engine."""

from __future__ import annotations

import pickle
from collections import Counter
from copy import deepcopy
from dataclasses import astuple, replace

import pytest
import torch
from omegaconf import OmegaConf

from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap.config import WallWm20VapConfig
from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap import WallWm20VapArchModel
from loongforge.models.embodied.composable.streams.blocks.wan_dit import rope_apply_4d, rope_freqs_4d


def _config(*, memory=False, robust=False, **options):
    if robust:
        options.setdefault("ptf", dict(action_prefix_noise_probability=0.8, action_prefix_noise_warmup_steps=600))
    streams = {key: dict(residual_width=w, ffn_width=w + 8, num_layers=2, num_heads=2, head_dim=8)
               for key, w in (("video_text", 16), ("action", 12))}
    return WallWm20VapConfig(
        streams=streams, text_capacity=4, text_feature_hidden_dim=12, rope_axes_dim=(2, 2, 2, 2),
        geometry={} if memory else {"frame_height": 64, "frame_width": 96},
        first_frame_memory_enabled=memory, history_offsets=(32,) if memory else (),
        robust_a0=robust, action_steps_per_chunk=8, video_frames_per_chunk=4, **options)


def _model(config, *, checkpoint=False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(81)
        return WallWm20VapArchModel.build_core(
            config.build_spec(), config=replace(config, mot_checkpoint_mixed_attn=checkpoint))


def _batch(model):
    shape = model.spec
    gen = torch.Generator().manual_seed(19)
    data = dict(
        video=torch.randn(2, 3, 48, *shape.geometry.latent_grid, generator=gen),
        action=torch.randn(2, 16, 20, generator=gen).clamp(-1, 1),
        action_dof_mask=torch.ones(2, 16, 20, dtype=torch.bool),
        video_camera_ids=torch.tensor([[1, 2, 3], [3, 2, 1]]),
        text_hidden=torch.randn(2, 6, 12, generator=gen),
        text_valid=torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0]], dtype=torch.bool),
        global_step=0,
    )
    if shape.layout_transform.memory_slots:
        data.update(memory_valid=torch.tensor([[True, False], [True, True]]),
                    memory_age_steps=torch.tensor([[12, 0], [45, 32]]),
                    memory_latents=torch.randn(2, 1, 48, 2, 16, 20, generator=gen))
    return data


@pytest.mark.parametrize("memory, robust", [(False, False), (False, True), (True, True)])
def test_two_real_streams_and_head_gradients(memory, robust):
    model = _model(_config(memory=memory, robust=robust))
    spec = model.spec
    assert deepcopy(spec) == spec == pickle.loads(pickle.dumps(spec))
    assert dict(spec.batch_inputs)["action_loss_dimension_weights"] == torch.float32
    assert spec.batch_inputs.count(("action_dof_mask", torch.bool)) == 1
    assert spec.batch_inputs.count(("memory_valid", torch.bool)) == int(memory)
    if memory:
        assert dict(spec.batch_inputs)["memory_age_steps"] == torch.long
        assert dict(spec.batch_inputs)["memory_latents"] is None
    action_loss, = spec.losses_of(head="action_flow")
    assert action_loss.reducer.batch_inputs == (("action_loss_dimension_weights", torch.float32),)
    assert dict(spec.batch_inputs)["video_camera_ids"] == torch.long
    calls = Counter()

    def count_call(module, args, output):
        calls[module] += 1

    modules = [*model.heads.values(), model.blocks["video_text"].video_patch_embedding]
    for stream in model.blocks.values():
        modules.append(stream.time)
        for block in stream.blocks:
            modules.extend((block.pre_attn_module, block.post_attn_module, block.post_attn_module.ffn))
    for module in modules:
        module.register_forward_hook(count_call)
    total, log = model(_batch(model))
    total.backward()
    assert all(calls[m] == 1 for m in modules)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert len(model.state_dict()) == 33 + 2 * 40
    assert all(not value.requires_grad for value in log.values())
    stages = torch.stack([log[f"ar_stage_{stage}_loss"] for stage in ("a0", "v0", "a1", "v1")])
    torch.testing.assert_close(total.detach(), 2 * stages.mean(), rtol=0, atol=0)


def test_draw_order_and_replay_preserve_rng_consumption():
    model = _model(_config())
    batch = _batch(model)
    expected = torch.Generator().manual_seed(42)
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(expected.get_state())
        draw = model.draw(batch)
        after_draw = torch.get_rng_state()
        a = model.add_noise(batch, draw)
        b = model.add_noise(batch, draw)
        assert torch.equal(torch.get_rng_state(), after_draw)

    u = torch.rand(4, generator=expected)
    assert torch.equal(draw.sigma["video_text"], (5 * u / (1 + 4 * u)).view(2, 2))
    assert torch.equal(draw.sigma["action"], torch.rand(4, generator=expected).view(2, 2))
    for stream, key in (("video_text", "video"), ("action", "action")):
        assert torch.equal(draw.noise[stream], torch.randn(batch[key].shape, generator=expected))
        assert torch.equal(a.noised[stream], b.noised[stream])
    assert torch.equal(after_draw, expected.get_state())
    assert torch.equal(a.noised["video_text"][:, :, :, :2], batch["video"][:, :, :, :2])
    assert torch.equal(a.targets["action"], draw.noise["action"] - batch["action"])


@pytest.mark.parametrize("robust", [False, True])
def test_ptf_chunk_views_match_raw_axis_noise_and_gradients(robust):
    cfg = replace(_config(robust=robust), video_frames_per_chunk=16, action_steps_per_chunk=32)
    model = _model(cfg)
    batch = _batch(model)
    video = batch["video"].requires_grad_()
    action = batch["action"] = torch.randn(2, 64, 20, requires_grad=True)
    batch["action_dof_mask"] = torch.ones_like(action, dtype=torch.bool)
    draw = model.draw(batch)
    runtime = model.add_noise(batch, draw)
    schedule = model.spec.diffusion.schedule
    sigma = draw.sigma["video_text"].repeat_interleave(4, dim=1)
    future = schedule.add_noise(video[:, :, :, 1:], draw.noise["video_text"][:, :, :, 1:],
                                sigma[:, None, None, :, None, None])
    noisy = schedule.add_noise(action, draw.noise["action"], draw.sigma["action"].repeat_interleave(32, 1)[..., None])
    a0, a1 = action.chunk(2, dim=1)
    n0, n1 = noisy.chunk(2, dim=1)
    expected_action = torch.cat(([a0] if robust else []) + [a0, n0, a1, n1], dim=1)
    for name, source, expected in (
        ("video_text", video, torch.cat((video, future), dim=3)),
        ("action", action, expected_action),
    ):
        actual = runtime.noised[name]
        assert torch.equal(actual, expected)
        probe = torch.randn_like(actual)
        assert torch.equal(torch.autograd.grad(actual, source, probe)[0],
                           torch.autograd.grad(expected, source, probe)[0])


@pytest.mark.parametrize("step", [599, 600, 601])
def test_prefix_warmup_dof_mask_exclusion_and_dropout(step):
    options = dict(action_prefix_noise_probability=1, action_prefix_noise_std_choices=(3.0,),
                   action_prefix_noise_warmup_steps=600, action_prefix_embedding_dropout_sample_probability=1,
                   action_prefix_embedding_dropout_rate=0.5, action_prefix_embedding_dropout_warmup_steps=600)
    model = _model(_config(robust=True, ptf=options))
    batch = _batch(model)
    batch["global_step"] = step
    batch["action_dof_mask"][0, 0] = False
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(19)
        draw = model.draw(batch)
    runtime = model.add_noise(batch, draw)
    clean, robust, _, a1, _ = runtime.noised["action"].chunk(5, dim=1)
    assert torch.equal(clean, batch["action"][:, :8])
    assert torch.equal(a1, batch["action"][:, 8:])
    assert torch.equal(clean[:, :, [9, 19]], robust[:, :, [9, 19]])
    assert torch.equal(clean[0, 0], robust[0, 0])
    assert robust.abs().max() <= 1
    assert torch.equal(robust, clean) == (step < 600)
    assert (draw.prefix_scale is None) == (step < 600)
    if step >= 600:
        assert set(draw.prefix_scale.flatten().tolist()) == {0.0, 2.0}
    model.eval()
    evaluation = model.draw(batch)
    assert evaluation.prefix_scale is evaluation.prefix_delta is None


@pytest.mark.parametrize("robust", [False, True])
def test_embedding_dropout_scales_only_the_selected_action_copy(robust):
    model = _model(_config(robust=robust))
    batch = _batch(model)
    draw = replace(model.draw(batch), prefix_scale=torch.zeros(2, 1, 12))
    runtime = model.add_noise(batch, draw)
    action = runtime.noised["action"].detach().requires_grad_()
    bus = model.build_conditions(batch).with_extras(runtime.condition_extras)
    hidden = model.blocks["action"].prepare(action, timestep=runtime.model_timesteps["action"], conditions=bus).hidden
    start = 8 if robust else 0
    expected = torch.ones(action.shape[:2], dtype=torch.bool)
    expected[:, start:start + 8] = False
    assert torch.equal(hidden.any(-1), expected)
    hidden.sum().backward()
    assert torch.equal(action.grad.any(-1), expected)


def test_history_dropout_retains_anchor_and_propagates_validity_and_age():
    model = _model(_config(memory=True, ptf=dict(memory_history_dropout_probability=0.99)))
    batch = _batch(model)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(12)
        draw = model.draw(batch)
    assert draw.memory_keep[:, 0].all() and not draw.memory_keep[:, 1].any()
    runtime = model.add_noise(batch, draw)
    assert not runtime.condition_extras["memory_age"][:, 1].any()
    assert not runtime.noised["video_text"][:, :, :, 1].any()
    assert runtime.key_valid[:, 4:84].all() and not runtime.key_valid[:, 84:164].any()
    assert batch["memory_valid"][1, 1]
    assert batch["memory_age_steps"][1, 1] == 32


@pytest.mark.parametrize("empty, weight", [(True, 1.0), (False, 0.0), (False, 1.0)])
def test_weighted_per_sample_reduction_and_disabled_action_head(empty, weight):
    model = _model(_config(heads={"action_flow": {"weight": weight}}))
    batch = _batch(model)
    dims = torch.tensor(([2.0] * 3 + [1.0] * 7) * 2)
    batch["action_loss_dimension_weights"] = dims
    batch["action_dof_mask"][0] = False
    batch["action_dof_mask"][1, 3:] = False
    if empty:
        batch["action_dof_mask"].zero_()
    runtime = model.add_noise(batch, model.draw(batch))
    action = torch.zeros(2, 32, 20, requires_grad=True)
    video = torch.zeros(2, 36, 192, requires_grad=True)
    total, log = model.compute_losses(runtime, {"action_flow": action, "video_flow": video}, step=0, batch=batch)
    target = runtime.targets["action"][1, :3]
    ref = (target.square() * dims).sum() / (3 * dims.sum()) / 2
    torch.testing.assert_close(log["ar_stage_a0_loss"], ref * (not empty))
    assert log["ar_stage_a1_loss"] == 0
    torch.testing.assert_close(total.detach(), log["video_loss"] + weight * log["action_loss"])
    total.backward()
    assert torch.isfinite(total) and video.grad.abs().sum() > 0
    assert bool(action.grad.any()) == (not empty and weight > 0)
    assert not action.grad[0].any()


def test_text_padding_overflow_and_invalid_head_time():
    model = _model(_config())
    batch = _batch(model)
    short = {**batch, "text_hidden": batch["text_hidden"][:, :3], "text_valid": batch["text_valid"][:, :3]}
    text = model.build_conditions(short).require("text")
    assert text.value.shape == (2, 4, 12)
    assert not text.key_valid[:, -1].any()
    batch["text_valid"][1, -1] = True
    with pytest.raises(ValueError, match="token_capacity=4"):
        model(batch)
    with pytest.raises(ValueError, match="time embeddings"):
        model.heads["video_flow"](torch.zeros(1, 2, 16), timestep_embedding=torch.zeros(1, 16), conditions={})


@pytest.mark.parametrize("length", [3, 4, 6])
def test_prefix_validity_agrees_with_the_text_condition(length):
    model = _model(_config(memory=True))
    batch = _batch(model)
    batch = {**batch, "text_hidden": batch["text_hidden"][:, :length], "text_valid": batch["text_valid"][:, :length]}
    text = model.build_conditions(batch).require("text")
    keys = model.add_noise(batch, model.draw(batch)).key_valid
    assert torch.equal(keys[:, :4], text.key_valid)
    assert torch.equal(keys[:, 4:164], batch["memory_valid"].repeat_interleave(80, dim=1))
    assert keys[:, 164:].all()


def test_4d_rope_rotates_signed_coordinates_in_adjacent_pairs():
    pos = torch.tensor([[[-3, 0, 0, 0], [32, 1, 4, 5]]])
    x = torch.arange(16, dtype=torch.float32).reshape(1, 2, 1, 8)
    phases = rope_freqs_4d(pos, (2, 2, 2, 2))
    q, k = rope_apply_4d(x, x, *phases)
    reference = torch.view_as_complex(x.reshape(1, 2, 1, 4, 2)) * torch.polar(
        torch.ones_like(pos.float()), pos.float()).unsqueeze(2)
    torch.testing.assert_close(q, torch.view_as_real(reference).flatten(-2))
    assert torch.equal(q, k)
    with pytest.raises(ValueError, match="axis widths"):
        rope_freqs_4d(pos, (1, 2, 3, 2))
    with pytest.raises(ValueError, match="axis widths"):
        replace(_config(), rope_axes_dim=(1, 2, 3, 2)).build_spec()


def test_structured_config_and_unambiguous_stream_overrides():
    cfg = OmegaConf.merge(OmegaConf.structured(WallWm20VapConfig),
                          {"ptf": {"action_prefix_noise_std_choices": [0.1, 0.2]}})
    spec = OmegaConf.to_object(cfg).build_spec()
    assert spec.diffusion.joint_noising.ptf.action_prefix_noise_std_choices == (0.1, 0.2)
    with pytest.raises(ValueError, match="share num_heads"):
        WallWm20VapConfig(streams={"action": {"num_heads": 1}}).build_spec()
    with pytest.raises(ValueError, match="action_typo"):
        WallWm20VapConfig(streams={"action": {"typo": 1}}).build_spec()


def test_robust_history_only_changes_noisy_a1_and_its_gradient():
    model = _model(_config(robust=True))
    batch = _batch(model)
    draw = model.draw(batch)
    inputs = model.add_noise(batch, draw)
    cond = model.build_conditions(batch)
    group, = model.spec.attention_groups
    n = model.layout.range_of("action").start
    structural = model.plans[0].structural
    a0c, a0r, a0n, a1c, a1n = (slice(n + i * 8, n + (i + 1) * 8) for i in range(5))
    assert structural[a0r, a0r].all() and not structural[a0r, a0c].any()
    assert structural[a1n, a0r].all() and not structural[a1n, a0c].any()
    assert structural[a1c, a0c].all() and not structural[a1c, a0r].any()
    assert not structural[a0n, a0r].any()
    start, stop = model.spec.resolve_ref(model.spec.head("video_flow").source).token_range
    assert not structural[start:stop, a0r].any()

    def outputs(delta):
        action = inputs.noised["action"].clone()
        action[:, 8:16] += delta
        packed = dict(inputs.noised, action=action)
        result = model.run_group(group, packed, cond, inputs)
        hidden = result.require("action").hidden
        v0, v1 = result.require("video_text").hidden[:, start:stop].chunk(2, dim=1)
        shared = model.blocks["action"].blocks[0].pre_attn_module.main.v.weight
        values = []
        for branch in (v0, v1, hidden[:, 24:32]):
            grad, = torch.autograd.grad(branch.square().mean(), shared, retain_graph=True)
            values.extend((branch.detach(), grad))
        return values, hidden[:, 32:].detach()

    before, a1 = outputs(0)
    after, changed = outputs(0.7)
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    assert not torch.equal(a1, changed)


@pytest.mark.parametrize("backend", ("dense", "sdpa"))
@pytest.mark.parametrize("memory", [False, True])
def test_two_forwards_before_backward_preserve_query_masks(backend, memory):
    cfg = _config(attention_backend=backend, memory=memory, robust=memory)
    model, reference = _model(cfg, checkpoint=True), _model(cfg)
    batch = _batch(model)
    alt = {**batch, "text_valid": batch["text_valid"].flip(0)}
    if memory:
        alt["memory_valid"] = batch["memory_valid"].flip(0)
    batch["text_hidden"][~batch["text_valid"]] = float("nan")
    alt["text_hidden"] = torch.nan_to_num(batch["text_hidden"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        loss, _ = model(batch)
        model(alt)
        loss.backward()
        torch.manual_seed(12)
        expected, _ = reference(batch)
        expected.backward()
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, expected)
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)


def test_memory_and_text_invalid_rows_stay_zero_after_every_layer():
    model = _model(_config(memory=True))
    batch = _batch(model)
    batch["memory_valid"][:, 1:] = False
    batch["memory_latents"][:, :, :, 1:] = float("nan")
    batch["text_hidden"][~batch["text_valid"]] = float("nan")
    runtime = model.add_noise(batch, model.draw(batch))
    invalid = ~runtime.query_valid["video_text"]
    group, = model.spec.attention_groups
    model.captures = {"video_text": (0, 1)}
    result = model.run_group(group, runtime.noised, model.build_conditions(batch), runtime)
    for layer in (0, 1):
        hidden = result.captured["video_text", layer]
        assert torch.isfinite(hidden).all() and not hidden[invalid].any()


@pytest.mark.parametrize("ptf", [
    {"action_prefix_noise_std_choices": None}, {"action_prefix_noise_std_choices": [0.1, 0.1]},
    {"action_prefix_embedding_dropout_rate": 0.4}, {"action_prefix_embedding_dropout_sample_probability": 0.5},
    {"action_prefix_noise_probability": 0.8, "action_prefix_noise_std": 0.0},
    {"memory_history_dropout_probability": 0.3},
])
def test_invalid_perturbations_fail_at_construction(ptf):
    with pytest.raises(ValueError):
        _config(ptf=ptf)


def test_config_and_spec_keep_their_input_snapshot_across_replace():
    overrides = {"frame_height": 64, "frame_width": 96, "patch_size": [1, 2, 2]}
    options = {"action_prefix_noise_std_choices": [0.01]}
    streams = {"action": {"residual_width": 12}}
    shifts = {"action": {"shift": 1.2}}
    heads = {"video_flow": {"weight": 2.0}}
    cfg = WallWm20VapConfig(geometry=overrides, ptf=options, streams=streams, diffusion=shifts, heads=heads)
    positional = WallWm20VapConfig(*astuple(cfg))
    overrides["frame_width"] = 128
    overrides["patch_size"][1] = 4
    options["action_prefix_noise_std_choices"].append(0.02)
    streams["action"]["residual_width"] = 32
    shifts["action"]["shift"] = 1.8
    heads["video_flow"]["weight"] = 4.0
    assert cfg == positional
    for model in (cfg, deepcopy(cfg), pickle.loads(pickle.dumps(cfg)), replace(cfg, compile_blocks=True)):
        spec = model.build_spec()
        assert spec.geometry is model.input_geometry
        assert spec.geometry.frame_width == 96
        assert spec.diffusion.joint_noising.ptf.action_prefix_noise_std_choices == (0.01,)
        assert spec.stream("action").residual_width == 12
        assert spec.diffusion.sampler_for("action").distribution.shift == 1.2
        assert spec.losses_of(head="video_flow")[0].weight == 2.0
    changed = replace(cfg, geometry={"frame_height": 64, "frame_width": 128})
    assert changed.build_spec().geometry == changed.input_geometry
    assert changed.input_geometry.frame_width == 128


@pytest.mark.parametrize("weight", [True, 1e45, 1e-50, float("nan"), -1])
def test_config_requires_positive_finite_float32_weights(weight):
    with pytest.raises(ValueError, match="finite positive"):
        _config(action_loss_dimension_weights=(weight,) * 20)


@pytest.mark.parametrize("weight", [0.0, -1.0, float("nan"), float("inf")])
def test_action_dimension_weights_must_be_positive_and_finite(weight):
    model = _model(_config())
    batch = _batch(model)
    batch["action_loss_dimension_weights"] = torch.tensor([weight] + [1.0] * 19)
    with pytest.raises(ValueError, match="finite and positive"):
        model(batch)


def test_full_size_meta_construction_and_stream_namespaces():
    with pytest.raises(ValueError, match="action_steps_per_chunk"):
        WallWm20VapConfig(streams={"action": {"steps_per_chunk": 9}})
    with torch.device("meta"):
        model = _model(WallWm20VapConfig())
    state = model.state_dict()
    assert len(state) == 1233
    assert all(value.is_meta for value in state.values())
    assert sum(parameter.numel() for parameter in model.parameters()) == 5680474334
    assert state["heads.video_flow.head.weight"].shape == (192, 3072)
    assert state["heads.action_flow.head.weight"].shape == (20, 1024)


@pytest.mark.parametrize("camera", [-1, 64])
def test_invalid_camera_is_rejected_before_draw(camera):
    model = _model(_config())
    batch = _batch(model)
    batch["video_camera_ids"][1, 0] = camera
    state = torch.get_rng_state()
    with pytest.raises(ValueError, match="camera_ids"):
        model.draw(batch)
    assert torch.equal(state, torch.get_rng_state())


def test_robust_training_needs_a_perturbation_after_warmup():
    with pytest.raises(ValueError, match="robust_a0 requires"):
        WallWm20VapArchModel.build_core(_config(robust=True, ptf={}).build_spec())


@pytest.mark.parametrize("keep", [None, "video_text", "action"])
def test_vap_requires_diffusion_on_both_streams(keep):
    spec = _config().build_spec()
    group, = spec.attention_groups
    streams = tuple(s if s.name == keep else replace(s, needs_timestep=False, timestep_embed_width=None)
                    for s in group.streams)
    diffusion = None if keep is None else replace(
        spec.diffusion, timesteps=((keep, spec.diffusion.sampler_for(keep)),))
    with pytest.raises(ValueError, match="VAP requires diffusion timesteps"):
        WallWm20VapArchModel.build_core(
            replace(spec, attention_groups=(replace(group, streams=streams),), diffusion=diffusion))


@pytest.mark.parametrize("section, name, key", [("heads", "action_flow", "weight"), ("diffusion", "action", "shift")])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_recipe_values_fail_before_core_construction(section, name, key, value):
    cfg = OmegaConf.merge(OmegaConf.structured(WallWm20VapConfig), {section: {name: {key: value}}})
    with pytest.raises(ValueError, match="finite"):
        WallWm20VapArchModel.build_core(OmegaConf.to_object(cfg).build_spec())


@pytest.mark.parametrize("ptf", [
    dict(action_prefix_noise_probability=0.8, action_prefix_noise_warmup_steps=600),
    dict(action_prefix_embedding_dropout_rate=0.3, action_prefix_embedding_dropout_sample_probability=0.5,
         action_prefix_embedding_dropout_warmup_steps=600),
])
def test_training_warmup_needs_a_step_before_any_draw(ptf):
    model = _model(_config(ptf=ptf))
    batch = _batch(model)
    del batch["global_step"]
    state = torch.get_rng_state()
    with pytest.raises(ValueError, match="global_step"):
        model(batch)
    assert torch.equal(state, torch.get_rng_state())
    model.eval()
    assert torch.isfinite(model(batch)[0])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_masked_actions_cannot_poison_mse_or_prefix_gradients(bad):
    model = _model(_config())
    batch = _batch(model)
    batch["action_dof_mask"][0, 0, :2] = False
    batch["action"][0, 0, :2] = torch.tensor([bad, 0.75])
    runtime = model.add_noise(batch, model.draw(batch))
    assert runtime.noised["action"][0, 0, :2].tolist() == [0., 0.75]
    total, _ = model(batch)
    total.backward()
    assert torch.isfinite(total)
    assert all(p.grad.isfinite().all() for p in model.parameters())


def test_action_projections_keep_autocast_dtype_with_fp32_masters():
    cfg = _config(ptf=dict(action_prefix_embedding_dropout_rate=0.25,
                           action_prefix_embedding_dropout_sample_probability=1.0))
    model = _model(cfg)
    dtypes = []
    layer = model.blocks["action"].blocks[0].pre_attn_module
    layer.register_forward_hook(lambda _, args, out: dtypes.extend([args[0].dtype, *(x.dtype for x in out)]))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model(_batch(model))
    assert dtypes == [torch.bfloat16] * 4


def test_vap_rejects_invalid_rope_base_and_unrequested_prefix():
    for theta in [float("inf"), float("nan"), 0.0]:
        with pytest.raises(ValueError, match="theta"):
            rope_freqs_4d(torch.zeros(1, 3, 4), theta=theta)
    x = torch.ones(1, 16, 20)
    with pytest.raises(ValueError, match="robust_a0"):
        spec = _config().build_spec()
        spec.diffusion.joint_noising._pack_action(x, x, x[:, :8])


@pytest.mark.parametrize("training", [True, False])
def test_staged_losses_receive_the_bound_group_only_in_training(training):
    from loongforge.models.embodied.composable.losses.protocols import Reducer

    seen = []

    class Record(Reducer):
        def __call__(self, objective, inputs):
            seen.append(inputs)
            return inputs.prediction.float().square().mean()

    spec = _config().build_spec()
    spec = replace(spec, losses=tuple(replace(term, reducer=Record()) for term in spec.losses))
    model = WallWm20VapArchModel.build_core(spec).train(training)
    model.loss_process_group = object()
    batch = _batch(model)
    model(batch)
    assert [inputs.valid_mask is not None for inputs in seen] == [True, False, True, False]
    context = seen[0].context
    assert all(inputs.context is context for inputs in seen)
    assert context.group is (model.loss_process_group if training else None)
    assert context.batch is batch


def test_action_dof_declaration_survives_reducer_changes():
    from loongforge.models.embodied.composable.spec.batch_inputs import DeclaresBatchInputs
    from loongforge.models.embodied.composable.losses import MaskedMean, SampleMean

    class WithDof(SampleMean, DeclaresBatchInputs):
        @property
        def batch_inputs(self):
            return (("action_dof_mask", torch.bool),)

    spec = _config().build_spec()
    video, action = spec.losses
    for reducer in (WithDof(), MaskedMean(distributed=True)):
        variant = replace(spec, losses=(video, replace(action, reducer=reducer)))
        assert variant.batch_inputs.count(("action_dof_mask", torch.bool)) == 1


def test_action_dof_declaration_is_rechecked_on_spec_replacement():
    spec = _config().build_spec()
    video, action = spec.losses
    with pytest.raises(ValueError, match="action_dof_mask"):
        replace(spec, losses=(video, replace(action, target_key="action_dof_mask")))
    conflict = replace(action.reducer, dim_weight_key="action_dof_mask")
    with pytest.raises(ValueError, match="action_dof_mask"):
        replace(spec, losses=(video, replace(action, reducer=conflict)))
    text, = spec.conditions
    with pytest.raises(ValueError, match="action_dof_mask"):
        replace(spec, conditions=(replace(text, source_key="action_dof_mask"),))
    with pytest.raises(ValueError, match="text_valid"):
        WallWm20VapArchModel.build_core(replace(spec, conditions=(replace(text, mask_key="action_dof_mask"),)))
    with pytest.raises(ValueError, match="text_hidden"):
        WallWm20VapArchModel.build_core(replace(spec, conditions=(replace(text, source_key="tokens"),)))


@pytest.mark.parametrize("index", [0, 1])
def test_vap_rejects_unsupported_stream_slots_and_inconsistent_head_widths(index):
    from loongforge.models.embodied.composable.streams import DEFAULT_WAN_SLOTS, HEAD_SLOTS, ModulationSlots

    spec = _config().build_spec()
    group, = spec.attention_groups
    streams = list(group.streams)
    original = streams[index]
    for slots in (HEAD_SLOTS, ModulationSlots(DEFAULT_WAN_SLOTS.names[::-1])):
        streams[index] = replace(original, modulation_slots=slots)
        wrong = replace(spec, attention_groups=(replace(group, streams=tuple(streams)),))
        with pytest.raises(ValueError, match="modulation slots"):
            WallWm20VapArchModel.build_core(wrong)
    streams[index] = replace(original, source_key="renamed")
    with pytest.raises(ValueError, match="batch keys"):
        WallWm20VapArchModel.build_core(replace(spec, attention_groups=(replace(group, streams=tuple(streams)),)))
    heads = list(spec.heads)
    heads[index] = replace(heads[index], output_width=heads[index].output_width - 1)
    with pytest.raises(ValueError, match="head output widths"):
        WallWm20VapArchModel.build_core(replace(spec, heads=tuple(heads)))


def test_replaced_ptf_options_are_checked_against_the_final_layout():
    for robust, message in [(False, "history slot"), (True, "robust_a0 requires")]:
        spec = _config(robust=robust).build_spec()
        policy = spec.diffusion.joint_noising
        ptf = replace(policy.ptf, memory_history_dropout_probability=0.0 if robust else 0.5,
                      action_prefix_noise_probability=0.0)
        invalid = replace(spec.diffusion, joint_noising=replace(policy, ptf=ptf))
        with pytest.raises(ValueError, match=message):
            WallWm20VapArchModel.build_core(replace(spec, diffusion=invalid))


def test_action_dof_is_validated_before_sampling_and_does_not_mask_attention():
    model = _model(_config())
    batch = _batch(model)
    state = torch.get_rng_state()
    with pytest.raises(ValueError, match="action_dof_mask"):
        model.draw({**batch, "action_dof_mask": batch["action_dof_mask"][:, :, :1]})
    with pytest.raises(KeyError, match="action_dof_mask"):
        model.draw({k: v for k, v in batch.items() if k != "action_dof_mask"})
    assert torch.equal(state, torch.get_rng_state())
    draw = model.draw(batch)
    full = model.add_noise(batch, draw)
    empty = model.add_noise({**batch, "action_dof_mask": torch.zeros_like(batch["action_dof_mask"])}, draw)
    assert torch.equal(full.key_valid, empty.key_valid)
    assert torch.equal(full.query_valid["video_text"], empty.query_valid["video_text"])
    assert not empty.loss_valid_mask["action"].any()


@pytest.mark.parametrize("head", ["action_flow", "video_flow"])
@pytest.mark.parametrize("override", [{"enabled": False}, {"weight": 0.0}, {"warmup_steps": 100}])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1e30])
def test_inactive_stage_keeps_raw_metrics_without_contaminating_gradients(head, override, bad):
    model = _model(_config(heads={head: override}))
    batch = _batch(model)
    runtime = model.add_noise(batch, model.draw(batch))
    outputs = {"action_flow": torch.zeros(2, 32, 20), "video_flow": torch.zeros(2, 36, 192)}
    outputs[head].fill_(bad)
    for tensor in outputs.values():
        tensor.requires_grad_()
    loss, metrics = model.compute_losses(runtime, outputs, step=0, batch=batch)
    other = "video" if head == "action_flow" else "action"
    assert not torch.isfinite(metrics[head.replace("_flow", "_loss")])
    torch.testing.assert_close(loss, metrics[f"{other}_loss"])
    loss.backward()
    assert not outputs[head].grad.count_nonzero()
    active = outputs[f"{other}_flow"].grad
    assert active.isfinite().all() and active.count_nonzero()


def test_zero_ar_scale_connects_both_heads_even_when_errors_overflow():
    model = _model(_config(ptf={"ar_loss_scale": 0}))
    batch = _batch(model)
    runtime = model.add_noise(batch, model.draw(batch))
    outputs = {"action_flow": torch.full((2, 32, 20), float("nan"), requires_grad=True),
               "video_flow": torch.full((2, 36, 192), 1e30, requires_grad=True)}
    loss, _ = model.compute_losses(runtime, outputs, step=0)
    loss.backward()
    assert loss.item() == 0
    assert all(not x.grad.count_nonzero() for x in outputs.values())


@pytest.mark.parametrize("memory,robust", [(False, False), (False, True), (True, True)])
def test_paired_broadcast_reproduces_each_physical_timestep(memory, robust):
    model = _model(_config(memory=memory, robust=robust))
    batch = _batch(model)
    for key in ("video", "action"):
        batch[key] = batch[key].bfloat16()
    draw = model.draw(batch)
    runtime = model.add_noise(batch, draw)
    for name, sampler in model.spec.diffusion.timesteps:
        assert draw.sigma[name].dtype == torch.float32 and sampler.rng.order == "t_first"
        times = sampler.broadcast.expand(draw.model_timesteps[name], model.layout).squeeze(-1)
        span = model.layout.range_of(name)
        start = span.start + (model.spec.layout_transform.text_capacity if name == "video_text" else 0)
        assert torch.equal(times[:, start:span.stop], runtime.model_timesteps[name])
    # The zero slot belongs to clean, memory and robust condition tokens.
    shape = model.spec
    view_frame = 3 * shape.geometry.tokens_per_frame
    chunk = view_frame * ((shape.geometry.window_latent_frames - 1) // 2)
    prefix = shape.layout_transform.text_capacity + 80 * shape.layout_transform.memory_slots
    expected = [0] * (prefix + view_frame + chunk)
    expected += [1] * chunk + [2] * chunk
    for slot in ([0, 0, 1, 0, 2] if robust else [0, 1, 0, 2]):
        expected += [slot] * shape.geometry.action_video_freq_ratio
    assert (model.layout.labels_of("ptf_chunk") + 1).tolist() == expected


@pytest.mark.parametrize("device,wrapped", [("meta", False), ("meta", True), ("cpu", True)])
def test_static_vap_indices_survive_materialization_and_device_moves(device, wrapped):
    cfg = _config(memory=True, robust=True)
    baseline = _model(cfg)
    with torch.device(device):
        restored = _model(cfg)
    root = torch.nn.Sequential(restored) if wrapped else restored
    root.to_empty(device="cpu")
    restored.load_state_dict(baseline.state_dict(), strict=True)
    if torch.cuda.is_available():
        restored.cuda()
        batch = {k: x.cuda() if torch.is_tensor(x) else x for k, x in _batch(restored).items()}
        runtime = restored.add_noise(batch, restored.draw(batch))
        assert all(times.is_cuda for times in runtime.model_timesteps.values())
        restored.cpu()
    expected = dict(baseline.named_buffers())
    for name, value in restored.named_buffers():
        assert torch.equal(expected[name], value), name


@pytest.mark.parametrize("name", ["action", "video_text"])
@pytest.mark.parametrize("device", ["meta", "cpu"])
def test_independent_stream_materialization_restores_coordinates(name, device):
    cfg = _config(memory=True, robust=True)
    model = _model(cfg)
    original = model.blocks[name]
    with torch.device(device):
        stream = _model(cfg).blocks[name]
    stream.to_empty(device="cpu")
    stream.load_state_dict(original.state_dict(), strict=True)
    assert torch.equal(stream.positions, original.positions)
    if name == "video_text":
        assert torch.equal(stream.camera_index, original.camera_index)
    batch = _batch(model)
    runtime = model.add_noise(batch, model.draw(batch))
    bus = model.build_conditions(batch).with_extras(runtime.condition_extras)
    inputs = dict(x=runtime.noised[name], timestep=runtime.model_timesteps[name], conditions=bus)
    state, expected = stream.prepare(**inputs), original.prepare(**inputs)
    torch.testing.assert_close(state.hidden, expected.hidden, rtol=0, atol=0)
    torch.testing.assert_close(state.extras["rope"], expected.extras["rope"], rtol=0, atol=0)


def test_paired_timesteps_survive_nonrecursive_materialization():
    model = _model(_config())
    batch = _batch(model)
    draw = model.draw(batch)
    expected = model.add_noise(batch, draw).model_timesteps
    positions = model.blocks["action"].positions
    model.to_empty(device="cpu", recurse=False)
    actual = model.add_noise(batch, draw).model_timesteps
    assert all(torch.equal(times, actual[name]) for name, times in expected.items())
    assert model.blocks["action"].positions is positions


def test_memory_valid_follows_the_layout_and_rejects_conflicting_declarations():
    spec = _config(memory=True).build_spec()
    layout = replace(spec.layout_transform, memory_slots=0)
    with pytest.raises(ValueError, match="memory slots"):
        WallWm20VapArchModel.build_core(replace(spec, layout_transform=layout))
    video_stream, action_stream = spec.streams
    source = replace(video_stream.source, memory_slots=0)
    group = replace(spec.attention_groups[0], streams=(replace(video_stream, source=source), action_stream))
    without = replace(spec, layout_transform=layout, attention_groups=(group,))
    assert "memory_valid" not in dict(without.batch_inputs)
    video, action = spec.losses
    conflict = replace(action.reducer, dim_weight_key="memory_valid")
    with pytest.raises(ValueError, match="memory_valid.*conflicting dtype"):
        replace(spec, losses=(video, replace(action, reducer=conflict)))


def test_spec_rejects_invalid_layout_masks_heads_and_visibility():
    spec = _config().build_spec()
    with pytest.raises(ValueError, match="memory grid"):
        WallWm20VapArchModel.build_core(replace(spec, layout_transform=replace(spec.layout_transform, memory_slots=1)))
    with pytest.raises(ValueError, match="attention_masks"):
        WallWm20VapArchModel.build_core(replace(spec, attention_masks=None))
    video, action = spec.heads
    with pytest.raises(ValueError, match="heads"):
        WallWm20VapArchModel.build_core(
            replace(spec, heads=(replace(video, source=replace(video.source, phase=None, token_range=(39, 75))),
                                 action)))
    with pytest.raises(ValueError, match="visibility"):
        WallWm20VapArchModel.build_core(replace(spec, visibility=_config(robust=True).build_spec().visibility))


def test_paired_recipe_uses_the_shared_core_and_rejects_incompatible_step_contracts():
    from loongforge.models.embodied.composable.factory.world_model import WorldModel
    from loongforge.models.embodied.composable.spec.world import WorldModelSpec

    model = _model(_config())
    assert type(model) is WorldModel
    spec = model.spec
    assert type(spec) is WorldModelSpec
    with pytest.raises(ValueError, match="joint noising"):
        WallWm20VapArchModel.build_core(replace(spec, diffusion=replace(spec.diffusion, joint_noising=None)))
    with pytest.raises(ValueError, match="staged_loss must be callable"):
        replace(spec, staged_loss=object())
    for staged_loss in (None, replace(spec.staged_loss, scale=0.5)):
        with pytest.raises(ValueError, match="paired loss stages"):
            WallWm20VapArchModel.build_core(replace(spec, staged_loss=staged_loss))
    with pytest.raises(ValueError, match="static token layout"):
        replace(spec, step_layout=lambda *_: None)
    with pytest.raises(ValueError, match="token_capacity"):
        WallWm20VapArchModel.build_core(replace(spec, conditions=(replace(spec.conditions[0], token_capacity=1),)))
    with pytest.raises(ValueError, match="Prefix attention masks"):
        WallWm20VapArchModel.build_core(replace(spec, attention_masks=replace(spec.attention_masks, memory_slots=3)))
    with pytest.raises(ValueError, match="Joint noising"):
        layout = replace(spec.layout_transform, text_capacity=2)
        noising = replace(spec.diffusion.joint_noising, layout=layout)
        WallWm20VapArchModel.build_core(replace(spec, diffusion=replace(spec.diffusion, joint_noising=noising)))


def test_paired_diffusion_rejects_unused_policy_overrides():
    from loongforge.models.embodied.composable.losses.broadcast import BroadcastSpec
    from loongforge.models.embodied.composable.diffusion.schedule import ConstantSigma
    from loongforge.models.embodied.composable.diffusion.spec import StreamNoising
    from loongforge.models.embodied.composable.diffusion.timesteps import RngPolicy

    spec = _config().build_spec()
    d = spec.diffusion
    with pytest.raises(ValueError, match="RectifiedFlow"):
        WallWm20VapArchModel.build_core(replace(spec, diffusion=replace(d, schedule=ConstantSigma(0, 1000))))
    with pytest.raises(ValueError, match="stream_noising"):
        replace(spec, diffusion=replace(d, stream_noising=(("action", StreamNoising(value_mask=lambda b, x: x)),)))
    with pytest.raises(ValueError, match="timesteps"):
        WallWm20VapArchModel.build_core(replace(spec, diffusion=replace(d, timesteps=d.timesteps[::-1])))
    first, (name, sampler) = d.timesteps
    per_sample = replace(sampler, broadcast=BroadcastSpec())
    mixed = replace(d, timesteps=(first, (name, per_sample)))
    with pytest.raises(ValueError, match="paired chunk"):
        WallWm20VapArchModel.build_core(replace(spec, diffusion=mixed))
    with pytest.raises(ValueError, match="timesteps before noise"):
        replace(d, timesteps=(first, (name, replace(sampler, rng=RngPolicy()))))


@pytest.mark.parametrize("key", ["ar_loss_scale", "action_prefix_noise_probability", "action_prefix_noise_std",
                                 "action_prefix_noise_std_choices", "memory_history_dropout_probability"])
def test_ptf_rejects_boolean_numbers(key):
    with pytest.raises(ValueError, match=key):
        _config(ptf={key: [True] if key.endswith("choices") else True})
