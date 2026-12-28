# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU parity against WALL-X 65eeef57. Set WALL_X_ROOT to its source checkout.

The training comparison starts at encoded windows. A small frozen stand-in
supplies the VAE checkpoint keys without loading the published VAE or Qwen.
"""

from __future__ import annotations

import os
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap import WallWm20VapArchModel, WallWm20VapConfig
from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap.transfer import _published_key_map

from tests.embodied.unit.composable_parity import assert_close, assert_identical, assert_same_mask, structural_mask
from tests.embodied.unit.test_composable_wall_wm_2_0_vap_checkpoint import _VAE
from tests.embodied.unit.test_composable_wall_wm_2_0_vap_training import _batch, _config


@pytest.mark.usefixtures("wall_x")
def test_the_legacy_weights_load_with_nothing_missing_or_unexpected(tmp_path):
    reference, shell, _ = _pair(False, tmp_path)
    source, target = reference.state_dict(), shell.state_dict()
    names = _published_key_map(target)
    assert set(names) == set(source)
    assert set(names.values()) == set(target)
    for key, tensor in source.items():
        loaded = target[names[key]]
        assert loaded.dtype == tensor.dtype, key
        assert_identical(loaded, tensor, key)


@pytest.mark.parametrize("robust", [False, True])
def test_visibility_matches_recorded_wall_x_blocks(robust):
    """Exercise the reference graph in CI even without a WALL-X checkout."""
    # WALL-X 65eeef57, one physical token per block. c, n and r mean
    # clean, noisy and robust. I includes the text and observation prefix.
    visible = {
        "I": {"I"},
        "V0c": {"I", "V0c", "A0c"},
        "V0n": {"I", "V0n", "A0c"},
        "V1n": {"I", "V0c", "V1n", "A0c", "A1c"},
        "A0c": {"I", "A0c"},
        "A0r": {"I", "A0r"},
        "A0n": {"I", "A0n"},
        "A1c": {"I", "V0c", "A0c", "A1c"},
        "A1n": {"I", "V0c", "A0r" if robust else "A0c", "A1n"},
    }
    if not robust:
        del visible["A0r"]
    blocks = torch.tensor([[key in keys for key in visible] for keys in visible.values()])
    # The tiny fixture has three views of six patches and eight actions per chunk.
    lengths = torch.tensor([4 + 18, 18, 18, 18] + [8] * (len(visible) - 4))
    expected = blocks.repeat_interleave(lengths, 0).repeat_interleave(lengths, 1)
    spec = _config(robust=robust).build_spec()
    structural = structural_mask(spec)
    assert structural.dtype == torch.bool and structural.any() and not structural.all()
    assert_same_mask(structural, expected, "recorded teacher forcing")


@pytest.fixture
def wall_x(monkeypatch):
    root = os.environ.get("WALL_X_ROOT")
    if not root:
        pytest.skip("Set WALL_X_ROOT to the WALL-X checkout to run the independent VAP comparison")
    if not (Path(root) / "wall_x/model/vap/runtime/layout.py").is_file():
        pytest.fail("WALL_X_ROOT must contain wall_x/model/vap")
    monkeypatch.syspath_prepend(root)
    from wall_x.model.vap.runtime import layout

    if not Path(layout.__file__).resolve().is_relative_to(Path(root).resolve()):
        pytest.fail("A different WALL-X checkout is already loaded")
    monkeypatch.setenv("VAP_PHYSICAL_ATTENTION", "1")
    monkeypatch.setenv("VAP_COMPILE_BLOCKS", "0")
    monkeypatch.setenv("VAP_TEXT_CAPACITY", "4")
    for name in ("VAP_FUSED_ROPE", "VAP_GROUPED_QKV", "VAP_FUSED_LINEAR_QKV", "VAP_FUSED_QKV_PACK"):
        monkeypatch.setenv(name, "0")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(137)
        yield layout


@pytest.mark.parametrize("capacity", [64, 512])
@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("robust", [False, True])
def test_visibility_matches_wall_x_in_physical_order(wall_x, capacity, memory, robust):
    cfg = WallWm20VapConfig(text_capacity=capacity, first_frame_memory_enabled=memory,
                            history_offsets=(32, 64, 96, 128, 256) if memory else (),
                            robust_a0=robust, ptf={"action_prefix_noise_probability": 0.8} if robust else {})
    spec = cfg.build_spec()
    # Three cameras, 80 tokens per frame, four future frames per chunk.
    reference = wall_x.ParallelTeacherForcingLayout(
        num_chunks=2, condition_video_tokens=capacity + 240 + (480 if memory else 0),
        video_tokens_per_chunk=960, action_tokens_per_chunk=32, robust_a0=robust)
    order = reference.physical_to_logical()
    expected = reference.attention_mask()[order[:, None], order[None, :]]
    structural = structural_mask(spec)
    assert structural.dtype == torch.bool and structural.any() and not structural.all()
    assert_same_mask(structural, expected, "physical teacher forcing")


def _reference(memory, ptf, weights):
    from wall_x.model.vap.model import VAPTokenModel
    from wall_x.model.vap.runtime.model import VAPTokenModel as Backbone
    from wall_x.model.vap.runtime.training import VAPTrainingModel
    from wall_x.model.vap.text import JointTextProjector

    core = VAPTokenModel.from_existing(Backbone(
        video_dim=16, action_dim=12, action_input_dim=20, video_output_dim=192,
        num_layers=2, num_heads=2, head_dim=8, video_ffn_dim=24, action_ffn_dim=20,
        num_chunks=2, rope_axes_dim=(2, 2, 2, 2)))
    # Without a pretrained Wan backbone WALL-X zeros the action head and
    # camera table. Seed nonzero weights before saving the shared checkpoint.
    core.action_head.head.reset_parameters()
    nn.init.normal_(core.video_identity.camera.weight, std=0.02)
    core.text_input_projector = JointTextProjector(12, 16)
    core.video_patch_size = (1, 2, 2)
    core.video_patch_embedding = nn.Conv3d(48, 16, core.video_patch_size, stride=core.video_patch_size)
    config = SimpleNamespace(
        **ptf, num_interleave_chunks=2, action_steps_per_chunk=8, video_frames_per_chunk=4,
        vae_temporal_stride=4, first_frame_memory_enabled=memory, first_frame_memory_grid=(8, 10),
        first_frame_memory_position_mode="relative_age", first_frame_memory_injection_mode="prefix_self_attention",
        robust_a0=memory, video_flow=dict(shift=5, train_timesteps=1000),
        action_flow=dict(shift=1, train_timesteps=1000),
        action_prefix_noise_enabled=True, action_loss_dimension_weights=weights,
        action_loss_weight=1., video_loss_weight=1.)
    return VAPTrainingModel(vae=_VAE().bfloat16(), core=core, config=config, torch_dtype=torch.float32)


def _pair(memory, tmp_path):
    ptf = dict(ar_loss_scale=2., memory_history_dropout_probability=0.25 if memory else 0.,
               action_prefix_noise_probability=0.8, action_prefix_noise_std=0.03,
               action_prefix_noise_exclude_dims=(9, 19), action_prefix_noise_warmup_steps=600,
               action_prefix_embedding_dropout_sample_probability=0.65,
               action_prefix_embedding_dropout_rate=0.25, action_prefix_embedding_dropout_warmup_steps=600)
    weights = ([2.] * 3 + [1.] * 7) * 2 if memory else ()
    reference = _reference(memory, ptf, weights)
    cfg = _config(memory=memory, robust=memory, ptf=ptf)
    core = WallWm20VapArchModel.build_core(cfg.build_spec(), config=cfg)
    shell = WallWm20VapArchModel(cfg, core=core, vae=_VAE())
    path = tmp_path / "model.safetensors"
    save_file(reference.state_dict(), path)
    shell.load_pretrained(path)
    batch = _batch(core)
    batch["action_dof_mask"][0, 1:4] = False
    if weights:
        batch["action_loss_dimension_weights"] = torch.tensor(weights)
    return reference, shell, batch


def _check_layers(monkeypatch, hooks, ref, model):
    """Match entry, every masked layer output, then both streams after finalize."""
    entry = {}
    layers = []
    masks = []

    def record(_, inputs, kwargs, output):
        if not layers:
            video, action, text = inputs
            entry.update(video_text=torch.cat((text, video), dim=1), action=action)
        video, action, text = output
        layers.append({"video_text": torch.cat((text, video), dim=1), "action": action})
        masks.append(kwargs["joint_layout"].attention_mask())

    for block in ref.blocks:
        hooks.enter_context(block.register_forward_hook(record, with_kwargs=True))

    def check_entry(module, inputs):
        name = first.pop(module)
        assert_identical(inputs[0], entry[name], f"{name} entry")

    first = {stream.blocks[0].pre_attn_module: name for name, stream in model.blocks.items()}
    for module in first:
        hooks.enter_context(module.register_forward_pre_hook(check_entry))

    execute = model.engine._execute_attention
    run = model.engine.run

    def check_attention(packed, mask, backend, score_mod):
        for index, (actual, expected) in enumerate(zip(mask[:, 0], masks.pop(0), strict=True)):
            assert_same_mask(actual, expected, f"sample {index}")
        return execute(packed, mask, backend, score_mod)

    def check_engine(group, *args, **kwargs):
        assert len(layers) == group.num_layers
        kwargs["captures"] = {name: tuple(range(group.num_layers)) for name in group.stream_names}
        result = run(group, *args, **kwargs)
        assert not first and not masks, "Missing entry or attention call"
        for i, layer in enumerate(layers):
            for name, expected in layer.items():
                assert_identical(result.captured[name, i], expected, f"{name} layer {i}")
        for name, expected in layers[-1].items():
            assert_identical(result.states[name].hidden, expected, f"{name} engine exit")
        return result

    monkeypatch.setattr(model.engine, "_execute_attention", check_attention)
    monkeypatch.setattr(model.engine, "run", check_engine)


def _check_gradients(reference, shell):
    names = _published_key_map(shell.state_dict())
    for name, parameter in reference.named_parameters():
        other = shell.get_parameter(names[name])
        assert other.requires_grad == parameter.requires_grad, name
        if not parameter.requires_grad:
            continue
        actual, expected = other.grad, parameter.grad
        assert actual is not None and expected is not None, name
        # WALL-X applies the video head to all rows before selecting noisy rows.
        # Our head only sees noisy rows. Joint text/video and split modulation
        # also group broadcast-gradient sums differently in FP32 backward.
        if name.startswith(("core.video_head.", "core.video_time.", "core.video_identity.modality")) or name.endswith(
                ("_modulation", "video_o.bias", "text_o.bias")):
            assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), name
            assert_close(actual, expected, name, atol=1e-7)
        else:
            assert_identical(actual, expected, name)


def _compare_step(reference, shell, batch, step, monkeypatch):
    from wall_x.model.vap.runtime.wan_bridge import EncodedFirstFrameMemory, EncodedVideoSequence

    core = shell.core
    batch = {**batch, "global_step": step}
    reference.zero_grad(set_to_none=True)
    core.zero_grad(set_to_none=True)
    reference.core._v2_text_valid_mask = batch["text_valid"]
    history = None
    if "memory_latents" in batch:
        history = EncodedFirstFrameMemory(batch["memory_latents"], ("view1",), batch["memory_age_steps"],
                                          batch["memory_valid"])
    expected_heads = []
    outputs = {}

    def capture_heads(_, event, value):
        if event == "outputs":
            outputs.update(value)

    with ExitStack() as hooks, monkeypatch.context() as patch:
        _check_layers(patch, hooks, reference.core, core)
        hooks.enter_context(reference.core.register_forward_hook(lambda _, args, output: expected_heads.append(output)))
        hooks.enter_context(core.register_step_hook(capture_heads))
        torch.random.default_generator.manual_seed(528)
        expected = reference._forward_parallel_teacher_forcing(
            encoded=EncodedVideoSequence(batch["video"], ("view1", "view2", "view3"), 9, 2, 1),
            first_frame_memory=history, clean_actions=batch["action"], dof_mask=batch["action_dof_mask"],
            view_ids=batch["video_camera_ids"], text_context=batch["text_hidden"],
            generator=None, global_step=step, _minimal_metrics=True)
        expected["total_loss"].backward()
        rng = torch.get_rng_state()

        torch.random.default_generator.manual_seed(528)
        loss, actual = core(batch)
        loss.backward()
    assert_identical(torch.get_rng_state(), rng, "CPU RNG")
    head, = expected_heads
    assert_identical(outputs["video_flow"], head.layout.noisy_video(head.video_velocity), "video head")
    assert_identical(outputs["action_flow"], head.action_velocity, "action head")
    for key in ("total_loss", "video_loss", "action_loss", "ar_stage_a0_loss", "ar_stage_v0_loss",
                "ar_stage_a1_loss", "ar_stage_v1_loss"):
        assert_identical(actual[key], expected[key], key)
    _check_gradients(reference, shell)
    return {key: value.detach() for key, value in outputs.items()}


@pytest.mark.usefixtures("wall_x")
@pytest.mark.parametrize("memory,step", [(False, 0), (True, 599), (True, 600)])
def test_training_step_matches_wall_x(memory, step, tmp_path, monkeypatch):
    reference, shell, batch = _pair(memory, tmp_path)
    _compare_step(reference, shell, batch, step, monkeypatch)


@pytest.mark.usefixtures("wall_x")
def test_all_valid_text_matches_wall_x_and_changes_both_heads(tmp_path, monkeypatch):
    reference, shell, batch = _pair(False, tmp_path)
    capacity = shell.config.text_capacity
    batch["text_hidden"] = batch["text_hidden"][:, :capacity]
    batch["text_valid"] = batch["text_valid"][:, :capacity]
    assert not batch["text_valid"].all()
    padded = _compare_step(reference, shell, batch, 0, monkeypatch)
    batch["text_valid"] = torch.ones_like(batch["text_valid"])
    full = _compare_step(reference, shell, batch, 0, monkeypatch)
    for key in ("video_flow", "action_flow"):
        assert not torch.equal(full[key], padded[key]), key
