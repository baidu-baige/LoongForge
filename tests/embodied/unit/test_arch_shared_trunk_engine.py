# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""The shared-trunk building blocks: ``TrunkSpec``, ``SharedTrunkEngine`` and friends.

Everything here runs on the CPU with tiny shapes. The model-level checks
against the LingBot-VA reference live in ``test_arch_lingbot_va.py``.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from loongforge.embodied.model.arch.broadcast import BroadcastSpec
from loongforge.embodied.model.arch.diffusion.loss import (BatchKeyMask, Bsmntw, LossSpec,
                                                           MeanSquaredError, UnitMaskedMean)
from loongforge.embodied.model.arch.diffusion.timesteps import (DiscreteUniformShift, RngPolicy,
                                                                TimestepSampler, shifted_grid)
from loongforge.embodied.model.arch.factory import LingbotVaConfig, LingbotVaModel
from loongforge.embodied.model.arch.geometry import GeometrySpec
from loongforge.embodied.model.arch.builder import WorldModel
from loongforge.embodied.model.arch.layout import TokenLayout
from loongforge.embodied.model.arch.loss_proto import ReduceInputs
from loongforge.embodied.model.arch.spec.core import Spec
from loongforge.embodied.model.arch.streams.blocks import (WanSharedTrunk, WanTrunkActionEntry,
                                                           WanTrunkVideoEntry, rope_freqs_3d,
                                                           rope_freqs_from_positions, assemble_freqs_3d,
                                                           sinusoidal_embedding)
from loongforge.embodied.model.arch.streams.engine import (AttentionGroup, JointAttentionEngine,
                                                           SharedTrunkEngine, TrunkSpec)
from loongforge.embodied.model.arch.streams.spec import StreamSpec, TokenTimestep


def _stream(name: str, **overrides) -> StreamSpec:
    fields = dict(name=name, impl=Spec(WanTrunkVideoEntry), residual_width=32, num_heads=2, head_dim=16,
                  num_layers=2, ffn_width=64, token_timestep=TokenTimestep(), timestep_embed_width=8)
    return StreamSpec(**{**fields, **overrides})


def _tiny_config(**overrides) -> LingbotVaConfig:
    fields = dict(dtype="float32", hidden_size=64, num_heads=4, ffn_width=128, num_layers=2, text_dim=32,
                  latent_channels=4, action_dim=6, compiled_flex=False, attention_backend="dense",
                  geometry={"frame_height": 4, "frame_width": 6, "action_video_freq_ratio": 2})
    return LingbotVaConfig(**{**fields, **overrides})


def _batch(frames: int, *, seed: int = 0) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {"latents": torch.randn(1, 4, frames, 4, 6, generator=generator),
            "actions": torch.randn(1, 6, frames, 2, 1, generator=generator),
            "actions_mask": torch.rand(1, 6, frames, 2, 1, generator=generator) > 0.3,
            "text_emb": torch.randn(1, 7, 32, generator=generator)}


# ---- TrunkSpec / AttentionGroup ----


def test_a_trunk_group_requires_equal_stream_shapes():
    video, action = _stream("video"), _stream("action", ffn_width=96)
    with pytest.raises(ValueError, match="must agree on residual_width"):
        AttentionGroup(streams=(video, action), num_layers=2, trunk=TrunkSpec(Spec(WanSharedTrunk)))


def test_trunk_streams_declare_no_cross_attention_slots_of_their_own():
    video = _stream("video", cross_kv_slots=("text",))
    with pytest.raises(ValueError, match="declare them on the TrunkSpec"):
        AttentionGroup(streams=(video,), num_layers=2, trunk=TrunkSpec(Spec(WanSharedTrunk)))


def test_trunk_streams_run_every_trunk_layer():
    with pytest.raises(ValueError, match="one-to-one onto all 3 layers"):
        AttentionGroup(streams=(_stream("video"),), num_layers=3, trunk=TrunkSpec(Spec(WanSharedTrunk)))


def test_the_joint_engine_refuses_a_trunk_spec_before_allocating():
    spec = _tiny_config().build_spec()
    with pytest.raises(ValueError, match="bind SharedTrunkEngine"):
        WorldModel.from_spec(spec, engine_cls=JointAttentionEngine)


# ---- geometry and layout ----


def test_dynamic_frames_scale_the_action_horizon_with_the_frame_count():
    geometry = GeometrySpec(frame_height=4, frame_width=6, num_frames=3, vae_spatial_stride=1,
                            vae_temporal_stride=1, latent_channels=4, action_horizon=6,
                            action_video_freq_ratio=2, action_dim=6, dynamic_frames=True)
    seven = geometry.with_latent_frames(7)
    assert seven.latent_grid == (7, 4, 6) and seven.action_horizon == 14
    assert geometry.with_latent_frames(3) is geometry
    with pytest.raises(ValueError, match="requires dynamic_frames"):
        replace(geometry, dynamic_frames=False).with_latent_frames(4)


def test_context_copies_repeat_the_labels_and_mark_noise_level():
    geometry = GeometrySpec(frame_height=2, frame_width=2, num_frames=2, vae_spatial_stride=1,
                            vae_temporal_stride=1, latent_channels=4, patch_size=(1, 1, 1),
                            action_horizon=4, action_video_freq_ratio=2, action_dim=3)
    base = TokenLayout.from_geometry(geometry, (_stream("video"), _stream("action")))
    layout = base.with_context_copies(("video",))
    video, action = layout.range_of("video"), layout.range_of("action")
    assert (video.length, action.length) == (16, 4) and action.start == 16
    level = layout.labels_of("noise_level")
    assert level[:8].eq(0).all() and level[8:16].eq(1).all() and level[16:].eq(0).all()
    frames = layout.labels_of("frame")
    assert torch.equal(frames[:8], frames[8:16])
    with pytest.raises(ValueError, match="already has a source"):
        layout.with_context_copies(("action",))


# ---- timesteps and weights ----


def test_the_discrete_grid_is_the_lingbot_scheduler_table():
    shift, steps = 5.0, 1000
    sigmas = torch.linspace(1.0, 0.0, steps + 1)[:-1]
    assert torch.equal(shifted_grid(shift, steps), shift * sigmas / (1 + (shift - 1) * sigmas))
    torch.manual_seed(3)
    drawn = DiscreteUniformShift(shift=shift).sample((4, 5), device=torch.device("cpu"), dtype=torch.float32)
    assert torch.isin(drawn, shifted_grid(shift, steps)).all()
    low = DiscreteUniformShift(shift=shift, low=0.5, high=1.0).sample((256,), device=torch.device("cpu"),
                                                                      dtype=torch.float32)
    assert torch.isin(low, shifted_grid(shift, steps)[500:]).all()


def test_batch_shared_sampling_repeats_one_draw_across_the_batch():
    sampler = TimestepSampler(DiscreteUniformShift(shift=5.0), broadcast=BroadcastSpec(("frame",)),
                              batch_shared=True)
    drawn = sampler.sample(3, device=torch.device("cpu"), axis_sizes=(4,))
    assert drawn.shape == (3, 4) and torch.equal(drawn[0], drawn[2])


def test_float32_bsmntw_is_the_lingbot_weight_table():
    shift, steps = 5.0, 1000
    timesteps = shifted_grid(shift, steps) * steps
    weights = torch.exp(-2 * ((timesteps - steps / 2) / steps) ** 2)
    weights = weights - weights.min()
    table = weights * (steps / weights.sum())
    ids = torch.tensor([[0, 17, 500, 999]])
    sampler = TimestepSampler(DiscreteUniformShift(shift=shift), rng=RngPolicy(sigma_dtype="float32"))
    from loongforge.embodied.model.arch.loss_proto import WeightInputs
    got = Bsmntw(grid_dtype=torch.float32)(WeightInputs(t=timesteps[ids], sampler=sampler, num_train_timesteps=steps))
    assert torch.allclose(got, table[ids], rtol=0, atol=1e-6)


# ---- reducer and mask ----


def _unit_reference(error: torch.Tensor, weight: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    """LingBot's ``_baseline_loss_reduction`` for a 5-D error."""
    valid = torch.ones_like(error) if valid is None else valid.float()
    weighted = (error * weight[:, None, :, None, None] * valid).permute(0, 2, 3, 4, 1).flatten(0, 1).flatten(1)
    count = valid.permute(0, 2, 3, 4, 1).flatten(0, 1).flatten(1).sum(dim=1)
    return (weighted.sum(dim=1) / (count + 1e-6)).mean()


def test_unit_masked_mean_is_the_lingbot_per_frame_reduction():
    generator = torch.Generator().manual_seed(0)
    prediction = torch.randn(2, 3, 4, 2, 2, generator=generator)
    target = torch.randn(2, 3, 4, 2, 2, generator=generator)
    weight = torch.rand(2, 4, generator=generator)
    valid = torch.rand(2, 3, 4, 2, 2, generator=generator) > 0.4
    valid[0, :, 1] = False                       # an empty frame still counts in the mean
    reducer = UnitMaskedMean(eps=1e-6)
    error = (prediction - target).square()
    for mask in (None, valid):
        got = reducer(MeanSquaredError(), ReduceInputs(prediction, target, weight=weight, valid_mask=mask))
        assert torch.allclose(got, _unit_reference(error, weight, mask), rtol=1e-6)
    # Token-major [B, F * T, D] groups F contiguous frames off the weight.
    tokens = lambda x: x.permute(0, 2, 3, 4, 1).flatten(1, 3)
    got = reducer(MeanSquaredError(), ReduceInputs(tokens(prediction), tokens(target), weight=weight,
                                                   valid_mask=tokens(valid)))
    assert torch.allclose(got, _unit_reference(error, weight, valid), rtol=1e-6)


def test_unit_masked_mean_rejects_a_gate():
    from loongforge.embodied.model.arch.diffusion.loss import BatchGate
    with pytest.raises(ValueError, match="gate is incompatible"):
        LossSpec(name="x", head="x", reducer=UnitMaskedMean(), gate=BatchGate("flag"))


def test_batch_key_mask_reads_the_raw_shaped_mask_verbatim():
    mask = BatchKeyMask("valid")
    raw = torch.zeros(2, 3)
    flags = torch.tensor([[True, False, True], [False, False, True]])
    assert torch.equal(mask({"valid": flags}, raw), flags)
    assert mask({}, raw) is None
    with pytest.raises(ValueError, match="must have the raw shape"):
        mask({"valid": flags[:, :2]}, raw)
    assert mask.batch_inputs == (("valid", torch.bool),)


# ---- RoPE and timestep features ----


def test_coordinate_rope_equals_the_table_rope_on_integer_grids():
    grid = (3, 2, 4)
    table = assemble_freqs_3d(rope_freqs_3d(48), grid)
    coords = torch.stack(torch.meshgrid(*(torch.arange(n) for n in grid), indexing="ij"), dim=-1).reshape(-1, 3)
    assert torch.equal(rope_freqs_from_positions(48, coords), table)
    assert rope_freqs_from_positions(48, coords, complex_dtype=torch.complex64).dtype == torch.complex64


def test_float32_timestep_features_are_the_diffusers_ones():
    t = torch.tensor([0.0, 17.5, 999.0])
    half = 128
    frequency = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    angles = t[:, None] * frequency[None]
    want = torch.cat([angles.cos(), angles.sin()], dim=1)
    assert torch.equal(sinusoidal_embedding(256, t, precision="float32"), want)


# ---- the engine through a tiny model ----


def test_the_engine_runs_any_frame_count_and_returns_only_own_tokens():
    torch.manual_seed(0)
    model = LingbotVaModel.from_pretrained(_tiny_config())
    assert isinstance(model.core.engine, SharedTrunkEngine)
    captured = {}
    model.core.register_step_hook(lambda m, event, value: captured.update(value) if event == "outputs" else None)
    for frames in (2, 5):
        loss, metrics = model(_batch(frames), iteration=0)
        loss.backward()
        assert torch.isfinite(loss)
        assert captured["video_flow"].shape == (1, 4, frames, 4, 6)
        assert captured["action_flow"].shape == (1, frames * 2, 6)
        assert set(metrics) >= {"loss", "loss_video_flow", "loss_action_flow"}
    assert all(p.grad is not None for p in model.core.parameters())


def test_trunk_entries_build_no_layers_of_their_own():
    model = LingbotVaModel.from_pretrained(_tiny_config())
    for name in ("video", "action"):
        assert len(model.core.blocks[name].blocks) == 0
        with pytest.raises(RuntimeError, match="layers_in_trunk"):
            model.core.blocks[name].pre_attn(None, local_layer_id=0)
    assert len(model.core.trunks["0"].blocks) == 2
    assert isinstance(model.core.blocks["action"], WanTrunkActionEntry)
