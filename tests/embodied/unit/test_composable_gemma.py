# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Gemma stream blocks (adaRMS, SwiGLU, GQA RoPE, entries)."""

from __future__ import annotations

import math

import pytest
import torch

from loongforge.models.embodied.composable.geometry.spec import GeometrySpec
from loongforge.models.embodied.composable.spec.core import Spec
from loongforge.models.embodied.composable.streams.blocks.gemma import (
    GemmaRMSNorm,
    GemmaVlmStream,
    gated_residual,
    sin_first_sinusoidal_embedding,
)
from loongforge.models.embodied.composable.streams.spec import StreamSpec

WIDTH, HEADS, KV, HEAD_DIM, LAYERS, FFN, ACTION_DIM, HORIZON = (
    32, 2, 1, 8, 2, 64, 7, 4)


def _spec(**kw) -> StreamSpec:
    base = dict(name="action", impl=Spec(GemmaVlmStream, {}),
                residual_width=WIDTH, num_heads=HEADS,
                num_kv_heads=KV, head_dim=HEAD_DIM, num_layers=LAYERS,
                ffn_width=FFN, needs_timestep=True, timestep_embed_width=WIDTH)
    base.update(kw)
    return StreamSpec(**base)


def _geometry() -> GeometrySpec:
    return GeometrySpec(action_dim=ACTION_DIM, action_horizon=HORIZON,
                        static_seq_len=16)


def _action_stream() -> GemmaVlmStream:
    return GemmaVlmStream(spec=_spec(), geometry=_geometry())


def test_gated_residual_matches_reference_rules():
    x = torch.randn(2, 3, 4)
    y = torch.randn(2, 3, 4)
    gate = torch.randn(2, 3, 4)
    assert gated_residual(None, None, None) is None
    assert torch.equal(gated_residual(x, None, None), x)
    assert torch.equal(gated_residual(None, x, gate), x)
    assert torch.equal(gated_residual(x, y, None), x + y)
    assert torch.equal(gated_residual(x, y, gate), x + y * gate)


def test_rms_norm_unconditioned_uses_one_plus_weight():
    torch.manual_seed(0)
    norm = GemmaRMSNorm(WIDTH)
    with torch.no_grad():
        norm.weight.copy_(torch.arange(WIDTH, dtype=torch.float32) * 0.01)
    x = torch.randn(2, 5, WIDTH)
    var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
    expected = x * torch.rsqrt(var + norm.eps) * (1.0 + norm.weight.float())
    out, gate = norm(x)
    assert gate is None and norm.dense is None
    assert out.dtype == x.dtype
    assert torch.allclose(out, expected.type_as(x), atol=1e-6)


def test_rms_norm_conditioned_chunks_scale_shift_gate_in_order():
    torch.manual_seed(0)
    norm = GemmaRMSNorm(WIDTH, cond_dim=8)
    x = torch.randn(2, 5, WIDTH)
    cond = torch.randn(2, 8)
    out, gate = norm(x, cond=cond)
    mod = norm.dense(cond).unsqueeze(1)
    scale, shift, gate_ref = mod.chunk(3, dim=-1)
    var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
    normed = x * torch.rsqrt(var + norm.eps)
    expected = (normed * (1 + scale.float()) + shift.float()).to(x.dtype)
    assert torch.equal(gate, gate_ref.to(x.dtype))
    assert torch.allclose(out, expected, atol=1e-6)
    with pytest.raises(ValueError):
        norm(x, cond=torch.randn(2, 9))


def test_sinusoid_is_sin_first_geometric():
    t = torch.tensor([0.37, 1.25])
    emb = sin_first_sinusoidal_embedding(8, t, min_period=4e-3, max_period=4.0)
    frac = torch.linspace(0.0, 1.0, 4, dtype=torch.float64)
    period = 4e-3 * (4.0 / 4e-3) ** frac
    phase = (1.0 / period * 2 * math.pi)[None, :] * t.double()[:, None]
    expected = torch.cat([phase.sin(), phase.cos()], dim=1).float()
    assert torch.allclose(emb.float(), expected, atol=1e-5)


def test_action_stream_prepare_builds_cond_and_gqa_qkv():
    torch.manual_seed(0)
    stream = _action_stream()
    x = torch.randn(2, HORIZON, ACTION_DIM)
    t = torch.rand(2)
    state = stream.prepare(x, timestep=t)
    assert state.hidden.shape == (2, HORIZON, WIDTH)
    assert state.extras["cond"].shape == (2, WIDTH)
    assert state.modulation is None
    qkv = stream.pre_attn(state, local_layer_id=0)
    assert qkv.q.shape == (2, HORIZON, HEADS, HEAD_DIM)
    assert qkv.k.shape == (2, HORIZON, KV, HEAD_DIM)   # GQA: fewer kv heads
    assert qkv.v.shape == qkv.k.shape


def test_post_attn_and_finalize_keep_token_count_and_apply_norm():
    torch.manual_seed(0)
    stream = _action_stream()
    state = stream.prepare(torch.randn(2, HORIZON, ACTION_DIM),
                           timestep=torch.rand(2))
    qkv = stream.pre_attn(state, local_layer_id=0)
    out = torch.randn_like(qkv.q)
    nxt = stream.post_attn(state, out, local_layer_id=0)
    assert nxt.num_tokens == state.num_tokens
    assert nxt.hidden.shape == state.hidden.shape
    fin = stream.finalize(nxt)
    assert fin.num_tokens == state.num_tokens
    norm = stream.norm
    var = torch.mean(torch.square(nxt.hidden.float()), dim=-1, keepdim=True)
    normed = nxt.hidden * torch.rsqrt(var + norm.eps)
    scale, shift, _ = norm.dense(nxt.extras["cond"]).unsqueeze(1).chunk(
        3, dim=-1)
    expected = (normed * (1 + scale.float()) + shift.float()).to(
        nxt.hidden.dtype)
    assert torch.allclose(fin.hidden, expected, atol=1e-5)


def test_timestep_presence_is_validated():
    stream = _action_stream()
    with pytest.raises(ValueError):
        stream.prepare(torch.randn(2, HORIZON, ACTION_DIM))
    spec = _spec(name="vlm", needs_timestep=False, timestep_embed_width=None)
    plain = GemmaVlmStream(spec=spec, geometry=_geometry(), vocab_size=64)
    with pytest.raises(ValueError):
        plain.prepare(torch.zeros(2, 5, dtype=torch.long), timestep=torch.rand(2))


def test_token_entry_scales_by_sqrt_width():
    torch.manual_seed(0)
    spec = _spec(name="vlm", needs_timestep=False, timestep_embed_width=None)
    stream = GemmaVlmStream(spec=spec, geometry=_geometry(), vocab_size=64)
    ids = torch.zeros(2, 5, dtype=torch.long)
    state = stream.prepare(ids)
    expected = stream.embed_tokens(ids) * (WIDTH ** 0.5)
    assert torch.allclose(state.hidden, expected)


def test_vision_prefix_entry_concatenates_image_then_language():
    torch.manual_seed(0)
    spec = _spec(name="vlm", needs_timestep=False, timestep_embed_width=None)
    stream = GemmaVlmStream(
        spec=spec, geometry=_geometry(), vocab_size=64, build_vision=True,
        vision_hidden_size=16, vision_intermediate_size=32, vision_layers=2,
        vision_heads=2, vision_patch_size=4, vision_image_size=8)
    ids = torch.zeros(2, 3, dtype=torch.long)
    image = torch.randn(2, 3, 8, 8)
    sample = {"images": [image]}
    state = stream.prepare(ids, sample=sample)
    patches = (8 // 4) ** 2
    assert state.hidden.shape == (2, patches + 3, WIDTH)
    lang = stream.embed_tokens(ids) * (WIDTH ** 0.5)
    assert torch.allclose(state.hidden[:, patches:].float(), lang.float(),
                          atol=1e-5)


def test_position_ids_from_pad_mask_and_offset():
    torch.manual_seed(0)
    spec = _spec(name="vlm", needs_timestep=False, timestep_embed_width=None)
    stream = GemmaVlmStream(spec=spec, geometry=_geometry(), vocab_size=64,
                            pad_mask_key="pad", position_offset_key="offset")
    ids = torch.zeros(2, 4, dtype=torch.long)
    pad = torch.tensor([[True, True, False, True], [True, False, False, True]])
    sample = {"pad": pad, "offset": torch.tensor([7, 3])}
    state = stream.prepare(ids, sample=sample)
    ids_expected = (torch.cumsum(pad.long(), dim=1) - 1
                    + torch.tensor([7, 3])[:, None])
    cos = state.extras["cos"]
    inv = 1.0 / (10000.0 ** (
        torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    angles = ids_expected[:, :, None].float() * inv[None, None, :]
    emb = torch.cat((angles, angles), dim=-1)
    assert torch.allclose(cos, emb.cos().to(cos.dtype), atol=1e-5)


def test_entry_width_mismatch_raises():
    spec = _spec(name="vlm", needs_timestep=False, timestep_embed_width=None)
    stream = GemmaVlmStream(spec=spec, geometry=_geometry())
    with pytest.raises(ValueError):
        stream.prepare(torch.randn(2, 4, WIDTH + 1))



def test_rope_base_follows_dtype_cast_without_checkpoint_keys():
    stream = _action_stream()
    expected = stream._inv_freq.bfloat16().float()
    stream.bfloat16()
    assert torch.equal(stream._inv_freq.float(), expected)
    assert not any("inv_freq" in key for key in stream.state_dict())
