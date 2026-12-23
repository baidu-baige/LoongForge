# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LingBot-VA on arch (``lingbot_va_arch``): the pieces checked on the host.

The step layout, the visibility and the RoPE table are compared with the
upstream implementation in ``model/lingbot_va`` cell for cell. The full
training step against upstream runs on the GPU in
``test_arch_lingbot_va_parity.py``.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from loongforge.models.embodied.arch.factory.lingbot_va import LingBotVAArchModel, LingBotVAConfig
from loongforge.models.embodied.arch.factory.lingbot_va.step_layout import ChunkWindowLayout
from loongforge.models.embodied.arch.geometry.phases import Phase
from loongforge.models.embodied.arch.streams.blocks.wan_dit import PackedRope3D
from loongforge.models.embodied.registry import MODEL_REGISTRY

_TINY = dict(residual_width=64, num_heads=2, head_dim=32, num_layers=2, ffn_width=128)


def _tiny_config(**overrides) -> LingBotVAConfig:
    return LingBotVAConfig(streams=dict(video=_TINY, action=_TINY), text_width=32, dtype="float32",
                           geometry=dict(action_dim=8), fused_kernels=False, **overrides)


def _step_layout(**overrides) -> ChunkWindowLayout:
    return replace(_tiny_config().build_spec().step_layout, **overrides)


def _legacy_wan():
    pytest.importorskip("diffusers")
    pytest.importorskip("triton")
    from loongforge.models.embodied.lingbot_va.modules import wan_model

    return wan_model


def test_registry_keeps_upstream_key():
    import loongforge.models.embodied.arch.factory  # noqa: F401

    assert MODEL_REGISTRY["lingbot_va_arch"] is LingBotVAArchModel
    assert LingBotVAConfig().model_type == "lingbot_va_arch"


def test_layout_blocks_and_padding():
    layout = _step_layout(patch=(1, 2, 2)).build((2, 48, 3, 4, 4), (2, 8, 3, 4, 1), chunk=2)
    labels = dict(layout.labels)
    video, action = 2 * 2 * 3 * 2 * 2, 2 * 2 * 3 * 4
    total = video + action
    assert labels["frame"].numel() == total + (-total) % 128
    assert [(seg.stream, seg.start, seg.stop) for seg in layout.segments] == [
        ("video", 0, video), ("action", video, labels["frame"].numel())]
    phases = labels["phase"][:total].unique_consecutive().tolist()
    assert phases == [Phase.FUTURE, Phase.CURRENT, Phase.ACTION, Phase.ACTION_CONDITION]
    for name in ("sample_id", "frame", "noise", "phase"):
        assert (labels[name][total:] == -1).all()
    assert labels["frame"][:12].tolist() == [0] * 8 + [2] * 4
    assert labels["frame"][video:video + 12].tolist() == [1] * 8 + [3] * 4


@pytest.mark.parametrize("batch,frames,steps", [(1, 4, 4), (2, 3, 2), (2, 5, 4)])
@pytest.mark.parametrize("chunk,window", [(1, 4), (2, 5), (4, 64)])
def test_visibility_is_the_upstream_mask(batch, frames, steps, chunk, window, monkeypatch):
    wan_model = _legacy_wan()
    monkeypatch.setattr(wan_model, "_COMPILED_CREATE_BLOCK_MASK_ERROR", "eager")
    monkeypatch.setattr(wan_model.FlexAttnFunc, "self_mask_cache", {})
    video_shape, action_shape = (batch, 48, frames, 4, 4), (batch, 8, frames, steps, 1)
    step = _step_layout(patch=(1, 2, 2))
    ours = step.visibility(window).evaluate(step.build(video_shape, action_shape, chunk=chunk))
    total = ours.shape[0]
    tokens = 2 * batch * frames * (4 + steps)
    wan_model.FlexAttnFunc.init_mask(video_shape, action_shape, total - tokens, chunk, window, (1, 2, 2), "cpu")
    q, k = torch.meshgrid(torch.arange(total), torch.arange(total), indexing="ij")
    zero = torch.zeros((), dtype=torch.long)
    upstream = wan_model.FlexAttnFunc.attention_mask.mask_mod(zero, zero, q, k)
    assert torch.equal(ours, upstream.bool())


def test_rope_is_the_upstream_table():
    wan_model = _legacy_wan()
    from loongforge.models.embodied.lingbot_va.modules.flow_match import get_mesh_id

    head_dim, batch = 48, 2
    video = torch.zeros(2 * batch, 4, 3, 8, 6)
    action = torch.zeros(2 * batch, 8, 3, 4, 1)
    ours = torch.cat([PackedRope3D(head_dim, patch=(1, 2, 2))(video), PackedRope3D(head_dim, action=True)(action)])
    rope = wan_model.WanRotaryPosEmbed(head_dim, (1, 2, 2), 1024)
    latent_grid = get_mesh_id(3, 4, 3, 0)[None].repeat(batch, 1, 1).permute(1, 0, 2).flatten(1)[None]
    action_grid = get_mesh_id(3, 4, 1, 1, action=True)[None].repeat(batch, 1, 1).permute(1, 0, 2).flatten(1)[None]
    upstream = rope.forward_pair(latent_grid, action_grid)[0]
    assert torch.equal(ours[:, 0], upstream)


def test_step_layout_draws_chunk_then_window_on_the_host():
    step = _step_layout(chunk_size=4, window_size=64, patch=(1, 2, 2))
    raw = {"video": torch.zeros(1, 48, 4, 4, 4), "action": torch.zeros(1, 8, 4, 2, 1)}
    torch.manual_seed(7)
    chunk = int(torch.randint(1, 5, (1,)).item())
    window = int(torch.randint(4, 65, (1,)).item())
    after = torch.get_rng_state()
    torch.manual_seed(7)
    layout, (plan,) = step(None, raw)
    assert torch.equal(torch.get_rng_state(), after)
    expected = step.build(tuple(raw["video"].shape), tuple(raw["action"].shape), chunk=chunk)
    assert torch.equal(dict(layout.labels)["frame"], dict(expected.labels)["frame"])
    assert torch.equal(plan.structural, step.visibility(window).evaluate(expected))


class _PreparedBatch:
    """Stands in for ``LingBotVAPreparedBatch``, which offers ``as_dict`` only."""

    def __init__(self, **values):
        self.values = values

    def as_dict(self):
        return dict(self.values)


def test_training_step_on_the_host():
    cfg = _tiny_config()
    spec = cfg.build_spec()
    torch.manual_seed(0)
    model = LingBotVAArchModel(cfg, LingBotVAArchModel.build_core(spec, config=cfg), vae=None, image_encoder=None)
    assert model.vae is None
    batch = _PreparedBatch(latents=torch.randn(2, 48, 4, 8, 8), actions=torch.randn(2, 8, 4, 4, 1),
                           actions_mask=torch.rand(2, 8, 4, 4, 1) > 0.3, text_emb=torch.randn(2, 7, 32))
    loss, metrics = model(batch, iteration=3)
    loss.backward()
    assert torch.isfinite(loss)
    assert set(metrics) >= {"loss_video_flow", "loss_action_flow"}
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
