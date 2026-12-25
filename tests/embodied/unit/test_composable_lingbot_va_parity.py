# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Training-step parity between ``lingbot_va_composable`` and the upstream ``lingbot_va`` model.

One random-weight model is built upstream, saved as safetensors and loaded into
the composable model through ``load_pretrained`` (rename table, Transformer Engine
``_extra_state`` and a strict load). Both then take the same batch from the
same global seed, and the loss, every parameter gradient and the host and
device generator states after the step are compared.

Upstream compiles its helpers with ``torch.compile``; they are swapped for
their eager bodies here, so both sides run the same kernels. Parameters are cast
to bfloat16 and buffers keep their dtype, as FSDP's parameter dtype does.

Self-attention is the one kernel that cannot be shared bit for bit: the
compiled FlexAttention kernel is generated from the mask function, and
upstream's mask function computes the visibility from token ids while the composable
one reads a precomputed matrix. The two masks are equal cell for cell
(``test_composable_lingbot_va.py``), but the generated kernels round differently.
The bit-exact check therefore runs both sides on uncompiled FlexAttention, and
a second check runs each on its own compiled kernel (same tile config,
``test_composable_kernels.py``) with a tolerance.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_WIDTH, _HEADS, _FFN, _LAYERS, _TEXT, _ACTION = 128, 2, 256, 2, 32, 8


def _eager_upstream(monkeypatch, *, eager_flex: bool):
    pytest.importorskip("transformer_engine")
    pytest.importorskip("diffusers")
    from loongforge.models.embodied.lingbot_va import modeling_lingbot_va
    from loongforge.models.embodied.lingbot_va.modules import wan_model

    monkeypatch.setattr(wan_model, "_COMPILED_CREATE_BLOCK_MASK_ERROR", "eager")
    monkeypatch.setattr(wan_model.FlexAttnFunc, "self_mask_cache", {})
    monkeypatch.setattr(wan_model, "_COMPILED_TIME_EMBED", wan_model._time_embed_from_projected)
    monkeypatch.setattr(wan_model, "_COMPILED_TEXT_EMBED", wan_model._text_embed_compiled)
    for name in [name for name in vars(wan_model) if name.startswith("_LAYERWISE_")]:
        monkeypatch.setattr(wan_model, name, vars(wan_model)["_layerwise_" + name[len("_LAYERWISE_"):].lower()])
    monkeypatch.setattr(modeling_lingbot_va, "_COMPILED_BASELINE_LOSS_REDUCTION",
                        modeling_lingbot_va._baseline_loss_reduction)
    monkeypatch.setattr(modeling_lingbot_va, "_COMPILED_NOISE_AND_TARGET", modeling_lingbot_va._noise_and_target)
    monkeypatch.setattr(modeling_lingbot_va, "_COMPILED_ACTION_MASK", modeling_lingbot_va._apply_action_mask)
    if eager_flex:
        from torch.nn.attention.flex_attention import flex_attention

        from loongforge.models.embodied.composable.streams.kernels import flex

        def eager(q, k, v, mask):
            return flex_attention(q, k, v, block_mask=mask)

        monkeypatch.setattr(wan_model, "_SELF_FLEX_DIVISIBLE_COMPILED_SELF_FLEX", eager)
        monkeypatch.setattr(flex, "_COMPILED_FLEX", eager)
    return modeling_lingbot_va


def _bf16_parameters(model: torch.nn.Module) -> torch.nn.Module:
    for param in model.parameters():
        param.data = param.data.to(torch.bfloat16)
    return model


def _build_pair(monkeypatch, tmp_path, *, noisy_cond_prob: float, eager_flex: bool):
    from safetensors.torch import save_file

    from loongforge.models.embodied.composable.factory.lingbot_va import LingBotVAArchModel, LingBotVAConfig

    upstream_module = _eager_upstream(monkeypatch, eager_flex=eager_flex)
    torch.manual_seed(0)
    upstream = upstream_module.LingBotVAEmbodiedModel(dict(
        num_attention_heads=_HEADS, hidden_size=_WIDTH, action_dim=_ACTION, text_dim=_TEXT,
        ffn_hidden_size=_FFN, num_layers=_LAYERS, lingbot_va_use_flex_attention=True,
        lingbot_va_noisy_cond_prob=noisy_cond_prob))
    upstream = _bf16_parameters(upstream.to("cuda"))
    path = tmp_path / "transformer.safetensors"
    save_file({key: value.contiguous() for key, value in upstream.model.state_dict().items()}, str(path))

    stream = dict(residual_width=_WIDTH, num_heads=_HEADS, head_dim=_WIDTH // _HEADS, num_layers=_LAYERS,
                  ffn_width=_FFN)
    cfg = LingBotVAConfig(streams=dict(video=stream, action=stream), text_width=_TEXT,
                          geometry=dict(action_dim=_ACTION), noisy_cond_prob=noisy_cond_prob)
    arch = LingBotVAArchModel(cfg, LingBotVAArchModel.build_core(cfg.build_spec(), config=cfg),
                              vae=None, image_encoder=None)
    arch.load_pretrained(str(path))
    return upstream, _bf16_parameters(arch.to("cuda"))


def _batch() -> dict:
    generator = torch.Generator().manual_seed(1)
    shape = (2, _ACTION, 4, 4, 1)
    return dict(latents=torch.randn(2, 48, 4, 8, 8, generator=generator).to("cuda", torch.bfloat16),
                actions=torch.randn(*shape, generator=generator).cuda(),
                actions_mask=(torch.rand(*shape, generator=generator) > 0.3).cuda(),
                text_emb=torch.randn(2, 7, _TEXT, generator=generator).to("cuda", torch.bfloat16))


def _step(model: torch.nn.Module, batch: dict, seed: int):
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    loss, metrics = model(dict(batch))
    loss.backward()
    return loss.detach(), metrics, torch.get_rng_state(), torch.cuda.get_rng_state()


def _grad_pairs(upstream, arch):
    from loongforge.models.embodied.composable.factory.lingbot_va import lingbot_va_to_arch

    theirs = dict(upstream.model.named_parameters())
    ours = dict(arch.core.named_parameters())
    names = lingbot_va_to_arch({name: name for name in theirs})
    assert set(names) == set(ours)
    return [(name, ours[name].grad, theirs[upstream_name].grad) for name, upstream_name in names.items()]


def test_load_pretrained_is_strict_and_exact(monkeypatch, tmp_path):
    upstream, arch = _build_pair(monkeypatch, tmp_path, noisy_cond_prob=0.5, eager_flex=True)
    from loongforge.models.embodied.composable.factory.lingbot_va import lingbot_va_to_arch

    mapped = lingbot_va_to_arch(upstream.model.state_dict())
    state = arch.core.state_dict()
    assert all(torch.equal(state[key], value) for key, value in mapped.items())


@pytest.mark.parametrize("noisy_cond_prob", [0.5, 1.0])
def test_training_step_is_bit_exact(monkeypatch, tmp_path, noisy_cond_prob):
    upstream, arch = _build_pair(monkeypatch, tmp_path, noisy_cond_prob=noisy_cond_prob, eager_flex=True)
    batch = _batch()
    for seed in range(4):
        loss, metrics, host, device = _step(upstream, batch, seed)
        arch_loss, arch_metrics, arch_host, arch_device = _step(arch, batch, seed)
        assert torch.equal(arch_host, host) and torch.equal(arch_device, device)
        assert torch.equal(arch_loss, loss)
        assert torch.equal(arch_metrics["loss_video_flow"], metrics["video loss"])
        assert torch.equal(arch_metrics["loss_action_flow"], metrics["action loss"])
        mismatched = [name for name, ours, theirs in _grad_pairs(upstream, arch) if not torch.equal(ours, theirs)]
        assert not mismatched, f"seed {seed}: gradients differ for {mismatched}"


def test_compiled_flex_kernel_agrees_to_rounding(monkeypatch, tmp_path):
    from loongforge.models.embodied.composable.streams.kernels import block64_flex

    upstream, arch = _build_pair(monkeypatch, tmp_path, noisy_cond_prob=0.5, eager_flex=False)
    assert arch.core.engine._compiled_flex is block64_flex
    batch = _batch()
    for seed in range(2):
        loss, _, host, device = _step(upstream, batch, seed)
        arch_loss, _, arch_host, arch_device = _step(arch, batch, seed)
        assert torch.equal(arch_host, host) and torch.equal(arch_device, device)
        torch.testing.assert_close(arch_loss, loss, rtol=1e-3, atol=0)
        for name, ours, theirs in _grad_pairs(upstream, arch):
            error = (ours.float() - theirs.float()).norm()
            assert error <= 2e-2 * theirs.float().norm() + 1e-6, f"seed {seed}: {name} relative error too large"
