# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Strict checkpoint, layer, mask and training-gradient parity with repository Pi05."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F
from torch.nn.attention.flex_attention import create_block_mask

from loongforge.data.embodied.pi05.transforms.pi05_collator import Pi05PreparedBatch
from loongforge.models.embodied.composable.diffusion.runtime import DiffusionDraw
from loongforge.models.embodied.composable.factory.pi05 import Pi05ArchConfig, Pi05ArchModel, pi05_to_arch
from loongforge.models.embodied.composable.factory.pi05.preprocess import Pi05BatchSource
from loongforge.models.embodied.composable.factory.stream_core import StreamCore
from loongforge.models.embodied.composable.streams.engine import JointAttentionEngine, restrict_to_streams
from loongforge.models.embodied.composable.visibility.mask import AttentionPlan
from loongforge.models.embodied.pi05 import modeling_pi05 as legacy


def tiny_config(backend: str = "dense") -> Pi05ArchConfig:
    """Shrink both reference networks while retaining their distinct widths and eight query heads."""
    return Pi05ArchConfig(
        dtype="float32", action_dim=3, max_token_len=5, num_images=2,
        geometry={"action_dim": 7, "action_horizon": 4},
        attention_backend=backend,
        streams={
            "vlm": {
                "residual_width": 32, "ffn_width": 64, "num_layers": 2,
                "num_heads": 8, "num_kv_heads": 1, "head_dim": 4, "vocab_size": 64,
                "vision_hidden_size": 16, "vision_intermediate_size": 32, "vision_layers": 2,
                "vision_heads": 2, "vision_patch_size": 4, "vision_image_size": 8,
            },
            "action": {
                "residual_width": 16, "ffn_width": 32, "num_layers": 2,
                "num_heads": 8, "num_kv_heads": 1, "head_dim": 4,
            },
        },
    )


def prepared_batch(*, padding: bool = True, rectangular: bool = False) -> Pi05PreparedBatch:
    torch.manual_seed(19)
    return Pi05PreparedBatch(
        images_list=[torch.rand(2, 3, 6 if rectangular else 8, 8), torch.rand(2, 3, 8, 8)],
        img_masks=[torch.tensor([True, True]), torch.tensor([True, not padding])],
        input_ids=torch.randint(0, 64, (2, 5)),
        attention_mask=torch.tensor([[True] * 5, [True, True, not padding, not padding, not padding]]),
        actions=torch.randn(2, 4, 7),
    )


@pytest.fixture
def reference(monkeypatch):
    """Use the actual repository legacy forward; only construction sizes and compile wrapping change."""
    if not legacy._transformers_available:
        pytest.skip("Repository Pi05 requires the installed LeRobot PiGemma implementation")
    paligemma_cls = legacy.PaliGemmaForConditionalGenerationWithPiGemma
    expert_cls = legacy.PiGemmaForCausalLM

    def small_paligemma(config):
        config.text_config.vocab_size = 64
        config.vision_config.hidden_size = 16
        config.vision_config.intermediate_size = 32
        config.vision_config.num_hidden_layers = 2
        config.vision_config.num_attention_heads = 2
        config.vision_config.patch_size = 4
        config.vision_config.projection_dim = 32
        config.image_token_index = 63
        return paligemma_cls(config)

    def small_expert(config):
        config.vocab_size = 64
        return expert_cls(config)

    def small_config(variant):
        width = 32 if variant == "gemma_2b" else 16
        return legacy._GemmaConfig(width=width, depth=2, mlp_dim=2 * width,
                                   num_heads=8, num_kv_heads=1, head_dim=4)

    monkeypatch.setattr(legacy, "PaliGemmaForConditionalGenerationWithPiGemma", small_paligemma)
    monkeypatch.setattr(legacy, "PiGemmaForCausalLM", small_expert)
    monkeypatch.setattr(legacy, "_get_gemma_config", small_config)
    monkeypatch.setattr(legacy, "_FLEX_BLOCK_MASK_FN", create_block_mask)
    precision = torch.get_float32_matmul_precision()
    torch.manual_seed(7)
    model = legacy.PI05Pytorch(legacy._PI05InternalConfig(
        dtype="float32", chunk_size=4, n_action_steps=4,
        max_action_dim=7, image_resolution=(8, 8),
    ))
    # Nonzero adaptive weights ensure the expert actually exercises its full residual paths.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".dense.weight" in name:
                param.normal_(std=0.02)
    try:
        yield model
    finally:
        torch.set_float32_matmul_precision(precision)


def matched_model(reference, backend="dense"):
    cfg = tiny_config(backend)
    model = Pi05ArchModel.from_pretrained(cfg)
    result = model.core.load_state_dict(pi05_to_arch(reference.state_dict(), target_spec=model.spec), strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    return model


def test_strict_checkpoint_transfer_and_policy_aliases(reference, tmp_path):
    model = matched_model(reference)
    state = reference.state_dict()
    payload = {f"model.{key}": value for key, value in state.items()}
    payload.update({f"pi05.{key}": value for key, value in state.items()})
    payload["model.state_proj.weight"] = torch.randn(4, 4)
    mapped = pi05_to_arch(payload, target_spec=model.spec)
    assert set(mapped) == set(model.core.state_dict())
    model.core.load_state_dict(mapped, strict=True)
    torch.save(payload, tmp_path / "legacy.pt")
    model.load_pretrained(str(tmp_path / "legacy.pt"))


def test_transfer_accepts_time_aliases_and_tied_embedding(reference):
    state = dict(reference.state_dict())
    tied = "paligemma_with_expert.paligemma.lm_head.weight"
    embedding = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
    del state[embedding]
    state["action_time_mlp_in.weight"] = state.pop("time_mlp_in.weight")
    state["action_time_mlp_out.bias"] = state.pop("time_mlp_out.bias")
    mapped = pi05_to_arch(state)
    assert torch.equal(mapped["blocks.vlm.embed_tokens.weight"], state[tied])
    with pytest.raises(KeyError, match="match no rule"):
        pi05_to_arch({**state, "unknown.weight": torch.ones(1)})
    with pytest.raises(ValueError, match="conflicting"):
        pi05_to_arch({"model.action_in_proj.weight": torch.ones(1), "pi05.action_in_proj.weight": torch.zeros(1)})
    # The training forward reads token embeddings, never either causal-LM head.
    assert torch.equal(pi05_to_arch({embedding: torch.ones(1), tied: torch.zeros(1)})[
        "blocks.vlm.embed_tokens.weight"], torch.ones(1))


@pytest.mark.parametrize("padding", [False, True])
def test_dense_and_flex_masks_match_legacy_bit_for_bit(padding):
    model = Pi05ArchModel.from_pretrained(tiny_config())
    raw = prepared_batch(padding=padding)
    sample = Pi05BatchSource()(raw, spec=model.spec, device=torch.device("cpu"))
    encoded = model.encode_batch(sample)
    clean = {"vlm": encoded["input_ids"], "action": encoded["actions"]}
    key_valid, queries = model.spec.attention_masks(encoded, model.spec, model.core.layout, clean)
    assert queries == {}
    plan = replace(model.core.plans[0], key_valid=key_valid)
    flags = torch.zeros_like(key_valid)
    flags[:, model.spec.geometry.static_seq_len] = True
    expected = legacy.make_att_2d_masks(key_valid, flags)
    assert torch.equal(plan.dense_bool()[:, 0], expected)
    flex = plan.materialize("flex", block_size=128)
    b = torch.arange(2)[:, None, None]
    q = torch.arange(plan.total)[None, :, None]
    k = torch.arange(plan.total)[None, None, :]
    assert torch.equal(flex.mask_mod(b, torch.zeros_like(b), q, k), expected)
    _, subplan = restrict_to_streams(model.core.layout, plan, ("vlm",))
    assert subplan.symmetric_padding
    assert torch.equal(subplan.dense_bool()[:, 0], expected[:, :13, :13])


@pytest.mark.parametrize("padding", [False, True])
def test_each_layer_head_and_backward_match_legacy(reference, monkeypatch, padding):
    """CPU uses one shared attention primitive so non-kernel layer numerics must be bit exact."""
    def attention(q, k, v, mask, scaling, kernel_options=None):
        b = torch.arange(q.shape[0])[:, None, None]
        qi = torch.arange(q.shape[2])[None, :, None]
        ki = torch.arange(k.shape[2])[None, None, :]
        dense = mask.mask_mod(b, torch.zeros_like(b), qi, ki)[:, None]
        return F.scaled_dot_product_attention(q, k, v, attn_mask=dense,
                                              scale=scaling, enable_gqa=True).transpose(1, 2).contiguous()

    monkeypatch.setattr(legacy, "_joint_attention_flex", attention)
    model = matched_model(reference)
    raw = prepared_batch(padding=padding)
    adapted = model.batch_source(raw, spec=model.spec, device=torch.device("cpu"))
    encoded = model.encode_batch(adapted)
    time = torch.tensor([0.001, 0.73])
    noise = torch.linspace(-1.0, 1.0, raw.actions.numel()).reshape_as(raw.actions)
    draw = DiffusionDraw(noise={"action": noise}, sigma={"action": time}, model_timesteps={"action": time})
    monkeypatch.setattr(model.core, "draw", lambda batch: draw)
    captured = {}
    original_layer = reference.paligemma_with_expert._layer_fn

    def capture_layer(layer_id, *args, **kwargs):
        out = original_layer(layer_id, *args, **kwargs)
        captured[layer_id] = [value.detach().clone() for value in out]
        return out

    reference.paligemma_with_expert._layer_fn = capture_layer
    original_post = model.core.blocks["vlm"].post_attn
    got_layers = {}

    def capture_post(state, out, *, local_layer_id):
        result = original_post(state, out, local_layer_id=local_layer_id)
        got_layers[("vlm", local_layer_id)] = result.hidden.detach().clone()
        return result

    monkeypatch.setattr(model.core.blocks["vlm"], "post_attn", capture_post)
    action_post = model.core.blocks["action"].post_attn

    def capture_action(state, out, *, local_layer_id):
        result = action_post(state, out, local_layer_id=local_layer_id)
        got_layers[("action", local_layer_id)] = result.hidden.detach().clone()
        return result

    monkeypatch.setattr(model.core.blocks["action"], "post_attn", capture_action)
    legacy_images = [image * 2.0 - 1.0 for image in raw.images_list]
    predictions = {}
    hook = reference.action_out_proj.register_forward_hook(lambda module, args, out: predictions.update(legacy=out))
    head_hook = model.core.heads["action_flow"].register_forward_hook(
        lambda module, args, out: predictions.update(composable=out))
    errors = reference(legacy_images, raw.img_masks, raw.input_ids, raw.attention_mask, raw.actions,
                       noise=noise, time=time)
    loss, metrics = model(raw, iteration=3)
    hook.remove()
    head_hook.remove()
    for layer_id, outputs in captured.items():
        for name, expected in zip(("vlm", "action"), outputs, strict=True):
            torch.testing.assert_close(got_layers[(name, layer_id)], expected, rtol=0, atol=0)
    torch.testing.assert_close(predictions["composable"], predictions["legacy"], rtol=0, atol=0)
    expected_loss = errors[:, :, :3].mean()
    torch.testing.assert_close(loss, expected_loss, rtol=1e-7, atol=1e-7)
    assert metrics["action_loss"] == metrics["loss_action"]
    expected_loss.backward()
    loss.backward()
    legacy_grads = {name: param.grad for name, param in reference.named_parameters() if param.grad is not None}
    mapped_grads = pi05_to_arch(legacy_grads)
    for name, expected in mapped_grads.items():
        torch.testing.assert_close(model.core.get_parameter(name).grad, expected, rtol=2e-5, atol=2e-6)
    assert encoded["input_ids"].dtype == torch.long


def test_batch_normalization_matches_legacy_resize():
    cfg = tiny_config()
    spec = cfg.build_spec()
    raw = prepared_batch(rectangular=True)
    sample = Pi05BatchSource()(raw, spec=spec, device=torch.device("cpu"))
    expected = legacy.resize_with_pad_torch(raw.images_list[0].permute(0, 2, 3, 1), 8, 8)
    expected = (expected * 2.0 - 1.0).permute(0, 3, 1, 2)
    assert torch.equal(sample["images"][0], expected)
    assert torch.equal(sample["prefix_length"], sample["prefix_pad"].sum(1))
    with pytest.raises(ValueError, match="prefix"):
        Pi05BatchSource()(replace(raw, img_masks=[]), spec=spec, device=torch.device("cpu"))

    with pytest.raises(ValueError, match="prefix masks"):
        Pi05BatchSource()(replace(raw, attention_mask=raw.attention_mask[:, :-1]),
                          spec=spec, device=torch.device("cpu"))


def test_padding_default_preserves_key_only_attention():
    structural = torch.ones(3, 3, dtype=torch.bool)
    valid = torch.tensor([[True, False, True]])
    plan = AttentionPlan(structural, valid)
    assert torch.equal(plan.dense_bool()[0, 0, 1], valid[0])
    symmetric = replace(plan, symmetric_padding=True)
    assert not symmetric.dense_bool()[0, 0, 1].any()


def test_timestep_distribution_and_model_input_dtype():
    model = Pi05ArchModel.from_pretrained(replace(tiny_config(), dtype="bfloat16"))
    raw = prepared_batch()
    adapted = model.batch_source(raw, spec=model.spec, device=torch.device("cpu"))
    encoded = model.encode_batch(adapted)
    assert encoded["actions"].dtype == torch.float32
    draw = model.core.draw(encoded)
    assert draw.noise["action"].dtype == torch.float32
    assert draw.sigma["action"].min() >= 0.001
    assert draw.sigma["action"].max() <= 1.0
    assert draw.model_timesteps["action"].dtype == torch.float32
    assert model.core.blocks["vlm"].spec.needs_timestep is False
    assert isinstance(model.core, StreamCore)
    assert isinstance(model.core.engine, JointAttentionEngine)



@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_native_flex_forward_matches_reference(reference, monkeypatch, dtype):
    """Execute both unmodified FlexAttention paths, including padded query rows."""
    if dtype == "bfloat16":
        reference.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    cfg = replace(tiny_config("flex"), dtype=dtype)
    model = Pi05ArchModel.from_pretrained(cfg)
    model.core.load_state_dict(pi05_to_arch(reference.state_dict()), strict=True)
    raw = prepared_batch()
    time = torch.tensor([0.001, 0.73])
    noise = torch.linspace(-1.0, 1.0, raw.actions.numel()).reshape_as(raw.actions)
    draw = DiffusionDraw(noise={"action": noise}, sigma={"action": time}, model_timesteps={"action": time})
    monkeypatch.setattr(model.core, "draw", lambda batch: draw)
    expected = reference([image * 2.0 - 1.0 for image in raw.images_list], raw.img_masks, raw.input_ids,
                         raw.attention_mask, raw.actions, noise=noise, time=time)[:, :, :3].mean()
    loss, _ = model(raw)
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    loss.backward()
    assert model.core.blocks["vlm"].vision_tower.vision_model.embeddings.patch_embedding.weight.grad is not None
    assert model.core.blocks["action"].time_mlp_in.weight.grad is not None
    if dtype == "bfloat16":
        tower = model.core.blocks["vlm"].vision_tower
        assert tower.vision_model.embeddings.patch_embedding.weight.dtype == torch.float32
        assert model.core.blocks["action"].blocks[0].input_layernorm.dense.weight.dtype == torch.float32
        assert model.core.blocks["action"].blocks[0].self_attn.q_proj.weight.dtype == torch.bfloat16
        assert model.core.heads["action_flow"].head.weight.dtype == torch.float32


def test_pinned_trainable_modules_preserve_values_and_registration():
    cfg = tiny_config()
    model = Pi05ArchModel.from_pretrained(cfg)
    name = "core.blocks.action.action_in_proj.weight"
    before = model.get_parameter(name).detach().clone()
    names = tuple(model.state_dict())
    model.bfloat16()
    assert torch.equal(model.get_parameter(name), before)
    assert model.get_parameter(name).requires_grad
    assert tuple(model.state_dict()) == names
    assert model.core.blocks["action"].blocks[0].self_attn.q_proj.weight.dtype == torch.bfloat16
    model.float()
    assert torch.equal(model.get_parameter(name), before)



def test_single_safetensors_checkpoint_directory(reference, tmp_path):
    from safetensors.torch import save_file

    model = matched_model(reference)
    save_file({key: value.clone() for key, value in reference.state_dict().items()}, tmp_path / "model.safetensors")
    model.load_pretrained(str(tmp_path))
    expected = pi05_to_arch(reference.state_dict())
    for key, value in model.core.state_dict().items():
        assert torch.equal(value, expected[key])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for native GPU parity")
def test_cuda_native_flex_layers_head_and_backward(reference, monkeypatch):
    """Compare native GPU paths with TF32 disabled, on tiny same-weight networks."""
    device = torch.device("cuda")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    model = matched_model(reference, "flex").to(device)
    reference = reference.to(device)
    raw = prepared_batch().to(device)
    time = torch.tensor([0.001, 0.73], device=device)
    noise = torch.linspace(-1.0, 1.0, raw.actions.numel(), device=device).reshape_as(raw.actions)
    draw = DiffusionDraw(noise={"action": noise}, sigma={"action": time}, model_timesteps={"action": time})
    monkeypatch.setattr(model.core, "draw", lambda batch: draw)
    wanted, got = {}, {}
    legacy_layer = reference.paligemma_with_expert._layer_fn

    def reference_layer(layer_id, *args, **kwargs):
        out = legacy_layer(layer_id, *args, **kwargs)
        for name, tensor in zip(("vlm", "action"), out, strict=True):
            wanted[(name, layer_id)] = tensor.detach().clone()
        return out

    reference.paligemma_with_expert._layer_fn = reference_layer
    for name in ("vlm", "action"):
        module = model.core.blocks[name]
        post = module.post_attn

        def capture(state, output, *, local_layer_id, name=name, post=post):
            result = post(state, output, local_layer_id=local_layer_id)
            got[(name, local_layer_id)] = result.hidden.detach().clone()
            return result

        monkeypatch.setattr(module, "post_attn", capture)
    predictions = {}
    hook = reference.action_out_proj.register_forward_hook(
        lambda module, args, out: predictions.update(legacy=out))
    head_hook = model.core.heads["action_flow"].register_forward_hook(
        lambda module, args, out: predictions.update(composable=out))
    expected = reference([image * 2.0 - 1.0 for image in raw.images_list], raw.img_masks, raw.input_ids,
                         raw.attention_mask, raw.actions, noise=noise, time=time)[:, :, :3].mean()
    loss, _ = model(raw)
    hook.remove()
    head_hook.remove()
    for key, value in wanted.items():
        torch.testing.assert_close(got[key], value, rtol=0, atol=1e-5)
    torch.testing.assert_close(predictions["composable"], predictions["legacy"], rtol=0, atol=1e-5)
    torch.testing.assert_close(loss, expected, rtol=0, atol=1e-5)
    loss.backward()
    expected.backward()
    gradients = pi05_to_arch({
        key: param.grad for key, param in reference.named_parameters() if param.grad is not None
    })
    for key, value in gradients.items():
        torch.testing.assert_close(model.core.get_parameter(key).grad, value, rtol=0, atol=1e-5)
