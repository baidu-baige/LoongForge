# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``arch_lingbot_va`` against the LingBot-VA reference in ``model/lingbot_va``.

Three layers of evidence:

1. **Registration and configuration**: the arch keys resolve, the legacy
   ``lingbot_va`` key still builds the reference, and both YAML entries
   build a spec.
2. **Visibility**: for every chunk size and a range of windows the arch plan
   equals the reference ``FlexAttnFunc`` mask cell for cell.
3. **Numerical parity**: one set of random weights, moved across by
   ``lingbot_va_to_arch``, and one set of draws (noise, per-frame timesteps,
   context noise, chunk and window) injected into both. In float32 with TF32
   off the predictions, both losses and the gradients agree to rounding.

The reference runs on the GPU only (FlexAttention, TransformerEngine RMSNorm,
Triton RoPE), so layers 2 and 3 skip without CUDA. A real checkpoint is
checked for key and shape coverage when ``LINGBOT_VA_CHECKPOINT`` names one.
"""

from __future__ import annotations

import os

import pytest
import torch

from loongforge.embodied.model.arch.builder import DiffusionDraw
from loongforge.embodied.model.arch.diffusion.timesteps import shifted_grid
from loongforge.embodied.model.arch.factory import (LINGBOT_VA_RENAME_RULES, LingbotVaConfig, LingbotVaModel,
                                                    lingbot_va_to_arch)
from loongforge.embodied.model.arch.factory.base import remap_state_dict
from loongforge.embodied.model.arch.factory.lingbot_va import LINGBOT_VA_DROP
from loongforge.embodied.model.registry import MODEL_REGISTRY, build_model
from loongforge.embodied.train.config_map import get_model_schema

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="the LingBot-VA reference runs on CUDA only")

C, H, W, A, T, TXT, HID, HEADS, LAYERS, FRAMES = 4, 4, 6, 6, 2, 16, 256, 2, 2, 5


def _config(**overrides) -> LingbotVaConfig:
    fields = dict(dtype="float32", hidden_size=HID, num_heads=HEADS, ffn_width=128, num_layers=LAYERS,
                  text_dim=TXT, latent_channels=C, action_dim=A, compiled_flex=False, attention_backend="dense",
                  geometry={"frame_height": H, "frame_width": W, "action_video_freq_ratio": T})
    return LingbotVaConfig(**{**fields, **overrides})


# ---- registration ----


@pytest.mark.parametrize("model_name", ["arch_lingbot_va_robotwin", "arch_lingbot_va_libero"])
def test_both_arch_entries_build_a_spec_next_to_the_legacy_ones(model_name):
    schema = get_model_schema(model_name)
    assert schema.model_config_cls is LingbotVaConfig
    assert get_model_schema(model_name.removeprefix("arch_")).model_config_cls is not LingbotVaConfig
    spec = LingbotVaConfig().build_spec()
    assert spec.model_type == "arch_lingbot_va" and spec.geometry.dynamic_frames
    assert spec.attention_groups[0].trunk is not None


def test_the_arch_key_and_the_legacy_key_build_different_models():
    build_model(_config())        # populates the registry
    assert MODEL_REGISTRY["arch_lingbot_va"] is LingbotVaModel
    assert MODEL_REGISTRY["lingbot_va"] is not LingbotVaModel


def test_the_action_horizon_is_derived_from_the_frame_ratio():
    spec = _config(geometry={"frame_height": H, "frame_width": W, "num_frames": 3,
                             "action_video_freq_ratio": 16}).build_spec()
    assert spec.geometry.action_horizon == 48
    with pytest.raises(ValueError, match="action_horizon follows the frame count"):
        _config(geometry={"action_horizon": 8}).build_spec()


def test_the_rename_table_covers_a_real_checkpoint():
    """Key and shape coverage of a released checkpoint, without loading tensors."""
    path = os.environ.get("LINGBOT_VA_CHECKPOINT")
    if not path:
        pytest.skip("set LINGBOT_VA_CHECKPOINT to a LingBot-VA model directory")
    import json
    from pathlib import Path

    from safetensors import safe_open

    directory = Path(path) / "transformer"
    index = json.loads(next(directory.glob("*.index.json")).read_text())["weight_map"]
    shapes = {}
    for shard in sorted(set(index.values())):
        with safe_open(str(directory / shard), framework="pt") as handle:
            shapes.update({key: tuple(handle.get_slice(key).get_shape()) for key in handle.keys()})
    mapped = remap_state_dict(shapes, LINGBOT_VA_RENAME_RULES, drop=LINGBOT_VA_DROP)
    with torch.device("meta"):
        core = LingbotVaModel.build_core(LingbotVaConfig().build_spec())
    want = {key: tuple(value.shape) for key, value in core.state_dict().items()}
    assert mapped == want


# ---- the reference ----


@pytest.fixture(scope="module")
def reference():
    pytest.importorskip("transformer_engine.pytorch", reason="the reference uses TransformerEngine RMSNorm")
    from loongforge.embodied.model.lingbot_va import modeling_lingbot_va

    return modeling_lingbot_va


@pytest.fixture
def no_tf32():
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


@_CUDA
@pytest.mark.parametrize("chunk", [1, 2, 3, 4])
def test_the_visibility_matrix_is_the_reference_one(reference, chunk):
    from loongforge.embodied.model.lingbot_va.modules.wan_model import FlexAttnFunc

    device = torch.device("cuda")
    model = LingbotVaModel.from_pretrained(_config())
    latents = torch.zeros(1, C, FRAMES, H, W)
    layout = model.core.layout_of({"latents": latents})
    total = layout.total
    for window in (4, 5, 9, 64):
        plan = model.core._plan_for(0, model.spec.attention_groups[0], layout, (chunk, window), device)
        padded = (-total) % 128
        FlexAttnFunc.init_mask((1, C, FRAMES, H, W), (1, A, FRAMES, T, 1), padded, chunk, window,
                               (1, 2, 2), device)
        rows = torch.arange(total, device=device)
        zero = torch.zeros((), dtype=torch.long, device=device)
        legacy = FlexAttnFunc.attention_mask.mask_mod(zero, zero, rows[:, None], rows[None, :])
        assert torch.equal(plan.structural, legacy), (chunk, window)


def _legacy_segment(reference, x, scheduler, ids, noise, action_mode, *, mask=None, cond_ids=None, cond_noise=None):
    """The reference's ``_add_noise`` with its draws passed in."""
    from loongforge.embodied.model.lingbot_va.modules.flow_match import get_mesh_id

    ids = ids.to(x.device)
    timesteps = scheduler.timesteps_from_ids(ids)
    noisy, targets = reference._noise_and_target(x, noise, scheduler.sigma_from_ids(x, ids, t_dim=2))
    frames, height, width = x.shape[2:]
    patch = (1, 1, 1) if action_mode else (1, 2, 2)
    grid = get_mesh_id(frames, height // patch[1], width // patch[2], token_type=int(action_mode),
                       action=action_mode).to(x.device)[None]
    latent, cond_t = x, torch.zeros_like(timesteps)
    if cond_ids is not None:
        cond_ids = cond_ids.to(x.device)
        cond_t = scheduler.timesteps_from_ids(cond_ids)
        latent = scheduler.add_noise_from_ids(x, cond_noise, cond_ids, t_dim=2)
    if mask is not None:
        noisy, targets, latent = reference._apply_action_mask(noisy, targets, latent, mask.to(x.dtype))
    return {"timesteps": timesteps[None], "timestep_ids": ids[None], "noisy_latents": noisy, "targets": targets,
            "latent": latent, "cond_timesteps": cond_t[None], "grid_id": grid}


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


@_CUDA
@pytest.mark.parametrize("backend", ["dense", "flex"])
def test_float32_predictions_losses_and_gradients_match_the_reference(reference, no_tf32, backend):
    device = torch.device("cuda")
    torch.manual_seed(0)
    legacy = reference.LingBotVAEmbodiedModel(dict(
        latent_patch_size=(1, 2, 2), num_attention_heads=HEADS, hidden_size=HID, latent_in_channels=C,
        latent_out_channels=C, action_dim=A, text_dim=TXT, ffn_hidden_size=128, num_layers=LAYERS,
        lingbot_va_use_flex_attention=True)).to(device)
    with torch.no_grad():
        for parameter in legacy.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.02)
    arch = LingbotVaModel.from_pretrained(_config(attention_backend=backend)).to(device)
    state = {key: value for key, value in legacy.model.state_dict().items() if not key.endswith("_extra_state")}
    # The in-memory reference has no Conv3d patch_embedding; only the unused text copy is dropped.
    arch.core.load_state_dict(lingbot_va_to_arch(state, drop=("condition_embedder_action.text_embedder.",)),
                              strict=True)

    generator = torch.Generator().manual_seed(1)
    rand = lambda *shape: torch.randn(*shape, generator=generator).to(device)
    latents, text = rand(1, C, FRAMES, H, W), rand(1, 7, TXT)
    mask = (torch.rand(1, A, FRAMES, T, 1, generator=generator) > 0.3).to(device)
    actions = rand(1, A, FRAMES, T, 1) * mask
    ids = {name: torch.randint(low, 1000, (FRAMES,), generator=generator)
           for name, low in (("video", 0), ("action", 0), ("context", 500))}
    video_noise, context_noise, action_noise = rand(*latents.shape), rand(*latents.shape), rand(*actions.shape)
    chunk, window = 2, 4

    latent_dict = _legacy_segment(reference, latents, legacy.latent_scheduler, ids["video"], video_noise, False,
                                  cond_ids=ids["context"], cond_noise=context_noise)
    action_dict = _legacy_segment(reference, actions, legacy.action_scheduler, ids["action"], action_noise, True,
                                  mask=mask)
    latent_dict["text_emb"] = action_dict["text_emb"] = text
    action_dict["actions_mask"] = mask
    inputs = {"latent_dict": latent_dict, "action_dict": action_dict, "chunk_size": chunk, "window_size": window}
    legacy_pred = legacy.model(inputs)
    legacy_loss, legacy_metrics = legacy._loss(inputs, legacy_pred)
    legacy_loss.backward()

    token_major = lambda x: x.squeeze(-1).permute(0, 2, 3, 1).flatten(1, 2)
    sigma = {name: shifted_grid(shift, 1000)[ids[name]].to(device)[None]
             for name, shift in (("video", 5.0), ("action", 1.0), ("context", 5.0))}
    draw = DiffusionDraw(
        noise={"video": video_noise, "action": token_major(action_noise)},
        sigma={"video": sigma["video"], "action": sigma["action"]},
        model_timesteps={"video": sigma["video"] * 1000.0, "action": sigma["action"] * 1000.0},
        context_noise={"video": context_noise}, context_sigma={"video": sigma["context"]},
        context_timesteps={"video": sigma["context"] * 1000.0, "action": torch.zeros_like(sigma["action"])},
        visibility_key=(chunk, window))
    arch.core.draw = lambda batch: draw
    outputs = {}
    arch.core.register_step_hook(lambda m, event, value: outputs.update(value) if event == "outputs" else None)
    loss, metrics = arch({"latents": latents, "actions": actions, "actions_mask": mask, "text_emb": text},
                         iteration=0)
    loss.backward()

    assert _relative(outputs["video_flow"], legacy_pred[0]) < 1e-5
    assert _relative(outputs["action_flow"], legacy_pred[1]) < 1e-5
    assert float(metrics["loss_video_flow"]) == pytest.approx(float(legacy_metrics["video loss"]), rel=1e-5)
    assert float(metrics["loss_action_flow"]) == pytest.approx(float(legacy_metrics["action loss"]), rel=1e-5)
    legacy_params = dict(legacy.model.named_parameters())
    arch_params = dict(arch.core.named_parameters())
    for source, target in (("blocks.0.attn1.to_q.weight", "trunks.0.blocks.0.self_attn.q.weight"),
                           ("blocks.1.ffn.net.2.weight", "trunks.0.blocks.1.ffn.2.weight"),
                           ("patch_embedding_mlp.weight", "blocks.video.patch_embedding.weight"),
                           ("action_embedder.weight", "blocks.action.action_encoder.weight"),
                           ("condition_embedder_action.time_proj.weight", "blocks.action.time_projection.1.weight"),
                           ("condition_embedder.text_embedder.linear_1.weight",
                            "trunks.0.context_embedding.text.0.weight"),
                           ("scale_shift_table", "trunks.0.output_modulation"),
                           ("proj_out.weight", "heads.video_flow.head.weight")):
        assert _relative(arch_params[target].grad, legacy_params[source].grad) < 1e-5, target
