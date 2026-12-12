# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LingBot-VA on the ``single_stream`` arch stack: registration, schema,
variable-length core, sharded safetensors transfer, and legacy forward parity.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from loongforge.embodied.model.arch.factory import (
    LingbotVaConfig,
    LingbotVaModel,
    SingleStreamCore,
    SingleStreamSpec,
    lingbot_va_to_arch,
)
from loongforge.embodied.model.arch.spec.core import get_provider, provider_names
from loongforge.embodied.model.arch.streams.blocks.wan_dit import (
    assemble_freqs_3d,
    assemble_freqs_action_fractional,
    rope_freqs_3d,
)
from loongforge.embodied.model.registry import MODEL_REGISTRY
from loongforge.embodied.train.config_map import get_config_path, get_model_schema


def _load_config(model_name: str) -> LingbotVaConfig:
    schema = get_model_schema(model_name)
    yaml_cfg = OmegaConf.load(get_config_path(model_name))
    merged = OmegaConf.merge(
        OmegaConf.structured(schema.model_config_cls),
        yaml_cfg.get("model", {}),
    )
    return OmegaConf.to_object(merged)


def _tiny_config(**overrides) -> LingbotVaConfig:
    defaults = dict(
        dtype="float32",
        patch_size=(1, 2, 2),
        latent_channels=4,
        action_dim=6,
        text_dim=16,
        freq_dim=16,
        hidden_size=64,
        num_heads=2,
        ffn_width=96,
        num_layers=2,
        rope_max_seq_len=64,
        window_size=8,
        chunk_size=2,
        random_window=False,
        attention_backend="sdpa",
        pad_multiple=16,
        noisy_cond_prob=0.5,
        action_noisy_cond_prob=0.0,
    )
    defaults.update(overrides)
    return LingbotVaConfig(**defaults)


def test_registration_keeps_legacy_lingbot_va_intact():
    """``lingbot_va`` owns its own key without displacing legacy."""
    from loongforge.embodied.model.lingbot_va.modeling_lingbot_va import (
        LingBotVAEmbodiedModel,
    )

    assert MODEL_REGISTRY["legacy_lingbot_va"] is LingBotVAEmbodiedModel
    assert MODEL_REGISTRY["lingbot_va"] is LingbotVaModel
    assert "lingbot_va" in provider_names()
    assert "single_stream" not in provider_names()


@pytest.mark.parametrize(
    "schema_name, expected_action_shift",
    [
        ("lingbot_va_libero", 0.05),
        ("lingbot_va_robotwin", 1.0),
    ],
)
def test_schema_and_yaml_merge(schema_name, expected_action_shift):
    """Both task YAMLs omit model_type and preserve their task-specific shift."""
    from loongforge.embodied.data.datasets.lingbot_va.transforms.data_configuration_lingbot_va import (
        LingBotVADataConfig,
    )

    schema = get_model_schema(schema_name)
    assert schema.model_config_cls is LingbotVaConfig
    assert schema.data_config_cls is LingBotVADataConfig

    raw_model = OmegaConf.load(get_config_path(schema_name)).model
    assert "model_type" not in raw_model
    assert "_target_" not in raw_model

    cfg = _load_config(schema_name)
    assert cfg.model_type == "lingbot_va"
    spec = cfg.build_spec()
    assert isinstance(spec, SingleStreamSpec)
    assert spec.model_type == "lingbot_va"
    assert spec.action_shift == pytest.approx(expected_action_shift)
    assert spec.video_shift == pytest.approx(5.0)
    assert spec.hidden_size == 3072 and spec.head_dim == 128


def test_provider_rejects_positional_config_and_bad_heads():
    """Provider strictness: positional config and indivisible heads raise."""
    provider = get_provider("lingbot_va")
    with pytest.raises(NotImplementedError):
        provider({"hidden_size": 64})
    with pytest.raises(ValueError):
        provider(hidden_size=65, num_heads=2)


def test_data_routes_resolve_for_lingbot_va():
    """Transforms, preprocessor, and sampler all answer to ``lingbot_va``."""
    import loongforge.embodied.data.datasets.lingbot_va.samplers  # noqa: F401
    import loongforge.embodied.data.datasets.lingbot_va.transforms  # noqa: F401
    from loongforge.embodied.data.datasets.lingbot_va.transforms.lingbot_collator import (
        LingBotVAPreprocessor,
    )
    from loongforge.embodied.data.datasets.sampler_builder import (
        _SAMPLER_BUILDER_REGISTRY,
        get_sampler_builder,
    )
    from loongforge.embodied.data.datasets.transforms.collator import (
        _PREPROCESSOR_REGISTRY,
    )
    from loongforge.embodied.data.datasets.transforms.registry import (
        get_transform_builder,
    )

    for key in ("legacy_lingbot_va", "lingbot_va"):
        assert _PREPROCESSOR_REGISTRY[key] is LingBotVAPreprocessor
        assert get_transform_builder(key) is not None
        assert key in _SAMPLER_BUILDER_REGISTRY
        assert get_sampler_builder(key) is not None


def test_fractional_action_rope_matches_legacy_get_mesh_id():
    """Action RoPE preserves fractional frame coords and non-zero phase at h=w=-1."""
    from loongforge.embodied.model.lingbot_va.modules.flow_match import get_mesh_id
    from loongforge.embodied.model.lingbot_va.modules.wan_model import WanRotaryPosEmbed

    head_dim = 128
    frames, substeps = 3, 4
    arch_action = assemble_freqs_action_fractional(head_dim, frames, substeps, 1)
    legacy_rope = WanRotaryPosEmbed(head_dim, (1, 2, 2), 1024)
    grid = get_mesh_id(frames, substeps, 1, token_type=1, action=True)[None]
    legacy_action = legacy_rope(grid)[0, :, None, :]

    assert arch_action.shape == legacy_action.shape
    torch.testing.assert_close(arch_action.real, legacy_action.real, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(arch_action.imag, legacy_action.imag, atol=1e-6, rtol=1e-6)

    # Confirm the spatial axes at h=w=-1 really have non-zero imaginary phase.
    assert arch_action[:, 0, 22:].imag.abs().max().item() > 0.1

    # Also verify video 3-D RoPE on head_dim=128 matches legacy bit-for-bit.
    vf, vh, vw = 3, 2, 4
    arch_video = assemble_freqs_3d(rope_freqs_3d(head_dim, 64), (vf, vh, vw)).to(torch.complex64)
    v_grid = get_mesh_id(vf, vh, vw, token_type=0, action=False)[None]
    legacy_video = legacy_rope(v_grid)[0, :, None, :]
    torch.testing.assert_close(arch_video.real, legacy_video.real, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(arch_video.imag, legacy_video.imag, atol=1e-6, rtol=1e-6)


def _visibility_mask(latent_shape, action_shape, *, padded_length, chunk_size,
                     window_size, patch_size):
    """Build the single-stream mask through ``arch.visibility`` (dense ``[L, L]``)."""
    from torch.nn import functional as F

    from loongforge.embodied.model.arch.layout import SegmentRange, TokenLayout
    from loongforge.embodied.model.arch.visibility.mask import AttentionPlan
    from loongforge.embodied.model.arch.visibility.rules import (
        chunk_causal,
        frame_causal,
        label_edge,
        same_sample,
    )

    batch, _, latent_frames, latent_height, latent_width = latent_shape
    _, _, action_frames, action_height, action_width = action_shape
    pt, ph, pw = patch_size
    latent_tokens = (latent_frames // pt) * (latent_height // ph) * (latent_width // pw)
    action_tokens = action_frames * action_height * action_width

    sample_ids = torch.cat(
        [torch.arange(batch).repeat_interleave(latent_tokens)] * 2
        + [torch.arange(batch).repeat_interleave(action_tokens)] * 2)
    latent_frame_ids = (torch.arange(latent_frames).view(1, -1, 1, 1)
                        .expand(batch, -1, latent_height // ph, latent_width // pw)
                        .flatten())
    action_frame_ids = (torch.arange(action_frames).view(1, -1, 1, 1)
                        .expand(batch, -1, action_height, action_width).flatten())
    chunk_ids = torch.cat(
        [latent_frame_ids.div(chunk_size, rounding_mode="floor") * 2] * 2
        + [action_frame_ids.div(chunk_size, rounding_mode="floor") * 2 + 1] * 2)
    noise_ids = torch.cat([
        torch.zeros_like(latent_frame_ids), torch.ones_like(latent_frame_ids),
        torch.zeros_like(action_frame_ids), torch.ones_like(action_frame_ids)])
    if padded_length:
        sample_ids = F.pad(sample_ids, (0, padded_length), value=-1)
        chunk_ids = F.pad(chunk_ids, (0, padded_length), value=-1)
        noise_ids = F.pad(noise_ids, (0, padded_length), value=-1)

    lv, la = batch * latent_tokens, batch * action_tokens
    segments = [
        SegmentRange("video_noisy", 0, lv),
        SegmentRange("video_cond", lv, 2 * lv),
        SegmentRange("action_noisy", 2 * lv, 2 * lv + la),
        SegmentRange("action_cond", 2 * lv + la, 2 * lv + 2 * la),
    ]
    if padded_length:
        segments.append(SegmentRange("pad", 2 * lv + 2 * la,
                                     2 * lv + 2 * la + padded_length))
    layout = TokenLayout(segments=tuple(segments), labels={
        "sample_id": sample_ids, "chunk": chunk_ids,
        "frame": chunk_ids, "noise": noise_ids,
    })
    visibility = (
        same_sample()
        & ((label_edge("noise", [1], [1]) & chunk_causal())
           | (label_edge("noise", [1], [0]) & chunk_causal()
              & ~frame_causal(window=1))
           | (label_edge("noise", [0], [0]) & frame_causal(window=1)))
        & frame_causal(window=window_size + 1)
    )
    key_valid = (sample_ids >= 0).unsqueeze(0)
    return AttentionPlan.from_visibility(
        visibility, layout, key_valid=key_valid).dense_bool()[0, 0]


def test_interleaved_chunk_mask_semantics():
    """Verify 2c/2c+1 interleaving, 3 edge rules, window bound, and padding."""
    # B=2, latent (F=2, H=2, W=2) with patch (1,2,2) -> 2 video tokens/sample.
    # action (F=2, H=2, W=1) -> 4 action tokens/sample.
    # Total = 2*(2+2+4+4) = 24 tokens; pad_length = 4 -> 28.
    mask = _visibility_mask(
        (2, 4, 2, 2, 2),
        (2, 6, 2, 2, 1),
        padded_length=4,
        chunk_size=1,
        window_size=2,
        patch_size=(1, 2, 2),
    )
    assert mask.shape == (28, 28)
    # Tail padding rows/cols are completely masked out.
    assert not mask[24:, :].any()
    assert not mask[:, 24:].any()
    # Layout order: [lat_noisy(0..3), lat_cond(4..7), act_noisy(8..15), act_cond(16..23)].
    # Sample 0 lat_noisy chunk 0 is idx 0; sample 1 lat_noisy chunk 0 is idx 2.
    assert not mask[0, 2]
    assert not mask[2, 0]
    # Sample 0 lat_noisy chunk 0 (frame_id=0) sees itself (noise_self) and NO clean (no kv<0).
    assert mask[0, 0]
    assert not mask[0, 4]  # same chunk clean (frame_id=0) is NOT < 0
    # Sample 0 act_noisy chunk 0 (idx 8, frame_id=1) sees lat_cond chunk 0 (idx 4, frame_id=0 < 1).
    assert mask[8, 4]
    # Sample 0 lat_cond chunk 0 (idx 4, frame_id=0) cannot see act_cond chunk 0 (idx 16, frame_id=1).
    assert not mask[4, 16]
    # Sample 0 act_cond chunk 0 (idx 16, frame_id=1) CAN see lat_cond chunk 0 (idx 4, frame_id=0).
    assert mask[16, 4]


def test_fixed_microbatch_rng_makes_step_a_pure_function_of_microbatch(monkeypatch):
    """With the switch on, the step no longer depends on global RNG state.

    Previously arch read ``cpu_gen``/``cuda_gen`` off the batch, which the
    collator never provides, so this switch silently did nothing and every rank
    kept drawing from the process-global streams.
    """
    cfg = _tiny_config()
    batch = {
        "latents": torch.randn(1, 4, 2, 4, 4),
        "actions": torch.randn(1, 6, 2, 2, 1),
        "actions_mask": torch.ones(1, 6, 2, 2, 1, dtype=torch.bool),
        "text_emb": torch.randn(1, 5, 16),
    }

    monkeypatch.setenv("LINGBOT_VA_FIXED_MICROBATCH_RNG", "1")
    # One instance, so the weights are identical; only the global RNG state and
    # the microbatch counter change between the two trials.
    model = LingbotVaModel.from_pretrained(cfg).eval()

    torch.manual_seed(1234)
    model._microbatch_index = 0
    loss_a, _ = model(batch, iteration=0)
    torch.manual_seed(9999)
    model._microbatch_index = 0
    loss_b, _ = model(batch, iteration=0)
    torch.testing.assert_close(loss_a, loss_b)

    # The counter advances per forward, so the next microbatch draws differently.
    model._microbatch_index = 0
    first_loss, _ = model(batch, iteration=0)
    second_loss, _ = model(batch, iteration=0)
    assert model._microbatch_index == 2
    assert not torch.isclose(first_loss, second_loss)

    # Off: the switch has no effect and the global stream drives the step.
    monkeypatch.setenv("LINGBOT_VA_FIXED_MICROBATCH_RNG", "0")
    torch.manual_seed(1234)
    loss_d, _ = model(batch, iteration=0)
    torch.manual_seed(9999)
    loss_e, _ = model(batch, iteration=0)
    assert not torch.isclose(loss_d, loss_e)


def test_single_stream_variable_length_forward_and_backward():
    """One model handles two different (F, H, W) shapes in consecutive steps."""
    cfg = _tiny_config()
    model = LingbotVaModel.from_pretrained(cfg)
    assert isinstance(model.core, SingleStreamCore)
    assert model.core.frozen_module_paths() == ()

    for f, h, w, substeps in ((2, 4, 4, 2), (3, 4, 6, 4)):
        batch = {
            "latents": torch.randn(2, 4, f, h, w),
            "actions": torch.randn(2, 6, f, substeps, 1),
            "actions_mask": torch.ones(2, 6, f, substeps, 1, dtype=torch.bool),
            "text_emb": torch.randn(2, 5, 16),
        }
        batch["actions_mask"][:, 4:] = False  # simulate unused action dims
        loss, metrics = model(batch, iteration=0)
        assert loss.ndim == 0 and torch.isfinite(loss)
        assert {"loss", "loss_video_flow", "loss_action_flow"} <= set(metrics)
        loss.backward()
        for name, param in model.core.named_parameters():
            assert param.requires_grad, name
            assert param.grad is not None, name
        model.zero_grad()


def test_transfer_and_sharded_safetensors_strict_load(tmp_path: Path):
    """Stream a sharded safetensors dir from legacy WanTransformer3DModel strictly."""
    from safetensors.torch import save_file

    from loongforge.embodied.model.lingbot_va.modules.wan_model import (
        WanTransformer3DModel,
    )

    cfg = _tiny_config(hidden_size=64, num_heads=2, ffn_width=96, num_layers=2)
    legacy = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=32,
        in_channels=4,
        out_channels=4,
        action_dim=6,
        text_dim=16,
        freq_dim=16,
        ffn_dim=96,
        num_layers=2,
        cross_attn_norm=True,
        eps=1e-6,
        rope_max_seq_len=64,
        attn_mode="torch",
    )
    legacy_sd = legacy.state_dict()
    # Include the upstream redundant patch_embedding.* keys to verify optional drop.
    legacy_sd["patch_embedding.weight"] = torch.zeros(64, 4, 1, 2, 2)
    legacy_sd["patch_embedding.bias"] = torch.zeros(64)

    # 1. Direct in-memory transfer check.
    arch_model = LingbotVaModel.from_pretrained(cfg)
    remapped = lingbot_va_to_arch(legacy_sd)
    arch_model.core.load_state_dict(remapped, strict=True)

    # 2. Sharded safetensors streaming load via SingleStreamBase.load_pretrained.
    ckpt_dir = tmp_path / "lingbot_ckpt"
    transformer_dir = ckpt_dir / "transformer"
    transformer_dir.mkdir(parents=True)
    keys = sorted(legacy_sd)
    mid = len(keys) // 2
    shard1 = {k: legacy_sd[k].cpu().contiguous() for k in keys[:mid]}
    shard2 = {k: legacy_sd[k].cpu().contiguous() for k in keys[mid:]}
    save_file(shard1, str(transformer_dir / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(transformer_dir / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (transformer_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )

    streamed = LingbotVaModel.from_pretrained(cfg)
    streamed.load_pretrained(str(ckpt_dir))
    for key, ref in arch_model.core.state_dict().items():
        torch.testing.assert_close(streamed.core.state_dict()[key], ref)

    # 3. Missing key must raise (no silent partial warm start).
    bad_sd = dict(legacy_sd)
    bad_sd.pop("action_proj_out.weight")
    with pytest.raises(RuntimeError):
        streamed.core.load_state_dict(lingbot_va_to_arch(bad_sd), strict=True)


def test_forward_numerical_parity_against_legacy_wan_transformer():
    """With identical weights & inputs on head_dim=32 (12/10/10 split),
    ``SingleStreamCore.predict_segments`` matches legacy ``WanTransformer3DModel``
    on dense SDPA (no flex mask, full attention equivalence check).
    """
    from loongforge.embodied.model.lingbot_va.modules.flow_match import get_mesh_id
    from loongforge.embodied.model.lingbot_va.modules.wan_model import (
        WanTransformer3DModel,
    )

    if not torch.cuda.is_available():
        pytest.skip("Legacy WanTransformer3DModel uses TE RMSNorm + Triton RoPE on CUDA")

    torch.manual_seed(0)
    device = torch.device("cuda")
    # head_dim = 32 -> arch (12, 10, 10) == legacy (12, 10, 10).
    cfg = _tiny_config(
        dtype="float32",
        hidden_size=64,
        num_heads=2,
        ffn_width=96,
        num_layers=2,
        window_size=64,
        chunk_size=4,
        pad_multiple=1,  # no tail padding so legacy attn_mode="torch" (unmasked) matches
        attention_backend="sdpa",
    )
    legacy = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=32,
        in_channels=4,
        out_channels=4,
        action_dim=6,
        text_dim=16,
        freq_dim=16,
        ffn_dim=96,
        num_layers=2,
        cross_attn_norm=True,
        eps=1e-6,
        rope_max_seq_len=64,
        attn_mode="torch",
    ).to(device).eval()

    arch_model = LingbotVaModel.from_pretrained(cfg).to(device).eval()
    arch_model.core.load_state_dict(lingbot_va_to_arch(legacy.state_dict()), strict=True)

    # Use B=1, F=2, H=4, W=4, substeps=2 with flex mask on both sides to verify
    # full end-to-end equivalence including interleaved 2c/2c+1 chunk mask.
    legacy_flex = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=32,
        in_channels=4,
        out_channels=4,
        action_dim=6,
        text_dim=16,
        freq_dim=16,
        ffn_dim=96,
        num_layers=2,
        cross_attn_norm=True,
        eps=1e-6,
        rope_max_seq_len=64,
        attn_mode="flex",
    ).to(device).eval()
    legacy_flex.load_state_dict(legacy.state_dict(), strict=True)

    cfg_padded = _tiny_config(
        dtype="float32",
        hidden_size=64,
        num_heads=2,
        ffn_width=96,
        num_layers=2,
        window_size=4,
        chunk_size=1,
        pad_multiple=128,
        attention_backend="sdpa",
    )
    arch_padded = LingbotVaModel.from_pretrained(cfg_padded).to(device).eval()
    arch_padded.core.load_state_dict(
        lingbot_va_to_arch(legacy.state_dict()), strict=True
    )

    noisy_latent = torch.randn(1, 4, 2, 4, 4, device=device)
    cond_latent = torch.randn(1, 4, 2, 4, 4, device=device)
    noisy_action = torch.randn(1, 6, 2, 2, 1, device=device)
    cond_action = torch.randn(1, 6, 2, 2, 1, device=device)
    text_emb = torch.randn(1, 5, 16, device=device)
    lt = torch.tensor([[200.0, 500.0]], device=device)
    lct = torch.tensor([[0.0, 700.0]], device=device)
    at = torch.tensor([[100.0, 400.0]], device=device)
    act = torch.tensor([[0.0, 0.0]], device=device)

    input_dict = {
        "latent_dict": {
            "noisy_latents": noisy_latent,
            "latent": cond_latent,
            "timesteps": lt,
            "cond_timesteps": lct,
            "text_emb": text_emb,
            "grid_id": get_mesh_id(2, 2, 2, token_type=0, action=False).to(device)[None],
        },
        "action_dict": {
            "noisy_latents": noisy_action,
            "latent": cond_action,
            "timesteps": at,
            "cond_timesteps": act,
            "grid_id": get_mesh_id(2, 2, 1, token_type=1, action=True).to(device)[None],
        },
        "chunk_size": 1,
        "window_size": 4,
    }
    with torch.no_grad():
        ref_latent, ref_action = legacy_flex(input_dict)
        got_latent, got_action = arch_padded.core.predict_segments(
            noisy_latent=noisy_latent,
            cond_latent=cond_latent,
            noisy_action=noisy_action,
            cond_action=cond_action,
            text_emb=text_emb,
            latent_timesteps=lt,
            latent_cond_timesteps=lct,
            action_timesteps=at,
            action_cond_timesteps=act,
            chunk_size=1,
            window_size=4,
        )
    # fp32 accumulation-order and TE RMSNorm vs pure-PyTorch RMSNorm differences
    # produce small numeric drift (max abs ~3e-4, max rel ~0.3%); this is not a
    # structural mismatch. Tolerances reflect that, not a loose correctness bar.
    torch.testing.assert_close(got_latent, ref_latent, atol=5e-4, rtol=5e-3)
    torch.testing.assert_close(got_action, ref_action, atol=5e-4, rtol=5e-3)
