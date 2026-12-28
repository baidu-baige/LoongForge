# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VAP trainer registration, frozen towers, raw Qwen cache and weight interchange."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from loongforge.models.embodied.composable.factory import WallWm20VapArchModel, WallWm20VapConfig
from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap import export_to_upstream_safetensors
from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap.preprocess import QwenTextCache
from loongforge.models.embodied.registry import MODEL_REGISTRY
from loongforge.training import torch_args as train_parser

from tests.embodied.unit.test_composable_wall_wm_2_0_vap_training import _batch, _config, _model

_LAUNCHER = (Path(__file__).resolve().parents[3] / "examples/wall_wm_2_0_vap/finetuning/composable"
             / "run_wall_wm_2_0_vap_fsdp_train.sh")


class _VAE(nn.Module):
    """Record how cameras and history slots reach the temporal encoder."""

    def __init__(self):
        super().__init__()
        self.model = nn.Conv3d(3, 48, 1)
        self.calls = []

    def forward(self, x):
        self.calls.append((x.shape, x.dtype))
        return x[:, :1, ::4, ::16, ::16].expand(-1, 48, -1, -1, -1)


def _shell(cfg):
    return WallWm20VapArchModel(cfg, core=_model(cfg), vae=_VAE())


def _pixels(shell):
    grid = shell.spec.geometry
    batch = _batch(shell.core)
    batch.pop("global_step")
    shape = (grid.frame_height, grid.frame_width)
    batch["video"] = torch.full((2, 3, 3, grid.num_frames, *shape), 255, dtype=torch.uint8)
    if shell.spec.layout_transform.memory_slots:
        batch.pop("memory_latents")
        batch["memory_video"] = torch.zeros(2, 1, 3, 2, *shape)
    return batch


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_vap_shell_restores_layout_buffers_through_to_empty(device, wrapped):
    cfg = _config(memory=True, robust=True)
    baseline = _shell(cfg)
    with torch.device(device):
        shell = _shell(cfg)
    root = nn.Sequential(shell) if wrapped else shell
    root.to_empty(device="cpu")
    shell.load_state_dict(baseline.state_dict(), strict=True)
    assert all(p.dtype == torch.bfloat16 and not p.is_meta for p in shell.vae.parameters())
    expected = dict(baseline.core.named_buffers())
    assert set(expected) == {"blocks.action.positions", "blocks.video_text.positions", "blocks.video_text.camera_index"}
    assert expected.keys().isdisjoint(shell.core.state_dict())
    for name, value in expected.items():
        assert torch.equal(shell.core.get_buffer(name), value), name


def test_vap_rejects_a_missing_vae_for_the_composite_video_stream():
    config = _config()
    with pytest.raises(ValueError, match="vae.*video_text"):
        WallWm20VapArchModel(config, core=_model(config), vae=None)


def test_online_text_requires_a_matching_rank_local_encoder():
    cfg = _config(text_encoder_backend="qwen35_online", qwen35_model_path="fake")
    core = _model(cfg)
    with pytest.raises(ValueError, match="'text' declares a source encoder that was not built"):
        WallWm20VapArchModel(cfg, core=core, vae=_VAE(), text=None)
    narrow = nn.Identity()
    with pytest.raises(ValueError, match="'text' encoder must declare context_dim"):
        WallWm20VapArchModel(cfg, core=core, vae=_VAE(), text=narrow)
    narrow.context_dim = cfg.text_feature_hidden_dim - 1
    with pytest.raises(ValueError, match="'text' encoder context_dim .*does not match"):
        WallWm20VapArchModel(cfg, core=core, vae=_VAE(), text=narrow)


def test_vap_cli_preserves_nested_ptf_overrides(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "train", "--model-name", "wall_wm_2_0_vap", "--", "data.backend=synthetic_wall_wm_2_0_vap",
        "model.ptf.action_prefix_noise_probability=0.8", "model.ptf.action_prefix_noise_std_choices=[0.02,0.04]",
    ])
    for setter in ("set_training_args", "set_model_config", "set_data_config"):
        monkeypatch.setattr(train_parser, setter, lambda _: None)
    _, config, _ = train_parser.parse_train_args()
    spec = config.build_spec()
    assert spec.geometry is config.input_geometry
    assert spec.diffusion.joint_noising.ptf is config.ptf_config
    assert config.ptf_config.action_prefix_noise_probability == 0.8
    assert config.ptf_config.action_prefix_noise_std_choices == (0.02, 0.04)


def test_vap_cli_selects_the_official_training_config(monkeypatch):
    recipe = "wall_wm_2_0_vap"
    monkeypatch.setattr(sys, "argv", ["train", "--model-name", recipe, "--pretrained-checkpoint", "vap",
                                      "--", "model.text_feature_cache_path=cache.pt"])
    for setter in ("set_training_args", "set_model_config", "set_data_config"):
        monkeypatch.setattr(train_parser, setter, lambda _: None)
    args, config, data = train_parser.parse_train_args()
    assert isinstance(config, WallWm20VapConfig)
    assert MODEL_REGISTRY[config.model_type] is WallWm20VapArchModel
    assert args.model_name == config.model_type == recipe
    assert args.dtype == "bfloat16" and config.dtype == "float32" and config.disable_train_autocast
    assert data.backend == "x2robot_v2" and data.future_length == 32
    spec = config.build_spec()
    assert spec.build_layout().total == 3312 and spec.attention_block_size == 64
    assert config.text_capacity == 64 and not spec.layout_transform.memory_slots
    assert not config.robust_a0 and not config.action_loss_dimension_weights
    assert spec.diffusion.joint_noising.ptf.action_prefix_noise_probability == 0
    assert spec.stream("video_text").source_encoder is not None
    assert not spec.condition("text").source_encoder


def test_vap_declares_static_vae_options_and_resolves_the_weight_requirement_per_instance(tmp_path):
    from loongforge.models.embodied.composable.streams.towers import build_wan_vae

    cfg = _config()
    spec = cfg.build_spec()
    encoder = spec.stream("video_text").source_encoder
    assert encoder.impl is build_wan_vae
    assert encoder.params == dict(strict=True, batch_encode=True, fp32_channel_norm=True)
    assert not cfg.require_vae_weights
    with pytest.raises(FileNotFoundError, match="Required Wan VAE"):
        WallWm20VapArchModel.build_towers(replace(cfg, model_id=str(tmp_path)), spec)


def test_vap_shell_preserves_time_camera_and_memory_boundaries():
    config = _config(memory=True, robust=True, action_loss_dimension_weights=(1.234,) * 20)
    shell = _shell(config).float().train()
    assert not shell.vae.training and not any(p.requires_grad for p in shell.vae.parameters())
    assert all(p.dtype == torch.bfloat16 for p in shell.vae.parameters())
    assert all(p.dtype == torch.float32 for p in shell.core.parameters())
    batch = _pixels(shell)
    encoded = shell.encode_batch(batch)
    assert shell.vae.calls == [((6, 3, 9, 256, 320), torch.bfloat16), ((3, 3, 1, 256, 320), torch.bfloat16)]
    assert encoded["video"].shape == (2, 3, 48, 3, 16, 20) and (encoded["video"] == 1).all()
    memory = encoded["memory_latents"][:, 0].transpose(1, 2)
    assert not memory[~batch["memory_valid"]].any()
    assert (memory[batch["memory_valid"]] == -1).all()
    assert encoded["action_loss_dimension_weights"].dtype == torch.float32
    draws = []
    shell.core.register_step_hook(lambda _, event, item: draws.append(item) if event == "draw" else None)
    for step in (599, 600, 601):
        loss, _ = shell(batch, iteration=step)
        assert torch.isfinite(loss)
    assert [d.prefix_delta is None for d in draws] == [True, False, False]
    assert "global_step" not in batch
    with pytest.raises(ValueError, match="disagrees"):
        shell(dict(batch, global_step=2), iteration=3)


# Computed by the upstream cache_identity function for the two prompts below.
_CACHE_ID = "cb92afe00e6604bee6b894814708a42bdeded8b2b4e69b2a42a620efd69c977e"


def _cache():
    features = {name: torch.zeros(1, 6, 12, dtype=torch.bfloat16) for name in ("lift", "drop")}
    features["lift"][:, :2] = 1
    return dict(format="vap.qwen35.raw_text.v1", features=features, lengths={"drop": 1, "lift": 3},
                metadata=dict(model_type="qwen3_5_text", seq_len=6, hidden_dim=12,
                              recipe="plain_text_head_truncate_eos_last_hidden_v1"), cache_id=_CACHE_ID)


def test_cache_reconstructs_validity_from_lengths_and_checks_identity(tmp_path):
    path = tmp_path / "cache.pt"
    data = _cache()
    torch.save(data, path)
    config = _config(tokenizer_max_len=6, text_feature_cache_path=str(path), text_feature_cache_id=_CACHE_ID)
    limited = QwenTextCache(str(path), replace(config, text_capacity=2))
    assert limited.prompt_length("drop") == 1
    exact = QwenTextCache(str(path), replace(config, text_capacity=3))
    hidden, mask = exact.lookup(["lift"])
    assert torch.equal(hidden, data["features"]["lift"][:, :3])
    assert mask.tolist() == [[True, True, True]]
    with pytest.raises(ValueError, match="3 tokens.*text_capacity=2"):
        limited.lookup(["lift"])
    shell = _shell(config)
    batch = _pixels(shell)
    del batch["text_hidden"], batch["text_valid"]
    batch["prompt"] = ["drop", "lift"]
    encoded = shell.encode_batch(batch)
    assert encoded["text_hidden"].shape == (2, config.text_capacity, config.text_feature_hidden_dim)
    assert encoded["text_hidden"].is_contiguous()
    assert encoded["text_valid"].shape == (2, config.text_capacity)
    assert encoded["text_valid"].sum(1).tolist() == [1, 3]
    assert not encoded["text_hidden"][1, 2].any()
    assert torch.isfinite(shell(batch, iteration=0)[0])
    assert not any("cache" in k for k in shell.state_dict())
    with pytest.raises(ValueError, match="miss"):
        shell.encode_batch({**batch, "prompt": ["different"]})
    with pytest.raises(ValueError, match="checksum"):
        QwenTextCache(str(path), replace(config, text_feature_cache_id="wrong"))
    data["features"]["lift"][0, 0, 0] = 2
    torch.save(data, path)
    with pytest.raises(ValueError, match="checksum"):
        QwenTextCache(str(path), config)


def test_joint_checkpoint_exact_round_trip_and_compiled_names(tmp_path):
    shell = _shell(_config())
    path = tmp_path / "model.safetensors"
    reference = _shell(_config())
    export_to_upstream_safetensors(shell, path, reference=reference)
    original = load_file(path)
    assert "core.blocks.0.attention.text_q.weight" in original
    assert "core.blocks.0.attention.action_o.bias" in original
    assert original["core.action_head.modulation"].dtype == torch.float32
    assert original["vae.model.weight"].dtype == torch.bfloat16
    other = _shell(_config())
    with torch.no_grad():
        for p in other.parameters():
            p.zero_()
    other.load_pretrained(tmp_path, device=torch.device("cpu"))
    wrapper = nn.Module()
    wrapper.add_module("_orig_mod", other)
    exported = tmp_path / "export.safetensors"
    export_to_upstream_safetensors(wrapper, exported, reference=reference)
    result = load_file(exported)
    assert result.keys() == original.keys()
    for name in result:
        torch.testing.assert_close(result[name], original[name], rtol=0, atol=0)
    wrapper.add_module("vae", other.vae)
    with pytest.raises(ValueError, match="collision"):
        export_to_upstream_safetensors(wrapper, exported)


@pytest.mark.parametrize("damage", ["missing", "extra", "shape", "dtype"])
def test_checkpoint_errors_do_not_partially_change_model(tmp_path, damage):
    shell = _shell(_config())
    path = tmp_path / "model.safetensors"
    export_to_upstream_safetensors(shell, path, reference=_shell(_config()))
    state = load_file(path)
    state["core.action_head.head.weight"].fill_(42)
    key = "vae.model.weight"
    if damage == "missing":
        del state[key]
    elif damage == "extra":
        state["other.weight"] = torch.ones(1)
    elif damage == "shape":
        state[key] = state[key][:1].clone()
    else:
        state[key] = state[key].float()
    save_file(state, path)
    with pytest.raises(ValueError):
        shell.load_pretrained(path)
    assert not (shell.core.heads["action_flow"].head.weight == 42).all()


def test_wan_cold_initialization_resizes_modulation_and_preserves_independent_weights(tmp_path):
    shell = _shell(_config())
    stream = shell.core.blocks["video_text"]
    wan = {}
    for name, module in (("patch_embedding", stream.video_patch_embedding),
                         ("time_embedding", stream.time.time_embedding),
                         ("time_projection", stream.time.time_projection), ("head", shell.core.heads["video_flow"])):
        wan.update({f"{name}.{k}": torch.full_like(v, 0.25) for k, v in module.state_dict().items()})
    for i, block in enumerate(stream.blocks):
        for name, module in (("self_attn", block.pre_attn_module.main), ("self_attn.o", block.post_attn_module.main),
                             ("ffn", block.post_attn_module.ffn)):
            wan.update({f"blocks.{i}.{name}.{k}": torch.full_like(v, 0.5) for k, v in module.state_dict().items()})
        wan[f"blocks.{i}.modulation"] = torch.full_like(block.modulation, 0.25)
    wan["head.modulation"] = torch.linspace(-0.8, 0.9, 32).reshape(1, 2, 16)
    save_file(wan, tmp_path / "diffusion_pytorch_model.safetensors")
    torch.save(shell.vae.model.state_dict(), tmp_path / "Wan2.2_VAE.pth")
    shell.load_pretrained(tmp_path)
    head = shell.core.heads["action_flow"]
    expected = torch.nn.functional.interpolate(wan["head.modulation"].bfloat16().float(), 12,
                                               mode="linear", align_corners=False)
    assert torch.equal(head.modulation, expected.bfloat16().float())
    assert not head.head.weight.any() and not head.head.bias.any()
    text, video = stream.blocks[0].pre_attn_module.text, stream.blocks[0].pre_attn_module.main
    assert text.q.weight.data_ptr() != video.q.weight.data_ptr()
    assert (text.q.weight == 0.5).all() and torch.equal(text.q.weight, video.q.weight)
    resized = shell.core.blocks["action"].blocks[0].pre_attn_module.main.q.weight
    torch.testing.assert_close(resized, torch.full_like(resized, 0.5 * (16 / 12) ** 0.5).bfloat16().float())
    total, _ = shell(_pixels(shell), iteration=0)
    total.backward()
    assert head.head.weight.grad.abs().sum() > 0 and not head.modulation.grad.any()

    wan["unrelated.cross_attn.garbage"] = torch.ones(1)
    save_file(wan, tmp_path / "diffusion_pytorch_model.safetensors")
    with pytest.raises(ValueError, match="unrelated"):
        shell.load_pretrained(tmp_path)
    del wan["unrelated.cross_attn.garbage"]
    wan["blocks.2.self_attn.q.weight"] = torch.ones(16, 16)
    save_file(wan, tmp_path / "diffusion_pytorch_model.safetensors")
    with pytest.raises(ValueError, match="blocks.2"):
        shell.load_pretrained(tmp_path)
    del wan["blocks.2.self_attn.q.weight"], wan["blocks.0.ffn.0.bias"]
    save_file(wan, tmp_path / "diffusion_pytorch_model.safetensors")
    with pytest.raises(ValueError, match="blocks.0.ffn.0.bias"):
        shell.load_pretrained(tmp_path)


def test_training_rejects_a_random_frozen_vae(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", "--model-name", "wall_wm_2_0_vap"])
    with pytest.raises(ValueError, match="frozen VAE"):
        train_parser.parse_train_args()


@pytest.mark.parametrize("key, value", [
    ("video_camera_ids", -0.5), ("memory_age_steps", -0.99), ("memory_valid", float("nan")), ("text_valid", 2.0),
])
def test_discrete_fields_are_checked_before_casting(key, value):
    shell = _shell(_config(memory=True))
    batch = _pixels(shell)
    batch[key] = batch[key].float()
    batch[key][0, 0] = value
    with pytest.raises(ValueError, match=key):
        shell.encode_batch(batch)


def test_vap_pixel_normalization_precedes_model_dtype_cast():
    shell = _shell(_config())
    shell.set_fsdp_input_dtype(torch.bfloat16)
    batch = _pixels(shell)
    values = torch.tensor([0.1, 0.11275, 0.3333, 0.068, 0.01, 0.621])
    batch["video"] = values.view(2, 3, 1, 1, 1, 1).expand_as(batch["video"])
    expected = (values * 2 - 1).bfloat16()
    assert not torch.equal(expected, values.bfloat16() * 2 - 1)
    actual = shell.encode_batch(batch)["video"]
    assert torch.equal(actual[:, :, 0, 0, 0, 0], expected.view(2, 3))


def test_vae_rgb_auto_ranges_and_invalid_pixels():
    shell = _shell(_config())
    batch = _pixels(shell)
    pixels = batch["video"]
    pixels[:, :, 0, :, 0, 0] = 128
    expected = shell.encode_batch(batch)["video"]
    assert torch.equal(expected, shell.encode_batch(dict(batch, video=pixels.float()))["video"])
    assert torch.equal(expected, shell.encode_batch(dict(batch, video=pixels.float() / 255))["video"])
    assert (shell.encode_batch(dict(batch, video=torch.ones_like(pixels)))["video"] == 1).all()
    for bad in (float("nan"), -1.0, 256.0):
        with pytest.raises(ValueError, match="finite RGB"):
            shell.encode_batch(dict(batch, video=torch.full_like(pixels, bad, dtype=torch.float32)))


@pytest.mark.parametrize("memory", (False, True))
def test_patch_projection_runs_once_on_two_complete_windows(memory):
    shell = _shell(_config(memory=memory))
    calls = []
    conv = shell.core.blocks["video_text"].video_patch_embedding
    conv.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape))
    shell(_pixels(shell), iteration=0)
    grid = shell.spec.geometry
    slots = shell.spec.layout_transform.memory_slots
    assert calls == [(2 * 2 * 3, 48, grid.window_latent_frames + slots, *grid.latent_grid[1:])]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_text_and_video_round_after_scaling_but_action_rounds_before(dtype):
    shell = _shell(_config())
    x = torch.linspace(-2, 2, 64).reshape(4, 16).bfloat16().requires_grad_()
    video = shell.core.blocks["video_text"].blocks[0].pre_attn_module
    action = shell.core.blocks["action"].blocks[0].pre_attn_module
    for layer in (video.text, video.main, action.main):
        for norm in (layer.norm_q, layer.norm_k):
            norm.to(dtype=dtype)
            with torch.no_grad():
                norm.weight.copy_(torch.linspace(0.2, 1.8, 16))
            values = x.float()
            rms = values * (values.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
            expected = rms.bfloat16() * norm.weight if layer is action.main else (rms * norm.weight).bfloat16()
            actual = norm(x)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            args = (x, norm.weight)
            torch.testing.assert_close(torch.autograd.grad(actual.sum(), args),
                                       torch.autograd.grad(expected.sum(), args), rtol=0, atol=0)


def test_dimension_weights_belong_to_action_even_if_video_declares_the_key():
    from loongforge.models.embodied.composable.spec.batch_inputs import DeclaresBatchInputs
    from loongforge.models.embodied.composable.losses import MaskedMean, SampleMean

    class VideoReducer(SampleMean, DeclaresBatchInputs):
        @property
        def batch_inputs(self):
            return (("action_loss_dimension_weights", torch.float32),)

    cfg = _config(action_loss_dimension_weights=(1.0,) * 20)
    spec = cfg.build_spec()
    video, action = spec.losses
    video = replace(video, reducer=VideoReducer())
    for key in ("changed", None):
        changed = replace(action, reducer=replace(action.reducer, dim_weight_key=key))
        with pytest.raises(ValueError, match="dim_weight_key"):
            WallWm20VapArchModel.build_core(replace(spec, losses=(video, changed)))
    with pytest.raises(ValueError, match="action dimension weights"):
        WallWm20VapArchModel.build_core(
            replace(spec, losses=(video, replace(action, reducer=MaskedMean(distributed=True)))))


def test_source_cannot_replace_user_supplied_weights_or_encoded_history():
    shell = _shell(_config(memory=True, action_loss_dimension_weights=(1.0,) * 20))
    batch = _pixels(shell)
    with pytest.raises(ValueError, match="duplicate input 'action_loss_dimension_weights'"):
        shell.encode_batch({**batch, "action_loss_dimension_weights": torch.ones(20)})
    with pytest.raises(ValueError, match="duplicate input 'memory_latents'"):
        shell.encode_batch({**batch, "memory_latents": torch.zeros(1)})


def test_joint_noising_and_staged_loss_forward_extra_inputs_and_check_conflicts():
    from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap.noising import PairedNoising, PairedStagedLoss
    from loongforge.models.embodied.composable.spec.batch_inputs import DeclaresBatchInputs

    class Noising(PairedNoising, DeclaresBatchInputs):
        batch_inputs = (("draw_ids", torch.long),)

    class StagedLossWithWeights(PairedStagedLoss, DeclaresBatchInputs):
        batch_inputs = (("stage_weights", torch.float32),)

    class Conflict(PairedStagedLoss, DeclaresBatchInputs):
        batch_inputs = (("draw_ids", torch.bool),)

    config = _config()
    spec = config.build_spec()
    policy = Noising(spec.layout_transform, config.ptf_config)
    diffusion = replace(spec.diffusion, joint_noising=policy)
    staged_loss = StagedLossWithWeights(policy.ptf.ar_loss_scale)
    spec = replace(spec, diffusion=diffusion, staged_loss=staged_loss)
    model = WallWm20VapArchModel(config, core=WallWm20VapArchModel.build_core(spec), vae=_VAE())
    sample = dict(_pixels(model), draw_ids=torch.tensor([1, 2], dtype=torch.int32), stage_weights=torch.ones(2).half())
    encoded = model.encode_batch(sample)
    assert encoded["draw_ids"].dtype == torch.long
    assert encoded["stage_weights"].dtype == torch.float32
    with pytest.raises(ValueError, match="draw_ids.*conflicting dtype"):
        replace(spec, staged_loss=Conflict(policy.ptf.ar_loss_scale))


def test_recipe_weights_do_not_alias_batches_or_follow_core_casts():
    config = _config(action_loss_dimension_weights=(1.234,) * 20)
    shell = _shell(config).bfloat16()
    batch = _pixels(shell)
    first = shell.encode_batch(batch)["action_loss_dimension_weights"]
    first[0] = -3
    second = shell.encode_batch(batch)["action_loss_dimension_weights"]
    assert second.dtype == torch.float32 and torch.equal(second, torch.full((20,), 1.234))
    assert not any("dimension_weights" in key for key in shell.state_dict())


def test_vap_launch_defaults(monkeypatch):
    """Capture the real launcher argv without starting a process group."""
    command = r'''torchrun() { printf "%s\0" "$@"; }
source "$0" "$@"'''
    env = dict(PATH=os.environ["PATH"], PRETRAINED_CHECKPOINT="vap", DATASET_PATH="train.yml",
               TEXT_FEATURE_CACHE_PATH="cache.pt")
    output = subprocess.check_output(["bash", "-c", command, str(_LAUNCHER)], env=env)
    argv = output.decode().rstrip("\0").split("\0")
    gpu_count = "8"
    assert argv[:2] == ["--nproc-per-node", gpu_count]
    assert sum(flag.endswith("dmuon-adamw-foreach") for flag in argv) == 1
    start = next(i for i, flag in enumerate(argv) if flag.endswith("/train.py"))
    monkeypatch.setattr(sys, "argv", argv[start:])
    monkeypatch.setenv("WORLD_SIZE", gpu_count)
    for setter in ("set_training_args", "set_model_config", "set_data_config"):
        monkeypatch.setattr(train_parser, setter, lambda _: None)
    args, cfg, _ = train_parser.parse_train_args()
    assert args.model_name == "wall_wm_2_0_vap" and args.seed == 10233
    assert Path(args.tensorboard_dir) == Path(args.output_dir) / "tensorboard"
    assert (args.per_device_batch_size, args.num_workers, args.lr_base, args.lr_warmup_iters,
            args.lr_decay_iters, cfg.compile_blocks, args.save_interval, args.dmuon_adamw_foreach) == (
                8, 2, 1e-5, 1000, 300000, True, 5000, True)
    assert args.batch_drop_last and args.train_iters == args.lr_decay_iters
    assert cfg.mot_checkpoint_mixed_attn and cfg.attention_backend == "flex"


@pytest.mark.parametrize("backend,overrides,expected", [
    ("x2robot_v2", ["--batch-drop-last", "--no-batch-drop-last"], False),
    ("synthetic_wall_wm_2_0_vap", ["data.backend=x2robot_v2"], True),
    ("x2robot_v2", ["data.backend=synthetic_wall_wm_2_0_vap"], False),
])
def test_launch_resolves_final_backend_before_defaults(backend, overrides, expected):
    command = r'torchrun() { printf "%s\n" "$@"; }; source "$0" "$@"'
    env = dict(PATH=os.environ["PATH"], DATA_BACKEND=backend, OUTPUT_DIR="run dir", TENSORBOARD_DIR="event dir")
    if "data.backend=synthetic_wall_wm_2_0_vap" not in overrides:
        env.update(DATASET_PATH="train.yml", TEXT_FEATURE_CACHE_PATH="cache.pt")
    output = subprocess.check_output(["bash", "-c", command, str(_LAUNCHER), *overrides], env=env, text=True)
    argv = output.splitlines()
    start = argv.index("--model-name")
    flags = argv[start:argv.index("--")]
    assert sum(x.endswith("batch-drop-last") for x in flags) <= 1
    args = train_parser.build_arg_parser().parse_args(flags)
    assert not args.overrides and getattr(args, "batch_drop_last", False) is expected
    assert (args.output_dir, args.tensorboard_dir) == ("run dir", "event dir")
    assert sum(x.startswith("data.backend=") for x in argv) == 1
    assert ("--dataset-path" in flags) == ("data.backend=synthetic_wall_wm_2_0_vap" not in overrides)


def test_real_prompt_datasets_require_a_text_source(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", "--model-name", "wall_wm_2_0_vap",
                                     "--pretrained-checkpoint", "vap"])
    with pytest.raises(ValueError, match="text_feature_cache_path"):
        train_parser.parse_train_args()


@pytest.mark.parametrize("report", [True, False, None])
def test_vap_flex_forwards_host_metadata_without_casting(report):
    shell = _shell(_config(attention_backend="flex", attention_block_size=64))
    sample = _pixels(shell)
    sample["text_valid"][:, :4] = True
    if report is not None:
        sample["attention_keys_valid"] = report
        sample["text_valid"][0, 1] = report
    batch = shell.encode_batch(sample)
    assert batch.get("attention_keys_valid") is report
    runtime = shell.core.add_noise(batch, shell.core.draw(batch))
    assert runtime.keys_all_valid is report
    if report is not None:
        assert bool(runtime.key_valid.all()) == report


def test_core_still_receives_memory_valid_with_a_replacement_attention_mask():
    cfg = _config(memory=True)
    spec = cfg.build_spec()

    def masks(batch, world, layout, clean_streams):
        return spec.attention_masks(batch, world, layout, clean_streams)

    core = WallWm20VapArchModel.build_core(replace(spec, attention_masks=masks), config=cfg)
    shell = WallWm20VapArchModel(cfg, core=core, vae=_VAE())
    sample = _pixels(shell)
    batch = shell.encode_batch(sample)
    assert torch.equal(batch["memory_valid"], sample["memory_valid"])
    runtime = core.add_noise(batch, core.draw(batch))
    assert not runtime.condition_extras["memory_age"][0, 1]
    assert not runtime.noised["video_text"][0, :, :, 1].any()


def test_vap_cannot_reuse_a_positive_report_after_padding_or_history_dropout():
    shell = _shell(_config(memory=True, attention_backend="flex", attention_block_size=64))
    sample = _pixels(shell)
    sample["memory_valid"].fill_(True)
    sample["attention_keys_valid"] = True
    sample["text_valid"][:, :4] = True
    batch = shell.encode_batch(sample)
    draw = shell.core.draw(batch)
    keep = torch.tensor([[True, False], [True, True]])
    runtime = shell.core.add_noise(batch, replace(draw, memory_keep=keep))
    assert runtime.keys_all_valid is None and not runtime.key_valid.all()
    short = {**batch, "text_valid": batch["text_valid"][:, :3], "text_hidden": batch["text_hidden"][:, :3]}
    runtime = shell.core.add_noise(short, draw)
    assert runtime.keys_all_valid is None and not runtime.key_valid.all()
    with pytest.raises(TypeError, match="host bool"):
        shell.core.add_noise({**batch, "attention_keys_valid": torch.tensor(True)}, draw)


def test_config_selects_the_published_kernel_tiles_only_for_64_token_blocks():
    from loongforge.models.embodied.composable.streams.kernels import tiled_block64_flex

    for size in (64, 128):
        cfg = _config(attention_backend="flex", attention_block_size=size)
        spec = cfg.build_spec()
        model = WallWm20VapArchModel.build_core(spec, config=cfg)
        if size == 64:
            assert spec.flex_kernel is tiled_block64_flex
            assert model.engine._compiled_flex is tiled_block64_flex
        else:
            assert spec.flex_kernel is None
            assert model.engine._compiled_flex is not tiled_block64_flex


def test_runtime_checkpoint_setting_preserves_other_engine_options():
    class ConfiguredModel(WallWm20VapArchModel):
        core_options = {
            **WallWm20VapArchModel.core_options,
            "engine_options": {"compiled_flex": False, "flex_dense_fallback": True},
        }

    config = _config(mot_checkpoint_mixed_attn=True)
    core = ConfiguredModel.build_core(config.build_spec(), config=config)
    assert core.engine.checkpoint_mixed_attn and core.engine.flex_dense_fallback
    default = ConfiguredModel.build_core(config.build_spec())
    assert not default.engine.checkpoint_mixed_attn and default.engine.flex_dense_fallback
