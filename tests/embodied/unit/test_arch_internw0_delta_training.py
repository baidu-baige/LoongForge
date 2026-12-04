# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU L3/L4 checks, with optional references from the real InternW0 source.

The suite isolates loss reducers and also compares the joint training entry
using encoded video windows. Only source comparisons require ``wam``.
Set INTERNW0_DELTA_SOURCE_ROOT to the directory containing that package.
The reduction fixtures explicitly use the community's 1000-step scale; a
separate provider test checks that production selects that scale itself.
"""

from __future__ import annotations

import copy
import importlib
import json
import os
import socket
import sys
import time
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

# Keep the file runnable with ``pytest path/to/this_file.py`` from a checkout
# that has not been installed as a package.
REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from loongforge.embodied.model.arch.builder import WorldModel
from loongforge.embodied.model.arch.diffusion.schedule import RectifiedFlow
from loongforge.embodied.model.arch.factory.internw0_delta.config import (
    InternW0DeltaConfig,
)
from loongforge.embodied.model.arch.factory.internw0_delta.modeling import (
    InternW0DeltaArchModel,
    InternW0DeltaWorldModel,
)
from loongforge.embodied.model.arch.factory.internw0_delta.transfer import (
    internw0_delta_to_arch,
)
from loongforge.embodied.model.arch.heads.flow import NormLinearHead, build_flow_head
from loongforge.embodied.model.arch.losses import DistributedMaskedMean, MeanSquaredError
from loongforge.embodied.model.arch.spec.providers.internw0_delta.losses import InternW0ActionLossReducer
from loongforge.embodied.model.arch.streams.engine import (
    EngineOutput,
    JointAttentionEngine,
)

TERMS = ("video_flow", "action_flow", "future_delta", "semantic_future")
LAMBDAS = (0.5, 1.0, 0.5, 0.1)
ACTION_KEYS = (
    "action_mask",
    "action_is_pad",
    "action_dim_is_pad",
    "action_dim_loss_weight",
    "action_loss_weight",
    "action_loss_weighted_valid_cells",
    "action_loss_weighted_valid_cells_pool",
)
DTYPES = (torch.float32, torch.bfloat16)


@pytest.fixture(scope="module", autouse=True)
def _cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def community():
    """Load optional dependencies here, never while collecting this module."""
    source = os.environ.get("INTERNW0_DELTA_SOURCE_ROOT")
    root = Path(source) if source else REPO.parent / "projects" / "InternW0-Delta" / "src"
    if not (root / "wam").is_dir():
        pytest.skip(f"no wam under {root}; set INTERNW0_DELTA_SOURCE_ROOT")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(str(root))
        modules = {}
        for key, name in (
            ("losses", "wam.training.losses"),
            ("scheduler", "wam.model.backbones.wan22.schedulers.scheduler_continuous"),
            ("video", "wam.model.backbones.wan22.wan_video_dit"),
        ):
            try:
                modules[key] = importlib.import_module(name)
            except ImportError as error:
                pytest.skip(f"optional community dependency unavailable: {error}")
            # A previously imported checkout must not silently become our oracle.
            assert Path(modules[key].__file__).resolve().is_relative_to(root.resolve())
        yield SimpleNamespace(**modules)


def _tiny_spec(*, steps=None, depth=21, clean_prefix=3, action_horizon=3, action_vlm_context_width=None, head_dim=8):
    spec = InternW0DeltaConfig(
        geometry=dict(
            frame_height=64,
            frame_width=96,
            num_frames=17,
            num_views=1,
            latent_channels=2,
            action_horizon=action_horizon,
            action_video_freq_ratio=1,
            action_dim=3,
        ),
        streams=dict(
            video=dict(residual_width=16, num_heads=2, head_dim=head_dim, num_layers=depth, ffn_width=24),
            action=dict(residual_width=12, num_heads=2, head_dim=head_dim, num_layers=depth, ffn_width=20),
        ),
        condition_frames=clean_prefix,
        action_vlm_context_width=action_vlm_context_width,
        attention_backend="dense",
    ).build_spec()
    # Shrink context projections, while preserving append-to-text compatibility.
    spec = replace(
        spec, conditions=tuple(replace(c, width=24) if c.name in ("text", "proprio") else c for c in spec.conditions)
    )
    if steps is not None:
        spec = replace(spec, diffusion=replace(spec.diffusion, schedule=RectifiedFlow(num_train_timesteps=steps)))
    return spec


def _build_core(spec):
    return InternW0DeltaWorldModel(spec, engine=JointAttentionEngine(backend="dense"), layout=spec.build_layout())


@pytest.fixture(scope="module")
def core():
    # Isolate loss/noising math from the independently checked provider default.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(14)
        return _build_core(_tiny_spec(steps=1000))


def _action_batch(horizon=3):
    mask = torch.ones(6, horizon, 3, dtype=torch.bool)
    mask[0, 1, 1] = False
    mask[2, 1:] = False
    mask[5] = False
    time_pad = torch.zeros(6, horizon, dtype=torch.bool)
    time_pad[0, -1] = True
    time_pad[1, 0] = True
    dim_pad = torch.zeros(6, 3, dtype=torch.bool)
    dim_pad[0, -1] = True
    dim_pad[4, -1] = True
    return dict(
        action_mask=mask,
        action_is_pad=time_pad,
        action_dim_is_pad=dim_pad,
        action_dim_loss_weight=torch.tensor(
            [[1.0, 50.0, 0.5], [2.0, 0.3, 4.0], [2.0, 6.0, 10.0], [3.0, 9.0, 15.0], [2.0, 3.0, 4.0], [1.0, 1.0, 1.0]]
        ),
        action_loss_weight=torch.tensor([2.5, 1.0, 2.0, 3.0, 0.5, 1.0]),
        action_loss_weighted_valid_cells=torch.tensor([False, False, True, True, True, True]),
        # The third family is globally empty; the last member of family 1 is empty.
        action_loss_weighted_valid_cells_pool=torch.tensor(
            [
                [False, False, False],
                [False, False, False],
                [True, False, False],
                [True, False, False],
                [False, True, False],
                [False, True, False],
            ]
        ),
    )


def _batch(core, dtype, *, masked=True):
    geo = core.spec.geometry
    generator = torch.Generator().manual_seed(712)
    batch = {
        "video": torch.randn(6, geo.latent_channels, *geo.latent_grid, generator=generator).to(dtype),
        "action": torch.randn(6, geo.action_horizon, geo.action_dim, generator=generator).to(dtype),
    }
    if not masked:
        return batch
    batch.update(_action_batch(geo.action_horizon))
    spatial, _, _ = _expected_masks()
    pixel = spatial.repeat_interleave(geo.vae_spatial_stride, 1).repeat_interleave(geo.vae_spatial_stride, 2)
    # One bad source pixel invalidates a latent cell and its entire DiT patch.
    pixel[1, : geo.vae_spatial_stride, : geo.vae_spatial_stride] = True
    pixel[1, 0, 0] = False
    batch["video_spatial_valid_mask"] = pixel
    padded = torch.zeros(6, 9, dtype=torch.bool)
    padded[0, 1:5] = True
    padded[1, 1:4] = True  # Partially padded groups still count.
    padded[3, 5:] = True
    padded[5] = True
    batch["image_is_pad"] = padded
    return batch


def _expected_masks():
    """Literal canvas/temporal expectations, independent of pooling code."""
    spatial = torch.ones(6, 4, 6, dtype=torch.bool)
    spatial[0, :, -2:] = False
    spatial[1, 0, 0] = False
    spatial[2] = False
    spatial[4, :, :2] = False
    tokens = torch.tensor(
        [
            [True, True, False, True, True, False],
            [False, True, True, True, True, True],
            [False, False, False, False, False, False],
            [True, True, True, True, True, True],
            [False, True, True, False, True, True],
            [True, True, True, True, True, True],
        ]
    )
    future = torch.tensor([[False, True], [True, True], [True, True], [True, False], [True, True], [False, False]])
    return spatial, tokens, future


def _valid_action(batch, like):
    valid = torch.ones_like(like, dtype=torch.bool)
    if "action_mask" in batch:
        valid &= batch["action_mask"]
    if "action_is_pad" in batch:
        valid &= ~batch["action_is_pad"][:, :, None]
    if "action_dim_is_pad" in batch:
        valid &= ~batch["action_dim_is_pad"][:, None, :]
    return valid


def _patch_coordinates(clean, spec):
    """Use explicit coordinates to check unfold's channel/patch/frame order."""
    ph, pw = spec.geometry.patch_size[1:]
    patches = []
    for frame in range(3, clean.shape[2]):
        for row in range(0, clean.shape[3], ph):
            for col in range(0, clean.shape[4], pw):
                current = clean[:, :, frame, row : row + ph, col : col + pw]
                previous = clean[:, :, frame - 1, row : row + ph, col : col + pw]
                patches.append((current - previous).flatten(1))
    return torch.stack(patches, 1)


def _assert_close(actual, expected):
    # All reductions promote to fp32; bf16 gradients are compared after casting.
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize(
    ("masked", "vlm_width"),
    (
        pytest.param(False, None, id="unmasked_t5"),
        pytest.param(True, None, id="padded_t5"),
        pytest.param(True, 20, id="padded_cached_vlm"),
    ),
)
@pytest.mark.parametrize("num_steps", (1, 100))
def test_joint_training_matches_community_through_adamw(community, tmp_path, masked, vlm_width, num_steps):
    """Both native training entries use the same encoded batch, weights and RNG."""
    from test_arch_internw0_delta_parity import build_legacy
    from wam.model.world_action_model import WAM
    from wam.training.checkpoint import save_wam_checkpoint

    spec = _tiny_spec(action_horizon=8, action_vlm_context_width=vlm_width)
    geo = spec.geometry
    proprio_spec = spec.condition("proprio")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(712)
        legacy = build_legacy(spec)
        source = WAM(
            legacy.video,
            legacy.action,
            legacy.mot,
            vae=SimpleNamespace(temporal_downsample_factor=geo.vae_temporal_stride),
            text_dim=spec.condition("text").width,
            proprio_dim=proprio_spec.source_width,
            video_train_shift=6.0,
            action_train_shift=1.0,
            loss_lambda_video=0.5,
            loss_lambda_action=1.0,
            future_delta={
                "enabled": True,
                "num_tokens": geo.tokens_per_frame,
                "num_frames": 9,
                "action_video_freq_ratio": 1,
                "loss_weight": 0.5,
                "semantic_alignment": {
                    "enabled": True,
                    "student_layer": 8,
                    "teacher_layer": 20,
                    "max_sigma": 0.5,
                    "loss_weight": 0.1,
                },
            },
        ).train()
        reference_modules = {"mot": source.mot, "proprio_encoder": source.proprio_encoder}
        if vlm_width is not None:
            source.action_expert.configure_vlm_conditioning(context_dim=vlm_width)
            source.understanding = SimpleNamespace(train_vlm=False, adapter_state_dict=dict)
            source.action_proprio_encoder = type(source.proprio_encoder)(proprio_spec.source_width, vlm_width)
            reference_modules["action_proprio_encoder"] = source.action_proprio_encoder
        with torch.no_grad():
            source.proprio_encoder.type_embedding.normal_()
            if vlm_width is not None:
                source.action_proprio_encoder.type_embedding.normal_()
        core = InternW0DeltaArchModel.build_core(spec)
        model = InternW0DeltaArchModel(
            InternW0DeltaConfig(dtype="float32", action_vlm_context_width=vlm_width),
            core,
            vae=nn.Identity(),
            image_encoder=None,
        ).train()
        path = tmp_path / "source.pt"
        save_wam_checkpoint(source, path, step=12)
        assert model.load_pretrained(path) == 12

        sample = _batch(core, torch.float32, masked=masked)
        video = sample.pop("video")
        sample.update(
            video_latents=video[:, :, 2:].contiguous(),
            video_shape=(3, 9, geo.frame_height, geo.frame_width),
            memory_video_anchor_latents=video[:, :, :1],
            memory_video_recent_latents=video[:, :, 1:2],
            context=torch.randn(6, 5, spec.condition("text").width),
            context_mask=torch.ones(6, 5, dtype=torch.bool),
            proprio=torch.randn(6, 2, proprio_spec.source_width),
        )
        if masked:
            sample["context_mask"][1::2, 2:] = False
            sample["memory_video_anchor_is_pad"] = torch.tensor([[False], [True], [False], [False], [False], [True]])
            sample["memory_video_recent_is_pad"] = torch.tensor([[True], [False], [False], [False], [True], [True]])
            sample["proprio_dim_is_pad"] = sample["proprio"][:, 0, :] < -0.5
        if vlm_width is not None:
            sample["vlm_context_cache"] = torch.randn(6, 7, vlm_width)
            sample["vlm_mask_cache"] = torch.ones(6, 7, dtype=torch.bool)
            sample["vlm_mask_cache"][::2, 4:] = False
            sample["vlm_mask_cache"][1] = False
            sample["vlm_cache_hit_mask"] = torch.ones(6, dtype=torch.bool)

    optimizers = [
        torch.optim.AdamW(side.parameters(), lr=5e-5, weight_decay=0.01, foreach=False) for side in (source, core)
    ]
    entry_orders = [[], []]
    entry_grad_hooks = []
    reference_params = internw0_delta_to_arch(
        {key: dict(module.named_parameters()) for key, module in reference_modules.items()}
    )
    entry_modules = ("time_embedding.", "time_projection.", "context_embedding.", "patch_embedding.", "action_encoder.")
    for order, named in zip(entry_orders, (reference_params, dict(core.named_parameters())), strict=True):
        for name, param in named.items():
            if param.requires_grad and (
                name == "blocks.video.future_delta_queries"
                or name.removeprefix("blocks.video.").removeprefix("blocks.action.").startswith(entry_modules)
            ):
                entry_grad_hooks.append(param.register_hook(lambda _, name=name, order=order: order.append(name)))
    records = []
    for step in range(num_steps):
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        # Step zero opens the semantic gate; later steps exercise fresh noise/t.
        torch.manual_seed(2 + step)
        reference, expected = community.losses.frame_training_loss(source, sample)
        rng_after = torch.random.get_rng_state()
        torch.manual_seed(2 + step)
        actual, metrics = model(sample)
        assert torch.equal(torch.random.get_rng_state(), rng_after)
        # The community metrics include lambda; arch exposes pre-lambda terms.
        if step == 0:
            assert expected["loss_semantic_future"] > 0
        community_names = ("loss_video", "loss_action", "loss_future_delta", "loss_semantic_future")
        for community_name, name, coeff in zip(community_names, TERMS, LAMBDAS, strict=True):
            _assert_close(metrics[f"loss_{name}"] * coeff, expected[community_name])
        _assert_close(actual, reference)

        reference.backward()
        actual.backward()
        if step == 0:
            for handle in entry_grad_hooks:
                handle.remove()
            assert entry_orders[0] == entry_orders[1]
        reference_grads = internw0_delta_to_arch(
            {
                key: {name: param.grad for name, param in module.named_parameters()}
                for key, module in reference_modules.items()
            }
        )
        assert set(reference_grads) == set(dict(core.named_parameters()))
        for name, parameter in core.named_parameters():
            torch.testing.assert_close(parameter.grad, reference_grads[name], rtol=2e-5, atol=2e-7, msg=name)
        for name in (
            "blocks.video.future_delta_queries",
            "condition_encoders.proprio.bias",
            "condition_encoders.proprio.type_embedding",
        ):
            assert reference_grads[name].abs().sum() > 0
        if vlm_width is not None:
            assert reference_grads["condition_encoders.action_proprio.bias"].abs().sum() > 0
            assert reference_grads["condition_encoders.action_proprio.type_embedding"].abs().sum() > 0
            assert not core.blocks["action"].context_embedding["text"][0].weight.requires_grad

        for optimizer in optimizers:
            optimizer.step()
        reference_state = internw0_delta_to_arch(
            {key: module.state_dict() for key, module in reference_modules.items()}
        )
        for name, parameter in core.named_parameters():
            torch.testing.assert_close(parameter, reference_state[name], rtol=2e-5, atol=2e-7, msg=name)
        records.append(
            {
                "step": step,
                "reference_loss": float(reference.detach()),
                "arch_loss": float(actual.detach()),
                "reference_terms": {key: float(expected[key].detach()) for key in community_names},
                "arch_weighted_terms": {
                    key: float(metrics[f"loss_{name}"].detach()) * coeff
                    for key, name, coeff in zip(community_names, TERMS, LAMBDAS, strict=True)
                },
                "max_parameter_abs_diff": max(
                    float((parameter.detach() - reference_state[name]).abs().max())
                    for name, parameter in core.named_parameters()
                ),
            }
        )
        if num_steps > 1 and (step + 1) % 20 == 0:
            print(f"CPU fp32 parity: masked={masked}, vlm={vlm_width}, {step + 1}/{num_steps} steps", flush=True)
    report_root = os.environ.get("INTERNW0_DELTA_PARITY_REPORT_DIR")
    if report_root:
        output = Path(report_root)
        output.mkdir(parents=True, exist_ok=True)
        label = "padded_cached_vlm" if vlm_width is not None else ("padded_t5" if masked else "unmasked_t5")
        (output / f"cpu_fp32_{label}_{num_steps}step.json").write_text(
            json.dumps(
                {
                    "source_root": str(Path(community.losses.__file__).resolve().parents[2]),
                    "batch_size": 6,
                    "precision": "float32",
                    "device": "cpu",
                    "scope": "synthetic tiny model with cached conditions, not a public checkpoint or real batch",
                    "records": records,
                },
                indent=2,
            )
            + "\n"
        )


def test_internw0_joint_checkpointing_preserves_loss_and_gradients(monkeypatch):
    spec = _tiny_spec()
    monkeypatch.setattr(InternW0DeltaConfig, "build_spec", lambda self: spec)
    monkeypatch.setattr(
        InternW0DeltaArchModel, "build_towers",
        classmethod(lambda cls, config, spec: {"vae": nn.Identity(), "image_encoder": None}),
    )
    model = InternW0DeltaArchModel.from_pretrained(InternW0DeltaConfig(dtype="float32"))
    checkpointed_model = InternW0DeltaArchModel.from_pretrained(
        InternW0DeltaConfig(dtype="float32", mot_checkpoint_mixed_attn=True)
    )
    checkpointed_model.load_state_dict(model.state_dict(), strict=True)
    assert checkpointed_model.core.engine.checkpoint_joint_attention
    assert checkpointed_model.core.engine.checkpoint_post_attn_streams == {"video", "action"}
    sample = _batch(model.core, torch.float32, masked=False)
    video = sample.pop("video")
    sample.update(
        video_latents=video[:, :, 2:].contiguous(),
        video_shape=(3, 9, spec.geometry.frame_height, spec.geometry.frame_width),
        memory_video_anchor_latents=video[:, :, :1],
        memory_video_recent_latents=video[:, :, 1:2],
        context=torch.randn(6, 5, spec.condition("text").width),
        context_mask=torch.ones(6, 5, dtype=torch.bool),
        proprio=torch.randn(6, 2, spec.condition("proprio").source_width),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        eager, _ = model(sample, iteration=0)
        eager.backward()
        gradients = {
            name: parameter.grad.clone()
            for name, parameter in model.named_parameters() if parameter.grad is not None
        }
        torch.manual_seed(17)
        checkpointed, _ = checkpointed_model(sample, iteration=0)
        checkpointed.backward()
    torch.testing.assert_close(checkpointed, eager, rtol=0, atol=0)
    for name, parameter in checkpointed_model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(parameter.grad, gradients[name], rtol=0, atol=0)


def test_fp32_norm_clips_bf16_gradients_before_master_update():
    from loongforge.embodied.train.trainers.supervised.finetune_trainer import FinetuneTrainer
    from loongforge.embodied.train.training_args import TrainingArgs, build_arg_parser

    model = nn.Linear(3, 2).to(dtype=torch.bfloat16)
    model.weight.grad = torch.tensor([[0.5, -0.6, 0.7], [0.2, 0.4, -0.9]], dtype=torch.bfloat16)
    model.bias.grad = torch.tensor([0.3, -0.8], dtype=torch.bfloat16)
    original = [parameter.grad.clone() for parameter in model.parameters()]
    expected_norm = sum(gradient.float().norm(2).square() for gradient in original).sqrt()
    coefficient = (1.0 / (expected_norm + 1e-6)).clamp(max=1)
    expected = [gradient.mul_(coefficient) for gradient in original]
    parsed = vars(build_arg_parser().parse_args(["--grad-clip-in-fp32"]))
    parsed.pop("overrides")
    trainer = SimpleNamespace(model=model, optimizer=None, training_args=TrainingArgs(**parsed))
    actual_norm = FinetuneTrainer._clip_gradients(trainer, 1.0)
    assert actual_norm == float(expected_norm)
    for parameter, gradient in zip(model.parameters(), expected, strict=True):
        torch.testing.assert_close(parameter.grad, gradient, rtol=0, atol=0)


def test_cached_action_vlm_requires_materialized_context_for_partial_hit():
    spec = _tiny_spec(action_vlm_context_width=20)
    core = InternW0DeltaArchModel.build_core(spec)
    model = InternW0DeltaArchModel(InternW0DeltaConfig(dtype="float32"), core, vae=nn.Identity(), image_encoder=None)
    sample = _batch(core, torch.float32)
    video = sample.pop("video")
    sample.update(
        video_latents=video[:, :, 2:],
        memory_video_anchor_latents=video[:, :, :1],
        memory_video_recent_latents=video[:, :, 1:2],
        vlm_cache_hit_mask=torch.tensor([True, False, True, False, True, False]),
    )
    with pytest.raises(KeyError, match="vlm_context_cache"):
        model.encode_batch(sample)


@pytest.mark.parametrize("configured", (False, True), ids=("provider", "yaml"))
def test_base_recipe_defaults_have_four_terms_and_community_timestep_scale(configured):
    if configured:
        doc = OmegaConf.to_container(
            OmegaConf.load(REPO / "configs/models/embodied/arch/internw0_delta.yaml"), resolve=True
        )
        assert set(doc["model"]["heads"]) == set(TERMS)
        assert doc["data"]["num_video_frames"] == 9
        spec = InternW0DeltaConfig(**doc["model"]).build_spec()
    else:
        spec = InternW0DeltaConfig().build_spec()
    assert tuple(h.name for h in spec.heads) == TERMS
    assert tuple(loss_spec.name for loss_spec in spec.losses) == TERMS
    assert tuple(loss_spec.weight_at(0) for loss_spec in spec.losses) == LAMBDAS
    assert spec.head("semantic_future").source.layer == 8
    assert spec.head("future_delta").impl.impl is build_flow_head
    assert spec.head("future_delta").impl.params["form"] == "norm_linear"
    assert spec.stream("video").token_timestep.clean_prefix == 3
    assert spec.stream("video").num_layers >= 21
    assert spec.diffusion.schedule.num_train_timesteps == 1000, (
        "community configs/model/wam.yaml sets both schedulers to 1000; "
        "RectifiedFlow's generic default of 1 changes t, bsmntw and semantic gating"
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_real_from_pretrained_selects_the_specialized_core(monkeypatch, dtype):
    tiny = _tiny_spec()
    config = InternW0DeltaConfig(dtype=str(dtype).split(".")[-1])
    tower_calls = []
    vae = nn.Linear(1, 1).requires_grad_(False)

    def towers(cls, cfg, spec):
        tower_calls.append((cls, cfg, spec))
        return {"vae": vae, "image_encoder": None}

    monkeypatch.setattr(InternW0DeltaConfig, "build_spec", lambda self: tiny)
    monkeypatch.setattr(InternW0DeltaArchModel, "build_towers", classmethod(towers))
    # Neither from_pretrained nor build_core is replaced.
    model = InternW0DeltaArchModel.from_pretrained(config)
    assert tower_calls == [(InternW0DeltaArchModel, config, tiny)]
    assert type(model.core) is InternW0DeltaWorldModel
    assert isinstance(model.core.heads["future_delta"], NormLinearHead)
    assert set(model.core.heads) == set(TERMS)
    assert model.core.captures["video"] == (8, 20)
    assert model.core.spec is tiny
    assert model.vae is vae and model.image_encoder is None
    assert all(p.dtype == dtype for p in model.parameters())
    assert any(p.requires_grad for p in model.core.parameters())
    geo = tiny.geometry
    assert model.core.layout.range_of("video").length == (geo.padded_seq_len + geo.tokens_per_frame)
    # At frame one the phase equals the quantized frequency base. The second
    # temporal base for head_dim=8 is 1 / 10000**0.5.
    phase = torch.tensor(0.01, dtype=dtype).double()
    expected = torch.polar(torch.ones_like(phase), phase)
    torch.testing.assert_close(model.core.blocks["video"]._freqs[geo.tokens_per_frame, 0, 1], expected, rtol=0, atol=0)


def test_proprio_padding_preserves_the_current_frame_stride(core):
    """The strided input selects the community's BF16 Linear operation."""
    model = InternW0DeltaArchModel(
        InternW0DeltaConfig(dtype="bfloat16"), core, vae=nn.Identity(), image_encoder=None,
    )
    batch = _batch(core, torch.bfloat16)
    video = batch.pop("video")
    proprio = torch.randn(6, 3, core.spec.condition("proprio").source_width)
    dim_pad = proprio[:, 0] < -0.5
    batch.update(
        video_latents=video[:, :, 2:],
        memory_video_anchor_latents=video[:, :, :1],
        memory_video_recent_latents=video[:, :, 1:2],
        context=torch.zeros(6, 5, core.spec.condition("text").width),
        proprio=proprio,
        proprio_dim_is_pad=dim_pad,
    )
    expected = proprio.to(torch.bfloat16).masked_fill(dim_pad[:, None, :], 0.0)[:, 0, :]
    torch.testing.assert_close(model.encode_batch(batch)["proprio"], expected, check_stride=True)


@pytest.mark.parametrize(
    "kwargs,match",
    (
        (dict(depth=20), "layer 20"),
        (dict(clean_prefix=1), "clean_prefix=3"),
        (dict(clean_prefix=2), "clean_prefix=3"),
    ),
)
def test_spec_rejects_incompatible_capture_or_clean_prefix(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _tiny_spec(**kwargs)


def test_core_checks_explicit_spec_before_allocating_parameters():
    spec = _tiny_spec()
    group = spec.attention_groups[0]
    video, action = group.streams
    video = replace(video, token_timestep=replace(video.token_timestep, clean_prefix=2))
    spec = replace(spec, attention_groups=(replace(group, streams=(video, action)),))
    with patch.object(WorldModel, "__init__", side_effect=AssertionError("invalid core must not allocate")):
        with pytest.raises(ValueError, match="clean_prefix=3"):
            _build_core(spec)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("masked", (False, True), ids=("unmasked", "canvas_and_padding"))
def test_window_rng_runtime_shapes_masks_and_patch_order(core, dtype, masked):
    batch = _batch(core, dtype, masked=masked)
    before = {key: value.clone() for key, value in batch.items()}
    valid_action = _valid_action(batch, batch["action"])
    spatial, tokens, future = _expected_masks()
    if not masked:
        spatial = torch.ones_like(spatial)
        tokens = torch.ones_like(tokens)
        future = torch.ones_like(future)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(718)
        expected_window_noise = torch.randn_like(batch["video"][:, :, 2:].contiguous())
        torch.rand(6, dtype=torch.float32)
        expected_action_noise = torch.randn_like(batch["action"])
        torch.rand(6, dtype=torch.float32)
        final_rng = torch.get_rng_state()
        torch.manual_seed(718)
        draw = core.draw(batch)
        assert torch.equal(torch.get_rng_state(), final_rng)
        runtime = core.add_noise(batch, draw)
        assert torch.equal(torch.get_rng_state(), final_rng), "add_noise must draw nothing"
    expected_window_noise.masked_fill_(~spatial[:, None, None], 0)
    expected_action_noise.masked_fill_(~valid_action, 0)
    torch.testing.assert_close(draw.noise["video"][:, :, 2:], expected_window_noise, rtol=0, atol=0)
    torch.testing.assert_close(draw.noise["action"], expected_action_noise, rtol=0, atol=0)
    assert not draw.noise["video"][:, :, :2].any()
    assert draw.noise["video"][0, :, 2].abs().sum() > 0
    clean = batch["video"].masked_fill(~spatial[:, None, None], 0)
    torch.testing.assert_close(runtime.noised["video"][:, :, :3], clean[:, :, :3], rtol=0, atol=0)
    assert not torch.equal(runtime.noised["video"][0, :, 3:], clean[0, :, 3:])
    assert runtime.targets["video"].shape == batch["video"].shape
    assert not runtime.targets["video"][:, :, :2].any()
    assert runtime.targets["action"].shape == batch["action"].shape
    assert runtime.loss_valid["video"].shape == (6, 2, 2, 4, 6)
    expected_video_valid = (future[:, None, :, None, None] & spatial[:, None, None]).expand(6, 2, 2, 4, 6)
    assert torch.equal(runtime.loss_valid["video"], expected_video_valid)
    assert torch.equal(runtime.loss_valid["action"], valid_action)
    assert torch.equal(runtime.loss_valid["future_delta"], (future[:, :, None] & tokens[:, None]).reshape(6, 12))
    torch.testing.assert_close(runtime.targets["future_delta"], _patch_coordinates(clean, core.spec), rtol=0, atol=0)
    assert runtime.targets["future_delta"].shape == (6, 12, 8)
    assert not torch.equal(runtime.targets["future_delta"][0, :6], runtime.targets["future_delta"][0, 6:])
    for key in ("video", "action"):
        assert runtime.noised[key].dtype == dtype
        assert draw.model_timesteps[key].shape == (6,)
        assert draw.model_timesteps[key].dtype == dtype
        assert torch.equal(draw.sigma[key], draw.model_timesteps[key] / 1000)
    assert not runtime.noised["video"].masked_select((~spatial[:, None, None]).expand_as(runtime.noised["video"])).any()
    assert (
        not runtime.targets["video"].masked_select((~spatial[:, None, None]).expand_as(runtime.targets["video"])).any()
    )
    assert not runtime.noised["action"][~valid_action].any()
    assert not runtime.targets["action"][~valid_action].any()
    for key in before:
        assert torch.equal(before[key], batch[key]), f"mutated input {key}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("masked", (False, True))
def test_window_draw_and_noising_match_real_community_schedulers(core, community, dtype, masked):
    batch = _batch(core, dtype, masked=masked)
    scheduler = community.scheduler.WanContinuousFlowMatchScheduler
    video_schedule = scheduler(num_train_timesteps=1000, shift=6.0)
    action_schedule = scheduler(num_train_timesteps=1000, shift=1.0)
    spatial, token_mask = community.losses._latent_and_token_spatial_valid_masks(
        batch.get("video_spatial_valid_mask"),
        latents=batch["video"][:, :, 2:],
        patch_size=core.spec.geometry.patch_size,
    )
    if masked:
        expected_spatial, expected_tokens, _ = _expected_masks()
        assert torch.equal(spatial, expected_spatial)
        assert torch.equal(token_mask, expected_tokens)
    clean = batch["video"].clone()
    if spatial is not None:
        clean.masked_fill_(~spatial[:, None, None], 0)
    window = clean[:, :, 2:].contiguous()
    valid = _valid_action(batch, batch["action"])
    action = batch["action"].masked_fill(~valid, 0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(981)
        epsilon = torch.randn_like(window)
        if spatial is not None:
            epsilon.masked_fill_(~spatial[:, None, None], 0)
        t_video = video_schedule.sample_training_t(6, window.device, dtype)
        epsilon_action = torch.randn_like(action).masked_fill(~valid, 0)
        t_action = action_schedule.sample_training_t(6, action.device, dtype)
        final_rng = torch.get_rng_state()
        torch.manual_seed(981)
        draw = core.draw(batch)
        runtime = core.add_noise(batch, draw)
        assert torch.equal(torch.get_rng_state(), final_rng)
    for name, t in (("video", t_video), ("action", t_action)):
        torch.testing.assert_close(draw.model_timesteps[name], t, rtol=0, atol=0)
        torch.testing.assert_close(draw.sigma[name], t / 1000, rtol=0, atol=0)
        source_schedule = video_schedule if name == "video" else action_schedule
        term = core.spec.losses[0 if name == "video" else 1]
        _assert_close(
            term.weight_of(t, sampler=core.spec.diffusion.sampler_for(name), num_train_timesteps=1000),
            source_schedule.training_weight(t),
        )
    torch.testing.assert_close(draw.noise["video"][:, :, 2:], epsilon, rtol=0, atol=0)
    torch.testing.assert_close(draw.noise["action"], epsilon_action, rtol=0, atol=0)
    expected_window = video_schedule.add_noise(window, epsilon, t_video)
    expected_window[:, :, :1] = window[:, :, :1]
    expected_target = video_schedule.training_target(window, epsilon, t_video)
    torch.testing.assert_close(
        runtime.noised["video"], torch.cat((clean[:, :, :2], expected_window), 2), rtol=0, atol=0
    )
    torch.testing.assert_close(runtime.targets["video"][:, :, 2:], expected_target, rtol=0, atol=0)
    torch.testing.assert_close(
        runtime.noised["action"],
        action_schedule.add_noise(action, epsilon_action, t_action).masked_fill(~valid, 0),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        runtime.targets["action"],
        action_schedule.training_target(action, epsilon_action, t_action).masked_fill(~valid, 0),
        rtol=0,
        atol=0,
    )


def _replay(core, dtype):
    batch = _batch(core, dtype)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        runtime = core.add_noise(batch, core.draw(batch))
        real = core.spec.geometry.video_seq_len
        count = core.spec.geometry.tokens_per_frame
        width = core.spec.stream("video").residual_width
        student = torch.randn(6, real + count, width, dtype=dtype, requires_grad=True)
        teacher = torch.randn_like(student, requires_grad=True)
        output = EngineOutput(
            states={},
            captured={
                ("video", 8): student,
                ("video", 20): teacher,
                ("video", 19): -teacher,  # A distinct decoy capture.
            },
        )
        predictions = {
            "video_flow": torch.randn_like(runtime.targets["video"], requires_grad=True),
            "action_flow": torch.randn_like(runtime.targets["action"], requires_grad=True),
            "future_delta": torch.randn_like(runtime.targets["future_delta"], requires_grad=True),
            "semantic_future": core.heads["semantic_future"](core.spec.head("semantic_future").source.resolve(output)),
        }
    runtime.model_timesteps = {
        "video": torch.tensor([500, 502, 500, 500, 499, 500], dtype=dtype),
        "action": torch.tensor([110, 330, 480, 650, 790, 920], dtype=dtype),
    }
    assert predictions["semantic_future"] is student
    return batch, runtime, output, predictions


def _source_action(community, prediction, target, t, batch):
    scheduler = community.scheduler.WanContinuousFlowMatchScheduler(1000, shift=1.0)
    return community.losses._frame_action_loss(
        SimpleNamespace(train_action_scheduler=scheduler),
        pred_action=prediction,
        target_action=target,
        timestep=t,
        **{key: batch.get(key) for key in ACTION_KEYS},
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_four_replayed_losses_and_each_prediction_gradient_match_source(core, community, dtype):
    batch, runtime, output, predictions = _replay(core, dtype)
    total, metrics = core.compute_losses(output, runtime, predictions, step=17, batch=batch)
    source_predictions = {name: p.detach().clone().requires_grad_() for name, p in predictions.items()}
    source_teacher = output.captured[("video", 20)].detach().clone().requires_grad_()
    spatial, tokens, future = _expected_masks()
    scheduler = community.scheduler.WanContinuousFlowMatchScheduler(1000, shift=6.0)
    model = SimpleNamespace(train_video_scheduler=scheduler, vae=SimpleNamespace(temporal_downsample_factor=4))
    count = core.spec.geometry.tokens_per_frame
    real = core.spec.geometry.video_seq_len
    valid_semantic = ((runtime.model_timesteps["video"].float() <= 500) & future[:, -1])[:, None] & tokens
    reference = (
        community.losses._frame_video_loss(
            model,
            pred_video=source_predictions["video_flow"][:, :, 3:],
            target_video=runtime.targets["video"][:, :, 3:],
            image_is_pad=batch["image_is_pad"],
            latent_spatial_valid_mask=spatial,
            timestep=runtime.model_timesteps["video"],
        ),
        _source_action(
            community,
            source_predictions["action_flow"],
            runtime.targets["action"],
            runtime.model_timesteps["action"],
            batch,
        ),
        community.losses._frame_future_delta_loss(
            pred_future_delta=source_predictions["future_delta"],
            target_future_delta=runtime.targets["future_delta"],
            valid=(future[:, :, None] & tokens[:, None]).reshape(6, -1),
        ),
        community.losses._frame_semantic_future_loss(
            student_hidden=source_predictions["semantic_future"][:, real:],
            teacher_hidden=source_teacher[:, real - count : real].detach(),
            valid=valid_semantic,
        ),
    )
    reference_total = 0.5 * reference[0] + reference[1] + 0.5 * reference[2] + 0.1 * reference[3]
    _assert_close(total, reference_total)
    for name, coefficient, expected in zip(TERMS, LAMBDAS, reference):
        _assert_close(metrics[f"loss_{name}"], expected)
        assert not metrics[f"loss_{name}"].requires_grad
        assert metrics[f"{name}/weight"] == coefficient
        single = replace(core.spec, losses=tuple(loss_spec for loss_spec in core.spec.losses if loss_spec.name == name))
        with patch.object(core, "spec", single):
            term, _ = core.compute_losses(output, runtime, predictions, step=17, batch=batch)
        _assert_close(term, coefficient * expected)
        (actual_grad,) = torch.autograd.grad(term, predictions[name], retain_graph=True)
        (expected_grad,) = torch.autograd.grad(coefficient * expected, source_predictions[name], retain_graph=True)
        _assert_close(actual_grad, expected_grad)
        assert torch.isfinite(actual_grad).all()
    all_grads = torch.autograd.grad(total, tuple(predictions.values()), retain_graph=True)
    ref_grads = torch.autograd.grad(reference_total, tuple(source_predictions.values()), retain_graph=True)
    for actual, expected in zip(all_grads, ref_grads):
        _assert_close(actual, expected)
    assert torch.autograd.grad(total, output.captured[("video", 20)], allow_unused=True) == (None,)
    assert torch.autograd.grad(reference_total, source_teacher, allow_unused=True) == (None,)
    assert not all_grads[0][:, :, :3].any()
    assert not all_grads[1][~runtime.loss_valid["action"]].any()
    assert not all_grads[2][~runtime.loss_valid["future_delta"]].any()
    assert not all_grads[3][:, :real].any()
    assert not all_grads[3][:, real:][~valid_semantic].any()
    assert all_grads[3][0, real:].abs().sum() > 0
    assert not all_grads[3][1].any(), "t=502 must be inactive, while t=500 is active"


@pytest.mark.parametrize("timestep,expected", ((500, 1.5), (502, 0.0)))
def test_semantic_last_real_frame_detach_space_time_gate_and_empty_grad(core, timestep, expected):
    batch, runtime, output, predictions = _replay(core, torch.float32)
    student = predictions["semantic_future"]
    teacher = output.captured[("video", 20)]
    real = core.spec.geometry.video_seq_len
    count = core.spec.geometry.tokens_per_frame
    with torch.no_grad():
        student.zero_()
        student[:, :, 0] = 1
        # All non-final-real frames and the teacher's delta segment are decoys.
        teacher.copy_(student)
        teacher[:, real - count : real] = 0
        teacher[:, real - count : real, 1] = 1
        teacher[4, real - count : real] = 0
        teacher[4, real - count : real, 0] = -1
    runtime.model_timesteps["video"].fill_(timestep)
    # Keep row 1 gated out independently of the canvas and final-frame mask.
    runtime.model_timesteps["video"][1] = 502
    single = replace(core.spec, losses=(core.spec.losses[-1],))
    with patch.object(core, "spec", single):
        total, metrics = core.compute_losses(output, runtime, predictions, step=0, batch=batch)
    _assert_close(metrics["loss_semantic_future"], torch.tensor(expected))
    _assert_close(total, torch.tensor(expected * 0.1))
    grad, detached_grad = torch.autograd.grad(total, (student, teacher), allow_unused=True)
    assert detached_grad is None
    assert not grad[:, :real].any()
    if timestep == 500:
        # Four valid tokens in each of rows 0 and 4; only row 0 has a tangent.
        expected_grad = torch.zeros_like(grad)
        expected_grad[0, real:, 1] = torch.tensor([-0.0125, -0.0125, 0, -0.0125, -0.0125, 0])
        _assert_close(grad, expected_grad)
    else:
        assert total.requires_grad and not grad.any() and torch.isfinite(grad).all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_future_delta_head_loads_source_parameters_predictions_and_gradients(core, community, dtype):
    spec = core.spec
    stream, geo = spec.stream("video"), spec.geometry
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(18)
        legacy = community.video.WanVideoDiT(
            hidden_dim=stream.residual_width,
            in_dim=geo.latent_channels,
            ffn_dim=stream.ffn_width,
            out_dim=geo.latent_channels,
            text_dim=24,
            freq_dim=stream.timestep_embed_width,
            eps=1e-6,
            patch_size=tuple(geo.patch_size),
            num_heads=stream.num_heads,
            attn_head_dim=stream.head_dim,
            num_layers=stream.num_layers,
            has_image_input=False,
            seperated_timestep=True,
            fuse_vae_embedding_in_latents=True,
        ).to(dtype)
        legacy.configure_future_delta_queries(
            num_tokens=geo.tokens_per_frame,
            patch_dim=spec.head("future_delta").output_width,
            num_future_delta_frames=geo.latent_grid[0] - 3,
        )
        head = copy.deepcopy(core.heads["future_delta"]).to(dtype)
        state = {
            f"{name}.{key}": value
            for name, module in (("norm", legacy.future_delta_head[0]), ("head", legacy.future_delta_head[1]))
            for key, value in module.state_dict().items()
        }
        report = head.load_state_dict(state, strict=True)
        assert not report.missing_keys and not report.unexpected_keys
        assert head.output_groups == 2
        assert head.head.out_features == 2 * spec.head("future_delta").output_width
        hidden = torch.randn(
            2, geo.video_seq_len + geo.tokens_per_frame, stream.residual_width, dtype=dtype, requires_grad=True
        )
        source_hidden = hidden.detach().clone().requires_grad_()
        actual = head(hidden)
        expected = legacy.predict_future_delta(
            source_hidden,
            {"meta": {"real_video_seq_len": geo.video_seq_len, "num_future_delta_tokens": geo.tokens_per_frame}},
        )
        assert actual.shape == (2, 2 * geo.tokens_per_frame, 8)
        _assert_close(actual, expected)
        cotangent = torch.randn_like(actual)
        native_grads = torch.autograd.grad((actual * cotangent).sum(), (hidden, *head.parameters()))
        source_grads = torch.autograd.grad(
            (expected * cotangent).sum(), (source_hidden, *legacy.future_delta_head.parameters())
        )
        for native, source in zip(native_grads, source_grads):
            _assert_close(native, source)
        assert not native_grads[0][:, : geo.video_seq_len].any()
        assert native_grads[0][:, geo.video_seq_len :].abs().sum() > 0


def test_missing_delta_segment_and_unexpected_head_modulation_fail_explicitly(core):
    geo = core.spec.geometry
    head = core.heads["future_delta"]
    width = core.spec.stream("video").residual_width
    with pytest.raises(ValueError, match="future_delta.*needs tokens"):
        head(torch.zeros(2, geo.video_seq_len, width))
    with pytest.raises(ValueError, match="future_delta.*consumes the hidden state"):
        head(torch.zeros(2, geo.video_seq_len + geo.tokens_per_frame, width + 1))
    full = torch.zeros(2, geo.video_seq_len + geo.tokens_per_frame, width)
    with pytest.raises(ValueError, match="timestep"):
        head(full, timestep_embedding=torch.zeros(2, width))
    batch, runtime, output, predictions = _replay(core, torch.float32)
    predictions["semantic_future"] = predictions["semantic_future"][:, : geo.video_seq_len]
    with pytest.raises(ValueError, match="delta"):
        core.compute_losses(output, runtime, predictions, step=0, batch=batch)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "mode", ("legacy", "dimension", "source_override", "policy", "multi_pool", "pool_only", "empty")
)
def test_action_masks_weights_families_and_empty_cells_match_real_source(core, community, dtype, mode):
    batch = _action_batch()
    if mode in ("legacy", "dimension", "source_override"):
        batch.pop("action_loss_weighted_valid_cells")
        batch.pop("action_loss_weighted_valid_cells_pool")
    if mode == "legacy":
        batch.pop("action_dim_loss_weight")
        batch.pop("action_loss_weight")
    if mode == "dimension":
        batch.pop("action_loss_weight")
    if mode == "policy":
        batch.pop("action_loss_weighted_valid_cells_pool")
    if mode == "pool_only":
        batch.pop("action_loss_weighted_valid_cells")
    if mode == "empty":
        batch["action_mask"] = torch.zeros(6, 3, 3, dtype=torch.bool)
    data = _batch(core, dtype)
    prediction = (data["action"] + 0.75).detach().requires_grad_()
    source_prediction = prediction.detach().clone().requires_grad_()
    target = data["action"]
    t = torch.tensor([100, 250, 400, 600, 750, 900], dtype=dtype)
    scheduler = community.scheduler.WanContinuousFlowMatchScheduler(1000, shift=1.0)
    weight = scheduler.training_weight(t)
    actual = _action_loss(prediction, target, weight, batch=batch)
    expected = _source_action(community, source_prediction, target, t, batch)
    _assert_close(actual, expected)
    (native_grad,) = torch.autograd.grad(actual, prediction)
    (source_grad,) = torch.autograd.grad(expected, source_prediction)
    _assert_close(native_grad, source_grad)
    assert not native_grad[~_valid_action(batch, target)].any()
    if mode == "empty":
        assert actual.item() == 0 and not native_grad.any()
    if mode == "multi_pool":
        merged = dict(batch)
        merged["action_loss_weighted_valid_cells_pool"] = batch["action_loss_weighted_valid_cells"][:, None]
        collapsed = _source_action(community, source_prediction, target, t, merged)
        assert not torch.isclose(actual, collapsed), "family pools must not collapse into one"


def test_legacy_nonunit_source_weight_replaces_dimension_weights():
    prediction = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]], requires_grad=True)
    batch = dict(
        action_dim_loss_weight=torch.tensor([[100.0, 0.5], [2.0, 5.0]]), action_loss_weight=torch.tensor([3.0, 1.0])
    )
    loss = _action_loss(prediction, torch.zeros_like(prediction), torch.ones(2), batch=batch)
    # Legacy row 0 is uniform * 3; unit-weight row 1 keeps canonical dimensions.
    _assert_close(loss, torch.tensor(28.25))
    (grad,) = torch.autograd.grad(loss, prediction)
    _assert_close(grad, torch.tensor([[[1.5, 3.0]], [[3.0, 10.0]]]))
    assert loss.item() != 101.0, "multiplying source and dimension weights changes the objective"


@pytest.mark.parametrize("pooled,expected", ((False, 2.0), (True, 4.0)))
def test_empty_action_rows_count_in_legacy_but_not_weighted_families(pooled, expected):
    prediction = torch.tensor([[[2.0]], [[100.0]]], requires_grad=True)
    batch = dict(
        action_mask=torch.tensor([[[True]], [[False]]]), action_loss_weighted_valid_cells=torch.full((2,), pooled)
    )
    loss = _action_loss(prediction, torch.zeros_like(prediction), torch.ones(2), batch=batch)
    _assert_close(loss, torch.tensor(expected))
    (grad,) = torch.autograd.grad(loss, prediction)
    _assert_close(grad, torch.tensor([[[expected]], [[0.0]]]))


@pytest.mark.parametrize(
    "key,value",
    (
        ("action_mask", torch.ones(6, 3, dtype=torch.bool)),
        ("action_is_pad", torch.zeros(6, 2, dtype=torch.bool)),
        ("action_dim_is_pad", torch.zeros(6, 2, dtype=torch.bool)),
        ("action_dim_loss_weight", torch.ones(6, 2)),
        ("action_loss_weight", torch.ones(5)),
        ("action_loss_weight", torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 1.0])),
        ("action_loss_weight", torch.full((6,), float("nan"))),
        ("action_loss_weight", torch.full((6,), float("inf"))),
        ("action_loss_weighted_valid_cells", torch.ones(5, dtype=torch.bool)),
        ("action_loss_weighted_valid_cells_pool", torch.zeros(6, 0, dtype=torch.bool)),
        ("action_loss_weighted_valid_cells_pool", torch.ones(6, 2, dtype=torch.bool)),
        ("action_loss_weighted_valid_cells_pool", torch.zeros(6, 3, dtype=torch.bool)),
    ),
)
def test_action_contract_rejects_bad_shapes_weights_and_pool_membership(key, value):
    batch = _action_batch()
    batch[key] = value
    prediction = torch.zeros(6, 3, 3)
    with pytest.raises(ValueError):
        _action_loss(prediction, prediction, torch.ones(6), batch=batch)


def test_runtime_rejects_rgb_padding_for_aggregate_instead_of_window(core):
    batch = _batch(core, torch.float32)
    batch["image_is_pad"] = torch.zeros(6, 17, dtype=torch.bool)
    with pytest.raises(ValueError, match="image_is_pad"):
        core.draw(batch)


def _action_loss(prediction, target, weight, **kwargs):
    error = MeanSquaredError().unreduced(prediction, target)
    return InternW0ActionLossReducer()(error, weight=weight, **kwargs)


def test_masked_mean_has_exact_value_gradient_empty_behavior_and_shape_check():
    element = torch.tensor([1.0, 9.0, 999.0], requires_grad=True)
    value = DistributedMaskedMean()(element, valid=torch.tensor([True, True, False]))
    _assert_close(value, torch.tensor(5.0))
    _assert_close(torch.autograd.grad(value, element)[0], torch.tensor([0.5, 0.5, 0.0]))
    empty = DistributedMaskedMean()(element, valid=torch.zeros(3, dtype=torch.bool))
    assert empty.requires_grad and empty.item() == 0
    assert not torch.autograd.grad(empty, element)[0].any()
    with pytest.raises(ValueError, match="shape"):
        DistributedMaskedMean()(element, valid=torch.ones(3, 1, dtype=torch.bool))


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_distributed_masked_mean_accumulates_low_precision_errors_in_fp32(dtype):
    error = torch.ones(65536, dtype=dtype, requires_grad=True)
    value = DistributedMaskedMean()(error)
    torch.testing.assert_close(value, torch.tensor(1.0))
    (grad,) = torch.autograd.grad(value, error)
    torch.testing.assert_close(grad, torch.full_like(error, 1 / error.numel()), rtol=0, atol=0)


class _DistributedLossProbe(nn.Module):
    """A real DDP parameter exercises the reducers' backward scaling."""

    def __init__(self, group=None, expected_pool_count=None):
        super().__init__()
        self.coefficients = nn.Parameter(torch.tensor([0.6, -0.3]))
        self.group = group
        self.expected_pool_count = expected_pool_count

    def forward(self, video, action, target, valid, weight, batch):
        video_loss = DistributedMaskedMean()(
            (self.coefficients[0] * video - target).square(), valid=valid, group=self.group,
        )
        action_loss = _action_loss(
            self.coefficients[1] * action, target, weight, batch=batch, group=self.group,
            expected_pool_count=self.expected_pool_count,
        )
        return torch.stack((video_loss, action_loss))


def _distributed_data(case, micro=0):
    values = torch.arange(54, dtype=torch.float32).reshape(6, 3, 3)
    video = (values.remainder(11) - 4) / 7 + micro * 0.13
    action = (values.remainder(7) + 1) / 5 - micro * 0.21
    target = values.remainder(3) / 9
    valid = values.remainder(4) != 0
    valid[0] = False
    batch = _action_batch()
    if case == "all_empty":
        valid.zero_()
        batch["action_mask"].zero_()
    if micro:
        valid[1] = False
        batch["action_mask"][3, 1:] = False
    return (video, action, target, valid, torch.tensor([0.5, 1.1, 1.7, 0.3, 1.3, 0.9]), batch)


def _slice_data(data, selection):
    *tensors, batch = data
    return (*[t[selection] for t in tensors], {key: value[selection] for key, value in batch.items()})


def _serial_probe(data_list):
    model = _DistributedLossProbe()
    terms = [model(*data) for data in data_list]
    (sum(term.sum() for term in terms) / len(terms)).backward()
    return [term.detach() for term in terms], model.coefficients.grad.detach()


def _gloo_worker(rank, port):
    torch.set_num_threads(1)
    cases = ("uneven", "empty_rank", "all_empty", "no_sync", "missing_pool")
    # These are truly serial full-batch references, before initializing dist.
    references = {}
    for case in cases:
        data = [_distributed_data(case, i) for i in range(2 if case == "no_sync" else 1)]
        references[case] = _serial_probe(data)
    local_data = _slice_data(_distributed_data("uneven"), slice(rank * 3, (rank + 1) * 3))
    local_reference = _serial_probe([local_data])
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        group = dist.new_group([0, 1], backend="gloo", timeout=timedelta(seconds=45))
        core = InternW0DeltaArchModel.build_core(_tiny_spec())
        order = ("family_a", "family_b", "family_c")
        core._configure_action_loss(order, group)
        assert core.loss_process_group is group and core.action_loss_pool_count == 3
        with pytest.raises(ValueError, match="pool order differs across data-parallel ranks"):
            core._configure_action_loss(order if rank == 0 else order[::-1], group)

        for case in cases:
            model = DDP(_DistributedLossProbe(group, expected_pool_count=3), process_group=group)
            data = [_distributed_data(case, i) for i in range(2 if case == "no_sync" else 1)]
            selection = (
                (slice(0, 0) if rank == 0 else slice(0, 6))
                if case == "empty_rank"
                else (slice(0, 2) if rank == 0 else slice(2, 6))
            )
            expected_terms, expected_grad = references[case]
            for index, micro in enumerate(data):
                local = _slice_data(micro, selection)
                if case == "missing_pool" and rank == 0:
                    local[-1].pop("action_loss_weighted_valid_cells")
                    local[-1].pop("action_loss_weighted_valid_cells_pool")
                context = model.no_sync() if index < len(data) - 1 else nullcontext()
                with context:
                    terms = model(*local)
                    _assert_close(terms.detach(), expected_terms[index])
                    (terms.sum() / len(data)).backward()
            _assert_close(model.module.coefficients.grad, expected_grad)
            if case == "all_empty":
                assert not terms.any() and not model.module.coefficients.grad.any()
            del model
        # Distinct singleton groups make accidental WORLD reductions observable.
        singleton0 = dist.new_group([0], backend="gloo", timeout=timedelta(seconds=45))
        singleton1 = dist.new_group([1], backend="gloo", timeout=timedelta(seconds=45))
        probe = _DistributedLossProbe(singleton0 if rank == 0 else singleton1)
        terms = probe(*local_data)
        terms.sum().backward()
        _assert_close(terms.detach(), local_reference[0][0])
        _assert_close(probe.coefficients.grad, local_reference[1])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="two-rank CPU reduction checks require Gloo"
)
def test_two_rank_global_means_action_families_empty_rank_and_ddp_no_sync():
    # TCP rendezvous needs no files and works without GPU/checkpoint artifacts.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    processes = mp.spawn(_gloo_worker, args=(port,), nprocs=2, join=False)
    deadline = time.monotonic() + 120
    try:
        while not processes.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("two-rank Gloo checks exceeded 120 seconds")
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)


@pytest.mark.parametrize("as_dict", (False, True))
def test_model_encodes_vlm_misses_before_core_forward(as_dict):
    from loongforge.embodied.data.datasets.internw0_delta.transforms.internw0_delta_collator import (
        InternW0DeltaPreprocessor,
    )
    from test_internw0_delta_vlm import _Encoder, _hit, _miss
    from loongforge.embodied.model.arch.towers import FrozenTower

    spec = _tiny_spec(action_vlm_context_width=4)
    core = InternW0DeltaArchModel.build_core(spec)
    encoder = _Encoder()
    encoder.context_dim = 4
    model = InternW0DeltaArchModel(
        InternW0DeltaConfig(dtype="float32", action_vlm_context_width=4), core, vae=nn.Identity(), image_encoder=None,
        vlm_tower=FrozenTower(factory=lambda **_: encoder),
    )
    sample = _batch(core, torch.float32)
    video = sample.pop("video")
    sample.update(
        video_latents=video[:, :, 2:],
        memory_video_anchor_latents=video[:, :, :1],
        memory_video_recent_latents=video[:, :, 1:2],
        context=torch.randn(6, 5, 24),
        context_mask=torch.ones(6, 5, dtype=torch.bool),
        proprio=torch.zeros(6, spec.condition("proprio").source_width),
    )
    preprocessor = InternW0DeltaPreprocessor(model.config, None)
    examples = []
    for index in range(6):
        example = {key: value[index] for key, value in sample.items()}
        example.update(_hit(index) if index % 2 == 0 else _miss(index, views=1 + index % 3))
        examples.append(example)
    batch = preprocessor(examples).to(torch.device("cpu"))
    if as_dict:
        batch = batch.to_sample()
    before = set(model.state_dict())
    torch.manual_seed(2)
    loss, metrics = model(batch)
    assert loss.isfinite() and metrics
    loss.backward()
    assert encoder.weight.grad is None and set(model.state_dict()) == before
    assert len(encoder.calls) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for FlexAttention parity")
@pytest.mark.parametrize("padded", (False, True))
def test_cuda_flex_padding_losses_and_gradients_match_dense(monkeypatch, padded):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    # Exercise the model-owned fused GPU kernel with an fp32 math reference.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    spec = _tiny_spec(action_vlm_context_width=4, head_dim=16)
    flex_spec = replace(spec, attention_backend="flex", attention_block_size=128)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(712)
        dense_core = InternW0DeltaArchModel.build_core(spec).cuda()
        flex_core = InternW0DeltaArchModel.build_core(flex_spec).cuda()
        flex_core.load_state_dict(dense_core.state_dict(), strict=True)
        compiled_flex = flex_core.engine._compiled_flex
        calls = []

        def tracked_flex(*args, **kwargs):
            calls.append(True)
            return compiled_flex(*args, **kwargs)

        monkeypatch.setattr(flex_core.engine, "_compiled_flex", tracked_flex)
        config = InternW0DeltaConfig(dtype="float32", action_vlm_context_width=4)
        models = [
            InternW0DeltaArchModel(config, core, vae=nn.Identity(), image_encoder=None)
            for core in (dense_core, flex_core)
        ]
        sample = _batch(dense_core, torch.float32, masked=padded)
        video = sample.pop("video")
        sample.update(
            video_latents=video[:, :, 2:],
            memory_video_anchor_latents=video[:, :, :1],
            memory_video_recent_latents=video[:, :, 1:2],
            context=torch.randn(6, 5, 24),
            context_mask=torch.ones(6, 5, dtype=torch.bool),
            proprio=torch.randn(6, spec.condition("proprio").source_width),
            vlm_context_cache=torch.randn(6, 7, 4),
            vlm_mask_cache=torch.ones(6, 7, dtype=torch.bool),
            vlm_cache_hit_mask=torch.ones(6, dtype=torch.bool),
        )
        sample["context_mask"][1::2, 3:] = False
        sample["vlm_mask_cache"][::2, 4:] = False
        sample["vlm_mask_cache"][1] = False
        sample = {key: value.cuda() for key, value in sample.items()}
        outputs = []
        for model in models:
            torch.manual_seed(2)
            with sdpa_kernel(SDPBackend.MATH):
                loss, metrics = model(sample)
                assert loss.isfinite()
                loss.backward()
            outputs.append((loss, metrics))
        assert bool(calls) is not padded
        torch.testing.assert_close(outputs[1][0], outputs[0][0], rtol=2e-5, atol=2e-6)
        for name in TERMS:
            torch.testing.assert_close(
                outputs[1][1][f"loss_{name}"], outputs[0][1][f"loss_{name}"], rtol=2e-5, atol=2e-6
            )
        for name, parameter in flex_core.named_parameters():
            reference = dict(dense_core.named_parameters())[name]
            if reference.grad is None:
                assert parameter.grad is None
            else:
                torch.testing.assert_close(parameter.grad, reference.grad, rtol=2e-4, atol=5e-6, msg=name)
