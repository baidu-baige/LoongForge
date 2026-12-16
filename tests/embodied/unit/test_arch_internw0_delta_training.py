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
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

# Keep the file runnable with ``pytest path/to/this_file.py`` from a checkout
# that has not been installed as a package.
REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from loongforge.embodied.data.datasets.internw0_delta.transforms.data_configuration_internw0_delta import (
    InternW0DataConfig,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.internw0_delta_collator import (
    InternW0DeltaPreprocessor,
)
from loongforge.embodied.model.arch.builder import WorldModel
from loongforge.embodied.model.arch.streams import engine as engine_module
from loongforge.embodied.model.arch.factory.internw0_delta.config import (
    InternW0DeltaConfig,
)
from loongforge.embodied.model.arch.factory.internw0_delta.modeling import (
    InternW0DeltaArchModel,
)
from loongforge.embodied.model.arch.factory.internw0_delta.transfer import internw0_delta_to_arch
from loongforge.embodied.model.arch.diffusion.loss import (
    LossMaskSpec,
    MaskedMean,
    MeanSquaredError,
)
from loongforge.embodied.model.arch.loss_proto import LossObjective, ReduceInputs, ReducerContext, WeightInputs
from loongforge.embodied.model.arch.streams.engine import (
    EngineOutput,
    JointAttentionEngine,
)

from tests.embodied.unit.internw0_delta_fixtures import (
    _action_batch, _batch, _expected_masks, _tiny_spec, build_legacy,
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


def load_community(source_root: Path) -> SimpleNamespace:
    """Load the requested source checkout as the independent numerical reference."""
    root = source_root.expanduser().resolve()
    modules = {}
    for key, name in (("losses", "wam.training.losses"),
                      ("scheduler", "wam.model.backbones.wan22.schedulers.scheduler_continuous"),
                      ("video", "wam.model.backbones.wan22.wan_video_dit")):
        module = importlib.import_module(name)
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise ValueError(f"Reference module {name} was loaded outside {root}")
        modules[key] = module
    return SimpleNamespace(**modules)


@pytest.fixture(scope="module")
def community():
    """Load optional dependencies here, never while collecting this module."""
    source = os.environ.get("INTERNW0_DELTA_SOURCE_ROOT")
    root = Path(source) if source else REPO.parent / "projects" / "InternW0-Delta" / "src"
    if not (root / "wam").is_dir():
        pytest.skip(f"no wam under {root}; set INTERNW0_DELTA_SOURCE_ROOT")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(str(root))
        try:
            modules = load_community(root)
        except ImportError as error:
            pytest.skip(f"optional community dependency unavailable: {error}")
        yield modules


def _build_core(spec):
    return WorldModel(spec, engine=JointAttentionEngine(backend="dense"), layout=spec.build_layout())


@pytest.fixture(scope="module")
def core():
    # Isolate loss/noising math from the independently checked provider default.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(14)
        return _build_core(_tiny_spec(steps=1000))


def _assert_close(actual, expected):
    # All reductions promote to fp32; bf16 gradients are compared after casting.
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)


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


@pytest.mark.parametrize(
    ("masked", "vlm_width"),
    (
        pytest.param(False, None, id="unmasked_t5"),
        pytest.param(True, None, id="padded_t5"),
        pytest.param(True, 20, id="padded_cached_vlm"),
    ),
)
def test_joint_training_step_matches_community(community, tmp_path, masked, vlm_width):
    """Check loss, RNG, gradients and one AdamW update for each condition path."""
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
        cfg = InternW0DeltaConfig(dtype="float32", action_vlm_context_width=vlm_width)
        core = InternW0DeltaArchModel.build_core(spec, config=cfg)
        model = InternW0DeltaArchModel(
            cfg,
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
    # This seed opens the semantic gate.
    torch.manual_seed(2)
    reference, expected = community.losses.frame_training_loss(source, sample)
    rng_after = torch.random.get_rng_state()
    torch.manual_seed(2)
    actual, metrics = model(sample)
    assert torch.equal(torch.random.get_rng_state(), rng_after)
    # The community metrics include lambda; arch exposes pre-lambda terms.
    assert expected["loss_semantic_future"] > 0
    community_names = ("loss_video", "loss_action", "loss_future_delta", "loss_semantic_future")
    for community_name, name, coeff in zip(community_names, TERMS, LAMBDAS, strict=True):
        _assert_close(metrics[f"loss_{name}"] * coeff, expected[community_name])
    _assert_close(actual, reference)

    reference.backward()
    actual.backward()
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
        assert "text" not in core.blocks["action"].context_embedding

    for optimizer in optimizers:
        optimizer.step()
    reference_state = internw0_delta_to_arch(
        {key: module.state_dict() for key, module in reference_modules.items()}
    )
    for name, parameter in core.named_parameters():
        torch.testing.assert_close(parameter, reference_state[name], rtol=2e-5, atol=2e-7, msg=name)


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
    calls = []
    checkpoint = engine_module.checkpoint

    def record_checkpoint(operation, first, *args, **kwargs):
        calls.append(getattr(first, "stream", "joint"))
        return checkpoint(operation, first, *args, **kwargs)

    monkeypatch.setattr(engine_module, "checkpoint", record_checkpoint)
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
        assert calls == []
        gradients = {
            name: parameter.grad.clone()
            for name, parameter in model.named_parameters() if parameter.grad is not None
        }
        torch.manual_seed(17)
        checkpointed, _ = checkpointed_model(sample, iteration=0)
        checkpointed.backward()
        assert calls == ["joint", "video", "action"] * spec.attention_groups[0].num_layers
        calls.clear()
        with torch.no_grad():
            checkpointed_model(sample, iteration=0)
        assert calls == []
    torch.testing.assert_close(checkpointed, eager, rtol=0, atol=0)
    for name, parameter in checkpointed_model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(parameter.grad, gradients[name], rtol=0, atol=0)


def test_casting_the_shell_updates_batch_precision_for_an_unpinned_vae():
    cfg = InternW0DeltaConfig(dtype="float32")
    core = InternW0DeltaArchModel.build_core(_tiny_spec(), config=cfg)
    model = InternW0DeltaArchModel(cfg, core, vae=nn.Identity()).bfloat16()
    batch = _latent_shell_sample(model, masked=False)
    encoded = model.encode_batch(batch)
    for key in ("video", "action", "proprio", "context"):
        assert encoded[key].dtype == torch.bfloat16
    loss, _ = model(batch)
    assert loss.isfinite()
    loss.backward()
    assert model.float().encode_batch(batch)["action"].dtype == torch.float32


def test_proprio_padding_preserves_the_current_frame_stride():
    """The strided input selects the community's BF16 Linear operation."""
    cfg = InternW0DeltaConfig(dtype="bfloat16")
    core = InternW0DeltaArchModel.build_core(_tiny_spec(), config=cfg)
    model = InternW0DeltaArchModel(cfg, core, vae=nn.Identity(), image_encoder=None)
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


def test_shared_proprio_mask_is_independent_of_condition_order():
    cfg = InternW0DeltaConfig(dtype="float32", action_vlm_context_width=4)
    base = _tiny_spec(action_vlm_context_width=4)
    spec = replace(base, conditions=tuple(reversed(base.conditions)))
    core = InternW0DeltaArchModel.build_core(spec, config=cfg)
    model = InternW0DeltaArchModel(cfg, core, vae=nn.Identity())
    batch = _latent_shell_sample(model, masked=False)
    proprio = torch.ones(6, 2, spec.condition("proprio").source_width)
    pad = torch.zeros_like(proprio[:, 0], dtype=torch.bool)
    pad[:, -1] = True
    batch.update(proprio=proprio, proprio_dim_is_pad=pad,
                 vlm_context_cache=torch.zeros(6, 3, 4), vlm_mask_cache=torch.ones(6, 3, dtype=torch.bool))
    expected = proprio.masked_fill(pad[:, None, :], 0.0)[:, 0]
    torch.testing.assert_close(model.encode_batch(batch)["proprio"], expected, check_stride=True)


def test_core_checks_explicit_spec_before_allocating_parameters():
    spec = _tiny_spec()
    group = spec.attention_groups[0]
    video, action = group.streams
    video = replace(video, token_timestep=replace(video.token_timestep, clean_prefix=2))
    spec = replace(spec, attention_groups=(replace(group, streams=(video, action)),))
    with patch.object(WorldModel, "__init__", side_effect=AssertionError("invalid core must not allocate")):
        with pytest.raises(ValueError, match="clean_prefix=3"):
            InternW0DeltaArchModel.build_core(spec)


def test_internw0_uses_the_single_layout_produced_during_construction():
    base = _tiny_spec(align_to=16)
    layouts = []

    def record(layout):
        result = base.layout_transform(layout)
        layouts.append(result)
        return result

    spec = replace(base, layout_transform=record)
    assert len(layouts) == 1
    assert spec.build_layout() is layouts[0]
    cfg = InternW0DeltaConfig(dtype="float32")
    core = InternW0DeltaArchModel.build_core(spec, config=cfg)
    model = InternW0DeltaArchModel(cfg, core, vae=nn.Identity())
    assert len(layouts) == 1
    assert model.core.layout is layouts[0]


def test_invalid_delta_layout_fails_before_allocating_parameters():
    base = _tiny_spec(align_to=16)

    def too_long(layout):
        return base.layout_transform(layout).append_stream_tokens("video", 1)

    with patch.object(WorldModel, "__init__", side_effect=AssertionError("invalid core must not allocate")):
        with pytest.raises(ValueError, match=r"video\.delta.*expected 38 video tokens, got 39"):
            InternW0DeltaArchModel.build_core(replace(base, layout_transform=too_long))


def test_direct_construction_checks_the_injected_layout():
    spec = _tiny_spec(align_to=16)
    layout = spec.build_layout().append_stream_tokens("video", 1)
    core = WorldModel(spec, engine=JointAttentionEngine(backend="dense"), layout=layout)
    with pytest.raises(ValueError, match=r"video\.delta.*expected 38 video tokens, got 39"):
        InternW0DeltaArchModel(InternW0DeltaConfig(dtype="float32"), core, vae=nn.Identity())


def test_internw0_provider_rejects_temporal_patches():
    cfg = InternW0DeltaConfig(geometry={"num_frames": 13, "patch_size": (2, 2, 2)})
    with pytest.raises(ValueError, match="future_delta requires spatial patches"):
        cfg.build_spec()


def test_delta_head_cannot_request_unavailable_video_time_embeddings():
    base = _tiny_spec()
    heads = tuple(replace(h, needs_timestep_embedding=True) if h.name == "future_delta" else h for h in base.heads)
    with pytest.raises(ValueError, match="future_delta.*timestep embeddings"):
        replace(base, heads=heads)


@pytest.mark.parametrize("teacher", (False, True))
def test_hidden_ranges_are_checked_against_the_extended_layout(teacher):
    spec = _tiny_spec()
    length = spec.build_layout().range_of("video").length
    assert length > spec.geometry.video_seq_len
    if teacher:
        term = spec.losses[-1]
        term = replace(term, target_ref=replace(term.target_ref, token_range=(0, length + 1)))
        changes = dict(losses=(*spec.losses[:-1], term))
    else:
        head = spec.heads[-1]
        head = replace(head, source=replace(head.source, token_range=(0, length + 1)))
        changes = dict(heads=(*spec.heads[:-1], head))
    with pytest.raises(ValueError, match="video.*token_range.*exceeds"):
        replace(spec, **changes)


def test_flow_targets_inherit_stream_masks_and_auxiliary_targets_keep_patch_masks(core):
    spec = core.spec
    assert tuple(name for name, _ in spec.loss_masks) == ("video", "action")
    for stream in ("video", "action"):
        term, = spec.losses_of(head=f"{stream}_flow")
        assert term.loss_mask is None
        assert spec.effective_loss_mask(term) is spec.loss_mask_of(stream)
    for name, frame_range in (("future_delta", (1, None)), ("semantic_future", (-1, None))):
        term, = spec.losses_of(head=name)
        assert term.loss_mask.output == "patch" and term.loss_mask.frame_range == frame_range
        assert spec.effective_loss_mask(replace(term, loss_mask=None)) is None


def test_video_stream_mask_compiles_with_the_supervised_window(core):
    batch = _batch(core, torch.float32)

    def project(video, padding):
        prefix = core._clean_prefix("video", video)
        return core._loss_valid_mask({"image_is_pad": padding}, "video", video, prefix)

    compiled = torch.compile(project, backend="eager", fullgraph=True)
    valid = compiled(batch["video"], batch["image_is_pad"])
    _, _, future = _expected_masks()
    assert torch.equal(valid, future[:, None, :, None, None].expand_as(batch["video"][:, :, 3:]))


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
    assert set(runtime.loss_valid_mask) == ({"video", "action"} if masked else set())
    loss_by_name = {loss.name: loss for loss in core.spec.losses}
    stride = core.spec.geometry.vae_temporal_stride
    video_valid = runtime.loss_valid_mask.get("video")
    expected_video_valid = (future[:, None, :, None, None] & spatial[:, None, None]).expand(6, 2, 2, 4, 6)
    assert (video_valid is None and not masked) or (
        video_valid.shape == (6, 2, 2, 4, 6) and torch.equal(video_valid, expected_video_valid)
    )
    action_mask = runtime.loss_valid_mask.get("action")
    assert (action_mask is None and not masked) or torch.equal(action_mask, valid_action)
    delta_valid = loss_by_name["future_delta"].loss_mask.valid(
        batch, runtime.derived_targets["future_delta"], stream="future_delta", temporal_stride=stride,
    )
    assert (delta_valid is None and not masked) or torch.equal(
        delta_valid, (future[:, :, None] & tokens[:, None]).reshape(6, 12)
    )
    semantic_ref = torch.empty((6, core.spec.geometry.tokens_per_frame, 1))
    semantic_valid = loss_by_name["semantic_future"].loss_mask.valid(
        batch, semantic_ref, stream="semantic_future", temporal_stride=stride,
    )
    assert (semantic_valid is None and not masked) or torch.equal(semantic_valid, future[:, -1, None] & tokens)
    future_delta = runtime.derived_targets["future_delta"]
    torch.testing.assert_close(future_delta, _patch_coordinates(clean, core.spec), rtol=0, atol=0)
    assert future_delta.shape == (6, 12, 8)
    assert not torch.equal(future_delta[0, :6], future_delta[0, 6:])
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
            term.weight_of(WeightInputs(t, core.spec.diffusion.sampler_for(name), 1000)),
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
            "future_delta": torch.randn_like(runtime.derived_targets["future_delta"], requires_grad=True),
            "semantic_future": core.heads["semantic_future"](
                core.spec.head("semantic_future").source.resolve(output), conditions={}
            ),
        }
    runtime.model_timesteps = {
        "video": torch.tensor([500, 502, 500, 500, 499, 500], dtype=dtype),
        "action": torch.tensor([110, 330, 480, 650, 790, 920], dtype=dtype),
    }
    assert predictions["semantic_future"].shape == (6, count, width)
    return batch, core._with_captured_targets(runtime, output), output, predictions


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
    total, metrics = core.compute_losses(runtime, predictions, step=17, batch=batch)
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
            target_future_delta=runtime.derived_targets["future_delta"],
            valid=(future[:, :, None] & tokens[:, None]).reshape(6, -1),
        ),
        community.losses._frame_semantic_future_loss(
            student_hidden=source_predictions["semantic_future"],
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
            term, _ = core.compute_losses(runtime, predictions, step=17, batch=batch)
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
    assert not all_grads[1][~_valid_action(batch, batch["action"])].any()
    assert not all_grads[2][~(future[:, :, None] & tokens[:, None]).reshape(6, -1)].any()
    (student_grad,) = torch.autograd.grad(total, output.captured[("video", 8)], retain_graph=True)
    assert not student_grad[:, :real].any()
    assert not all_grads[3][~valid_semantic].any()
    assert all_grads[3][0].abs().sum() > 0
    assert not all_grads[3][1].any(), "t=502 must be inactive, while t=500 is active"


@pytest.mark.parametrize("timestep,expected", ((500, 1.5), (502, 0.0)))
def test_semantic_last_real_frame_detach_space_time_gate_and_empty_grad(core, timestep, expected):
    batch, runtime, output, predictions = _replay(core, torch.float32)
    full_student = output.captured[("video", 8)]
    teacher = output.captured[("video", 20)]
    real = core.spec.geometry.video_seq_len
    count = core.spec.geometry.tokens_per_frame
    with torch.no_grad():
        full_student.zero_()
        full_student[:, :, 0] = 1
        # All non-final-real frames and the teacher's delta segment are decoys.
        teacher.copy_(full_student)
        teacher[:, real - count : real] = 0
        teacher[:, real - count : real, 1] = 1
        teacher[4, real - count : real] = 0
        teacher[4, real - count : real, 0] = -1
    predictions["semantic_future"] = core.heads["semantic_future"](
        core.spec.head("semantic_future").source.resolve(output), conditions={}
    )
    runtime.model_timesteps["video"].fill_(timestep)
    # Keep row 1 gated out independently of the canvas and final-frame mask.
    runtime.model_timesteps["video"][1] = 502
    single = replace(core.spec, losses=(core.spec.losses[-1],))
    with patch.object(core, "spec", single):
        total, metrics = core.compute_losses(runtime, predictions, step=0, batch=batch)
    _assert_close(metrics["loss_semantic_future"], torch.tensor(expected))
    _assert_close(total, torch.tensor(expected * 0.1))
    grad, detached_grad = torch.autograd.grad(total, (full_student, teacher), allow_unused=True)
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
        actual = head(hidden[:, geo.video_seq_len :], conditions={})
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


def test_semantic_loss_requires_the_delta_segment(core):
    batch, runtime, output, _ = _replay(core, torch.float32)
    short_hidden = output.captured[("video", 8)][:, : core.spec.geometry.video_seq_len]
    truncated = replace(output, captured={**output.captured, ("video", 8): short_hidden})
    with pytest.raises(ValueError, match="token_range"):
        core.spec.head("semantic_future").source.resolve(truncated)


def test_teacher_targets_are_bound_after_noising_and_cannot_fall_back_to_flow(core):
    batch, _, output, predictions = _replay(core, torch.float32)
    noised = core.add_noise(batch, core.draw(batch))
    bound = core._with_captured_targets(noised, output)
    assert set(noised.derived_targets) == {"future_delta"}
    assert bound.derived_targets["future_delta"] is noised.derived_targets["future_delta"]
    assert not bound.derived_targets["semantic_future"].requires_grad
    with pytest.raises(KeyError, match="semantic_future.*derived_targets"):
        core.compute_losses(noised, predictions, step=0, batch=batch)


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
    draw = core.draw(batch)
    batch["image_is_pad"] = torch.zeros(6, 17, dtype=torch.bool)
    with pytest.raises(ValueError, match="image_is_pad"):
        core.add_noise(batch, draw)


def _action_loss(prediction, target, weight, *, batch=None, group=None):
    spec = _tiny_spec()
    term, = spec.losses_of(head="action_flow")
    mask = spec.effective_loss_mask(term)
    inputs = ReduceInputs(
        prediction, target, weight=weight, valid_mask=mask.valid(batch or {}, prediction, stream="action"),
        context=ReducerContext(group=group, batch=batch),
    )
    return term.reducer(term.objective, inputs)


class _DistributedLossProbe(nn.Module):
    """A real DDP parameter exercises the reducers' backward scaling."""

    def __init__(self, group=None, expected_pool_count=None):
        super().__init__()
        self.coefficients = nn.Parameter(torch.tensor([0.6, -0.3]))
        self.group = group
        self.expected_pool_count = expected_pool_count

    def forward(self, video, action, target, valid, weight, batch):
        video_loss = MaskedMean(distributed=True)(
            MeanSquaredError(),
            ReduceInputs(self.coefficients[0] * video, target, valid_mask=valid,
                         context=ReducerContext(group=self.group)),
        )
        action_batch = (
            batch
            if self.expected_pool_count is None
            else {**batch, "action_loss_pool_count": self.expected_pool_count}
        )
        action_loss = _action_loss(
            self.coefficients[1] * action, target, weight, batch=action_batch, group=self.group,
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
    from loongforge.embodied.distributed import DistributedContext
    from loongforge.embodied.train.trainers import FinetuneTrainer

    torch.set_num_threads(1)
    cases = ("uneven", "empty_rank", "all_empty", "no_sync", "missing_pool")
    # These are truly serial full-batch references, before initializing dist.
    references = {}
    for case in cases:
        data = [_distributed_data(case, i) for i in range(2 if case == "no_sync" else 1)]
        references[case] = _serial_probe(data)
    local_data = _slice_data(_distributed_data("uneven"), slice(rank * 3, (rank + 1) * 3))
    local_reference = _serial_probe([local_data])
    # DDP broadcasts rank 0's weights after we compute the local reference.
    torch.manual_seed(327)
    cfg = InternW0DeltaConfig(dtype="float32")
    core = InternW0DeltaArchModel.build_core(_tiny_spec(), config=cfg)
    shell = InternW0DeltaArchModel(cfg, core, vae=nn.Identity(), image_encoder=None)
    order = ("family_a", "family_b", "family_c")
    sample = _latent_shell_sample(shell, masked=False)
    shell.eval()
    empty = shell.encode_batch({**sample, "action_loss_pool_order": order})
    assert empty["action_loss_pool_count"] == 3 and shell._action_pool_schema is None
    eval_sample = {**sample, "action": sample["action"] + rank, "action_loss_pool_order": order[:rank + 1]}
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        local_eval, _ = shell(eval_sample)
    # Warm up on one rank before initializing the default group.
    if rank == 0:
        shell.train().encode_batch({**sample, "action_loss_pool_order": order})
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        group = dist.new_group([0, 1], backend="gloo", timeout=timedelta(seconds=45))
        shell.eval()
        with patch.object(dist, "all_gather_object", side_effect=AssertionError("eval must allow rank-local encoding")):
            empty = shell.encode_batch({**sample, "action_loss_pool_order": order})
            with patch.object(dist, "all_reduce", side_effect=AssertionError("unbound eval must stay local")):
                shell(eval_sample)
        assert empty["action_loss_pool_count"] == 3
        shell.train()
        # Standalone training still agrees on pool columns over the default group.
        with pytest.raises(ValueError, match="pool order differs across data-parallel ranks"):
            shell.encode_batch({"action_loss_pool_order": order if rank == 0 else order[::-1]})
        trainer = FinetuneTrainer(SimpleNamespace(train_iters=1), cfg, None)
        trainer.model = DDP(shell, process_group=group)
        trainer.ctx = DistributedContext()
        trainer.ctx.data_parallel_group = trainer.model.process_group
        trainer._on_train_begin()
        assert core.loss_process_group is group
        with pytest.raises(ValueError, match="pool order differs across data-parallel ranks"):
            shell.encode_batch({"action_loss_pool_order": order} if rank == 0 else {})
        encoded = shell.encode_batch({**sample, "action_loss_pool_order": order})
        assert core.loss_process_group is group and encoded["action_loss_pool_count"] == 3
        membership = torch.eye(3, dtype=torch.bool).repeat(2, 1)
        shuffled = {
            **sample,
            "action_loss_pool_order": order if rank == 0 else order[::-1],
            "action_loss_weighted_valid_cells_pool": membership if rank == 0 else membership.flip(1),
        }
        for training in (True, False):
            encoded = shell.train(training).encode_batch(shuffled)
            assert torch.equal(encoded["action_loss_weighted_valid_cells_pool"], membership)
            assert encoded["action_loss_pool_count"] == 3 and "action_loss_pool_order" not in encoded
            assert shell._action_pool_schema == (group, True, order, 3)

        # Only one rank evaluates first. Different local pool counts must also work.
        with (
            torch.no_grad(),
            patch.object(dist, "all_gather_object", side_effect=AssertionError),
            patch.object(dist, "all_reduce", side_effect=AssertionError),
        ):
            if rank == 0:
                shell(eval_sample)
            torch.manual_seed(123)
            actual, _ = shell(eval_sample)
            torch.testing.assert_close(actual, local_eval)
        shell.train().encode_batch(shuffled)
        assert core.loss_process_group is group
        assert shell._action_pool_schema == (group, True, order, 3)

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
        subgroup = singleton0 if rank == 0 else singleton1
        # Explicit overrides take precedence and require a fresh pool schema.
        core.loss_process_group = subgroup
        trainer._on_train_begin()
        assert core.loss_process_group is subgroup
        local_order = order[:rank + 1]
        shell.train().encode_batch({**sample, "action_loss_pool_order": local_order})
        assert shell._action_pool_schema == (subgroup, True, local_order, len(local_order))
        probe = _DistributedLossProbe(core.loss_process_group)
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
    from test_internw0_delta_vlm import _Encoder, _hit, _miss

    spec = _tiny_spec(action_vlm_context_width=4)
    cfg = InternW0DeltaConfig(dtype="float32", action_vlm_context_width=4)
    core = InternW0DeltaArchModel.build_core(spec, config=cfg)
    encoder = _Encoder()
    encoder.context_dim = 4
    model = InternW0DeltaArchModel(
        cfg, core, vae=nn.Identity(), image_encoder=None,
        vlm=encoder,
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
    partial = {**sample, "vlm_cache_hit_mask": torch.tensor([True, False, True, False, True, False])}
    with pytest.raises(KeyError, match="vlm_context_cache"):
        model.encode_batch(partial)
    with pytest.raises(KeyError, match="vlm_mask_cache"):
        model.encode_batch({**partial, "vlm_context_cache": torch.zeros(6, 1, 4)})
    assert not encoder.calls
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
        config = InternW0DeltaConfig(dtype="float32", action_vlm_context_width=4)
        dense_core = InternW0DeltaArchModel.build_core(spec, config=config).cuda()
        flex_core = InternW0DeltaArchModel.build_core(flex_spec, config=config).cuda()
        flex_core.load_state_dict(dense_core.state_dict(), strict=True)
        compiled_flex = flex_core.engine._compiled_flex
        calls = []

        def tracked_flex(*args, **kwargs):
            calls.append(True)
            return compiled_flex(*args, **kwargs)

        monkeypatch.setattr(flex_core.engine, "_compiled_flex", tracked_flex)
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


@pytest.mark.parametrize("custom_group", (False, True))
def test_internw0_respects_core_loss_group_and_pool_schema_without_online_vlm(custom_group):
    cfg = InternW0DeltaConfig(dtype="float32")
    model = InternW0DeltaArchModel(
        cfg, InternW0DeltaArchModel.build_core(_tiny_spec(), config=cfg), vae=nn.Identity(), image_encoder=None
    )
    group = object() if custom_group else None
    model.core.loss_process_group = group
    data_cfg = InternW0DataConfig(action_loss_pool_families=("family_b", "family_a"))
    video = _batch(model.core, torch.float32, masked=False)["video"][0]
    batch = InternW0DeltaPreprocessor(model.config, data_cfg)([dict(
        video_latents=video[:, 2:], memory_video_anchor_latents=video[:, :1], memory_video_recent_latents=video[:, 1:2],
        action=torch.zeros(3, 3), proprio=torch.zeros(model.spec.condition("proprio").source_width),
        context=torch.zeros(3, model.spec.condition("text").width),
    )]).to_sample()
    encoded = model.encode_batch(batch)
    assert model.core.loss_process_group is group
    assert encoded["action_loss_pool_count"] == 2
    assert "action_loss_pool_order" not in encoded
    assert model._action_pool_schema == (group, False, data_cfg.action_loss_pool_order, 2)
    for field in ("action_dim_loss_weight", "action_loss_weight", "action_loss_weighted_valid_cells"):
        with pytest.raises(TypeError, match=field):
            model.encode_batch({**batch, field: [1]})
    with pytest.raises(ValueError, match="action_loss_weighted_valid_cells_pool"):
        model.encode_batch({**batch, "action_loss_weighted_valid_cells_pool": [1]})
    with pytest.raises(ValueError, match="action_loss_pool_count"):
        model.encode_batch({**batch, "action_loss_pool_count": 1})
    with pytest.raises(ValueError, match="action_loss_pool_order"):
        model.encode_batch({**batch, "action_loss_pool_order": ("family_a", "different")})
    assert model.vlm is None


def test_shell_accepts_zero_pool_columns_across_training_and_eval():
    cfg = InternW0DeltaConfig(dtype="float32")
    model = InternW0DeltaArchModel(
        cfg, InternW0DeltaArchModel.build_core(_tiny_spec(), config=cfg), vae=nn.Identity(), image_encoder=None
    )
    sample = _latent_shell_sample(model, masked=False)
    sample.update(action_loss_pool_order=(), action_loss_weighted_valid_cells_pool=torch.empty(6, 0))
    for mode in (True, False, True):
        encoded = model.train(mode).encode_batch(sample)
        assert encoded["action_loss_pool_count"] == 0
        assert encoded["action_loss_weighted_valid_cells_pool"].shape == (6, 0)


def _latent_shell_sample(model, *, masked):
    sample = _batch(model.core, torch.float32, masked=masked)
    video = sample.pop("video")
    sample.update(
        video_latents=video[:, :, 2:],
        memory_video_anchor_latents=video[:, :, :1],
        memory_video_recent_latents=video[:, :, 1:2],
        context=torch.ones(6, 5, model.spec.condition("text").width),
        proprio=torch.zeros(6, model.spec.condition("proprio").source_width),
    )
    return sample


@pytest.mark.parametrize("device", (
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="CUDA BF16 required",
    )),
))
def test_bf16_shell_preserves_reducer_input_policies_and_target_dtypes(device):
    cfg = InternW0DeltaConfig(dtype="bfloat16")
    base = _tiny_spec()
    spec = replace(base, losses=tuple(
        replace(loss, target_key="action_teacher",
                loss_mask=LossMaskSpec("action_is_pad", valid_key="action_teacher"))
        if loss.name == "action_flow"
        else replace(loss, target_key="video_teacher") if loss.name == "video_flow"
        else loss
        for loss in base.losses
    ))
    core = InternW0DeltaArchModel.build_core(spec, config=cfg).to(device=device, dtype=torch.bfloat16)
    model = InternW0DeltaArchModel(cfg, core, vae=nn.Identity(), image_encoder=None)
    sample = _latent_shell_sample(model, masked=False)
    sample.update(
        action_dim_loss_weight=torch.full((6, 3), 0.3, dtype=torch.float64),
        action_loss_weight=torch.full((6,), 1.001, dtype=torch.float32),
        action_loss_weighted_valid_cells=torch.zeros(6, dtype=torch.uint8),
        action_loss_weighted_valid_cells_pool=None,
        action_loss_pool_order=(),
        memory_video_anchor_is_pad=torch.arange(6, dtype=torch.uint8),
        action_teacher=torch.full_like(sample["action"], 0.25),
        video_teacher=torch.tensor([1, 2], dtype=torch.int32),
        global_step=0,
        unused=object(),
    )
    before = {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in sample.items()}
    encoded = model.encode_batch(sample)
    latent_device = encoded["video"].device
    assert encoded["video"].dtype == torch.bfloat16
    for key in ("action_dim_loss_weight", "action_loss_weight"):
        torch.testing.assert_close(encoded[key], sample[key].to(latent_device, torch.float32), rtol=0, atol=0)
    for key in ("action_loss_weighted_valid_cells", "memory_video_anchor_is_pad"):
        torch.testing.assert_close(encoded[key], sample[key].to(latent_device, torch.bool))
    # A teacher key also used as a legacy mask still follows the target dtype policy.
    torch.testing.assert_close(encoded["action_teacher"], sample["action_teacher"].to(latent_device, torch.bfloat16))
    torch.testing.assert_close(encoded["video_teacher"], sample["video_teacher"].to(latent_device))
    assert type(encoded["action_loss_pool_count"]) is int and encoded["action_loss_pool_count"] == 0
    assert type(encoded["global_step"]) is int and encoded["global_step"] == 0
    assert not {
        "action_loss_pool_order", "action_loss_weighted_valid_cells_pool", "memory_video_recent_is_pad", "unused",
    }.intersection(encoded)
    assert sample.keys() == before.keys()
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        else:
            assert value is before[key]


@pytest.mark.parametrize("explicit_cells", (False, True))
def test_action_dimension_padding_only_hides_steps_with_explicit_cells(core, explicit_cells):
    batch = _batch(core, torch.float32, masked=False)
    action = batch["action"]
    batch["action_dim_is_pad"] = torch.ones_like(action[:, 0], dtype=torch.bool)
    batch["action_is_pad"] = torch.zeros_like(action[:, :, 0], dtype=torch.bool)
    batch["action_is_pad"][:, -1] = True
    if explicit_cells:
        batch["action_mask"] = torch.ones_like(action, dtype=torch.bool)

    draw = core.draw(batch)
    runtime = core.add_noise(batch, draw)
    assert not runtime.noised["action"].any()
    assert not runtime.loss_valid_mask["action"].any()
    keys = core.layout.split(runtime.key_valid)["action"]
    if explicit_cells:
        assert not keys.any()
        assert batch["action_mask"].all()
    else:
        assert torch.equal(keys, ~batch["action_is_pad"])


@pytest.mark.parametrize("consumer", ("attention", "noising"))
def test_internw0_mask_hooks_receive_batch_inputs_without_loss_masks(consumer):
    base = _tiny_spec()
    diffusion = base.diffusion
    if consumer == "attention":
        diffusion = replace(diffusion, stream_noising=tuple(
            (stream, replace(policy, value_mask=None)) for stream, policy in diffusion.stream_noising
        ))
    spec = replace(
        base, loss_masks=(), losses=tuple(replace(loss, loss_mask=None) for loss in base.losses),
        attention_masks=base.attention_masks if consumer == "attention" else None, diffusion=diffusion,
    )
    cfg = InternW0DeltaConfig(dtype="float32")
    core = InternW0DeltaArchModel.build_core(spec, config=cfg)
    model = InternW0DeltaArchModel(cfg, core, vae=nn.Identity(), image_encoder=None)
    sample = _latent_shell_sample(model, masked=True)
    sample["memory_video_anchor_is_pad"] = torch.tensor([1, 0, 0, 0, 0, 0], dtype=torch.uint8)
    encoded = model.encode_batch(sample)
    for key in ("video_spatial_valid_mask", "action_mask", "action_is_pad", "action_dim_is_pad"):
        torch.testing.assert_close(encoded[key], sample[key].bool())

    runtime = core.add_noise(encoded, core.draw(encoded))
    if consumer == "attention":
        assert encoded["memory_video_anchor_is_pad"].dtype == torch.bool
        assert "image_is_pad" in encoded
        assert runtime.key_valid is not None and not runtime.key_valid[0, 0]
        key_valid, query_valid = spec.attention_masks(
            {"action_dim_is_pad": encoded["action_dim_is_pad"]},
            spec, spec.build_layout(), {"video": encoded["video"], "action": encoded["action"]},
        )
        assert key_valid is None and not query_valid
    else:
        assert "image_is_pad" not in encoded and "memory_video_anchor_is_pad" not in encoded
        spatial, _, _ = _expected_masks()
        assert not runtime.noised["video"].masked_select(~spatial[:, None, None]).any()
        assert not runtime.noised["action"].masked_select(~_valid_action(encoded, encoded["action"])).any()


class _Difference(LossObjective):
    """Expose unreduced errors without an implicit cast to float32."""

    def __call__(self, prediction, target, *, valid_mask=None):
        raise AssertionError("MaskedMean must use unreduced errors")

    def unreduced(self, prediction, target):
        return prediction - target


def test_delta_rope_places_identity_padding_before_the_half_frame_queries():
    spec = _tiny_spec(align_to=16)
    core = InternW0DeltaArchModel.build_core(spec, config=InternW0DeltaConfig(dtype="float32"))
    table = core.blocks["video"]._freqs
    geo = spec.geometry
    padding = table[geo.video_seq_len:geo.padded_seq_len]
    assert padding.shape[0] == 2
    torch.testing.assert_close(padding, torch.ones_like(padding), rtol=0, atol=0)
    queries = table[geo.padded_seq_len:]
    phase = torch.full((geo.tokens_per_frame,), 2.5, dtype=torch.float64)
    torch.testing.assert_close(queries[:, 0, 0], torch.polar(torch.ones_like(phase), phase), rtol=0, atol=0)


@pytest.mark.parametrize("backend", ("dense", "flex"))
@pytest.mark.parametrize("align_to", (1, 16))
def test_alignment_padding_is_masked_without_batch_padding_flags(align_to, backend):
    """An omitted pad field and an all-valid pad field must expose the same keys."""
    cfg = InternW0DeltaConfig(dtype="float32")
    spec = _tiny_spec(align_to=align_to)
    if backend == "flex":
        spec = replace(spec, attention_backend="flex", attention_block_size=128)
    core = InternW0DeltaArchModel.build_core(spec, config=cfg)
    batch = _batch(core, torch.float32, masked=False)
    batch_size = batch["video"].shape[0]
    draw = core.draw(batch)
    implicit = core.add_noise(batch, draw)
    explicit = core.add_noise({
        **batch, "image_is_pad": torch.zeros(batch_size, 9, dtype=torch.bool), "attention_keys_valid": True,
    }, draw)
    geo = spec.geometry
    if align_to == 1:
        assert implicit.key_valid is None
    else:
        assert (geo.video_seq_len, geo.padded_seq_len) == (30, 32)
        assert implicit.key_valid is not None
        expected = ~core.layout.labels_of("is_padding")
        assert torch.equal(implicit.key_valid, expected.expand(batch_size, -1))
    plan = core.plans[0]
    implicit_mask = replace(plan, key_valid=implicit.key_valid).dense_bool()
    explicit_mask = replace(plan, key_valid=explicit.key_valid).dense_bool()
    assert torch.equal(implicit_mask.expand_as(explicit_mask), explicit_mask)


def test_key_padding_decision_matches_the_folded_attention_masks():
    config = InternW0DeltaConfig(dtype="float32")
    spec = replace(_tiny_spec(), attention_backend="flex", attention_block_size=128)
    core = InternW0DeltaArchModel.build_core(spec, config=config)
    shell = InternW0DeltaArchModel(config, core, vae=nn.Identity())
    collate = InternW0DeltaPreprocessor.from_config(config, InternW0DataConfig())
    sample = _latent_shell_sample(shell, masked=False)
    row = {key: value[0] for key, value in sample.items()}
    row["action_mask"] = torch.ones(3, 3, dtype=torch.bool)
    row["action_mask"][:, 0] = False
    row["image_is_pad"] = torch.zeros(9, dtype=torch.bool)

    row["video_spatial_valid_mask"] = torch.ones(
        spec.geometry.frame_height, spec.geometry.frame_width, dtype=torch.bool,
    )

    def check(expected):
        prepared = collate([row])
        encoded = shell.encode_batch(prepared.to_sample())
        key_valid, queries = spec.attention_masks(encoded, spec, core.layout, encoded)
        assert (key_valid is None) == expected
        if expected:
            assert not queries
        else:
            assert queries["video"].all()
        return encoded

    assert check(True)["attention_keys_valid"] is True
    row["image_is_pad"][1] = True
    assert check(True)["attention_keys_valid"] is True
    row["image_is_pad"][1:5] = True
    assert check(False)["attention_keys_valid"] is False
    row["image_is_pad"].zero_()
    row["action_mask"][0] = False
    encoded = check(False)
    assert encoded["attention_keys_valid"] is False
    with pytest.raises(ValueError, match="conflicts"):
        spec.attention_masks({**encoded, "attention_keys_valid": True}, spec, core.layout, encoded)


def test_masked_mean_has_exact_value_gradient_empty_behavior_and_shape_check():
    element = torch.tensor([1.0, 9.0, 999.0], requires_grad=True)
    inputs = ReduceInputs(element, torch.zeros_like(element), valid_mask=torch.tensor([True, True, False]))
    reducer = MaskedMean(distributed=True)
    value = reducer(_Difference(), inputs)
    torch.testing.assert_close(value, torch.tensor(5.0))
    torch.testing.assert_close(torch.autograd.grad(value, element)[0], torch.tensor([0.5, 0.5, 0.0]))
    local = MaskedMean(distributed=False)(_Difference(), inputs)
    torch.testing.assert_close(local, torch.tensor(5.0))
    empty = reducer(_Difference(), replace(inputs, valid_mask=torch.zeros(3, dtype=torch.bool)))
    assert empty.requires_grad and empty.item() == 0
    assert not torch.autograd.grad(empty, element)[0].any()
    with pytest.raises(ValueError, match="shape"):
        reducer(_Difference(), replace(inputs, valid_mask=torch.ones(3, 1, dtype=torch.bool)))


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_action_pool_preserves_empty_denominator_floor_for_low_precision_errors(dtype):
    error = torch.ones((1, 2, 4), dtype=dtype, requires_grad=True)
    batch = {"action_loss_weighted_valid_cells_pool": torch.tensor([[True, False]])}
    inputs = ReduceInputs(error, torch.zeros_like(error), context=ReducerContext(batch=batch))
    term, = _tiny_spec().losses_of(head="action_flow")
    value = replace(term.reducer, distributed=False)(_Difference(), inputs)
    torch.testing.assert_close(value, torch.tensor(1.0))
    grad, = torch.autograd.grad(value, error)
    torch.testing.assert_close(grad, torch.full_like(error, 1 / error.numel()), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_distributed_masked_mean_accumulates_low_precision_errors_in_fp32(dtype):
    error = torch.ones(65536, dtype=dtype, requires_grad=True)
    value = MaskedMean(distributed=True)(_Difference(), ReduceInputs(error, torch.zeros_like(error)))
    torch.testing.assert_close(value, torch.tensor(1.0))
    (grad,) = torch.autograd.grad(value, error)
    torch.testing.assert_close(grad, torch.full_like(error, 1 / error.numel()), rtol=0, atol=0)


@pytest.mark.parametrize("attention", [True, False])
def test_input_projections_are_shared_only_within_one_forward(attention):
    from loongforge.embodied import input_masks

    spec = _tiny_spec()
    if not attention:
        spec = replace(spec, attention_masks=None)
    core = _build_core(spec)
    batch = _batch(core, torch.float32, masked=True)
    batch.update(context=torch.ones(6, 5, spec.condition("text").width),
                 proprio=torch.zeros(6, spec.condition("proprio").source_width))
    events = []
    core.register_step_hook(lambda model, event, value: events.append(value) if event == "draw" else None)
    with (
        patch.object(input_masks.F, "adaptive_avg_pool2d", wraps=input_masks.F.adaptive_avg_pool2d) as spatial,
        patch.object(input_masks, "_patch_canvas_valid", wraps=input_masks._patch_canvas_valid) as patches,
        patch.object(input_masks, "_cell_valid", wraps=input_masks._cell_valid) as cells,
        patch.object(input_masks, "fold_causal_frame_padding", wraps=input_masks.fold_causal_frame_padding) as frames,
    ):
        for step in (1, 2):
            loss, _ = core(batch)
            assert torch.isfinite(loss)
            assert [op.call_count for op in (spatial, patches, cells, frames)] == [step] * 4
            batch["video_spatial_valid_mask"].logical_not_()
            batch["action_mask"].logical_not_()
    for name in ("video", "action"):
        assert not torch.equal(events[0].value_masks[name], events[1].value_masks[name])
