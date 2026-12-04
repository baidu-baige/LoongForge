# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
"""Regression checks for the VPP2 factory-local action training strategy."""

from dataclasses import replace
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from loongforge.embodied.model.arch.builder import DiffusionDraw, WorldModel
from vpp2_action_reference import (
    WanActionScheduler,
    weighted_action_loss,
)
from loongforge.embodied.model.arch.factory.vpp2.config import Vpp2Config
from loongforge.embodied.model.arch.factory.vpp2.modeling import (
    Vpp2ArchModel,
    _action_loss_is_pad,
)
from loongforge.embodied.model.arch.losses import WeightRamp
from test_arch_blocks import tiny_spec
from test_arch_world_model import fake_batch


def action_core(spec=None):
    spec = tiny_spec("vpp2") if spec is None else spec
    core = Vpp2ArchModel.build_core(spec)
    Vpp2ArchModel.freeze_modules(SimpleNamespace(core=core))
    return core


def test_runtime_fields_are_not_provider_arguments():
    cfg = Vpp2Config(video_prefix_frames=3,
                     projection_init_checkpoint="vpp2_projection_init_seed42.pt")
    assert cfg.provider_kwargs() == {"video_prefix_frames": 3}
    assert cfg.build_spec().geometry.latent_channels == 16


def _rng_trainer(seed, set_seed_by_rank, resume):
    """A ``FinetuneTrainer`` carrying only the fields ``_reset_training_rng_once`` reads."""
    from loongforge.embodied.train.trainers.supervised.finetune_trainer import (
        FinetuneTrainer)

    trainer = FinetuneTrainer.__new__(FinetuneTrainer)
    trainer.training_args = SimpleNamespace(
        seed=seed, set_seed_by_rank=set_seed_by_rank, resume=resume)
    trainer._training_rng_initialized = False
    return trainer


@pytest.mark.parametrize("rank", [0, 3])
def test_training_rng_uses_trainer_seed_and_rank_once(rank, monkeypatch):
    import torch.distributed as dist

    from loongforge.embodied.train.utils import utils

    def draw():
        return random.random(), np.random.rand(), torch.rand(8)

    monkeypatch.setattr(dist, "is_initialized", lambda: True, raising=False)
    monkeypatch.setattr(dist, "get_rank", lambda: rank, raising=False)
    seed = 42
    trainer = _rng_trainer(seed, set_seed_by_rank=True, resume=False)
    utils.set_seed(seed + rank)
    expected_first, expected_next = draw(), draw()
    # Simulate RNG consumed by model/loader construction before the reset.
    utils.set_seed(999)
    draw()
    trainer._reset_training_rng_once()
    first = draw()
    # A repeated call must continue the stream, even with a different seed.
    trainer.training_args.seed = seed + 1
    trainer._reset_training_rng_once()
    next_ = draw()
    for actual, expected in ((first, expected_first), (next_, expected_next)):
        assert actual[:2] == expected[:2]
        assert torch.equal(actual[2], expected[2])


def test_training_rng_reset_needs_the_flag_and_preserves_resume_state(monkeypatch):
    from loongforge.embodied.train.utils import utils

    utils.set_seed(987)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state().clone()
    calls = []
    monkeypatch.setattr(utils, "set_seed", lambda *a: calls.append(a))

    # Without --set_seed_by_rank the reset never runs.
    off = _rng_trainer(137, set_seed_by_rank=False, resume=False)
    off._reset_training_rng_once()
    assert not calls
    assert not off._training_rng_initialized

    # Resume must not overwrite the restored RNG state.
    resumed = _rng_trainer(137, set_seed_by_rank=True, resume=True)
    resumed._reset_training_rng_once()
    assert not calls
    assert resumed._training_rng_initialized
    assert random.getstate() == python_state
    actual_numpy = np.random.get_state()
    assert actual_numpy[0] == numpy_state[0]
    assert np.array_equal(actual_numpy[1], numpy_state[1])
    assert actual_numpy[2:] == numpy_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_state)


@pytest.mark.parametrize("freeze_str", ["", "core.blocks.video,core.heads.video_flow"])
def test_existing_trainer_freeze_hook_and_module_paths(freeze_str):
    from loongforge.embodied.train.trainers.supervised.finetune_trainer import FinetuneTrainer

    spec = tiny_spec("vpp2")
    core = Vpp2ArchModel.build_core(spec)
    wrapper = torch.nn.Module()
    wrapper.core = core
    wrapper.freeze_modules = lambda: Vpp2ArchModel.freeze_modules(wrapper)
    missing = []
    trainer = SimpleNamespace(
        model=wrapper,
        logger=SimpleNamespace(
            log_frozen_module=lambda path: None,
            log_freeze_not_found=lambda *args: missing.append(args),
        ),
    )
    assert all(p.requires_grad for p in core.blocks["video"].parameters())
    FinetuneTrainer._freeze_modules(trainer, freeze_str)
    assert not missing
    assert all(not p.requires_grad for p in core.blocks["video"].parameters())
    assert all(not p.requires_grad for p in core.heads["video_flow"].parameters())
    assert all(p.requires_grad for p in core.blocks["action"].parameters())
    core.train()
    assert not core.blocks["video"].training
    assert not core.heads["video_flow"].training


def test_video_is_frozen_without_changing_shared_forward(monkeypatch):
    from test_arch_gate import make_shell, pixel_batch

    shell = make_shell(tiny_spec("vpp2")).train()
    core = shell.core
    assert Vpp2ArchModel.core_cls is WorldModel
    assert type(core) is WorldModel
    assert core.frozen_streams == ("video",)
    observed = {}
    core.register_step_hook(lambda model, event, value: observed.update({event: value}))
    run = core.engine.run

    def record_run(*args, **kwargs):
        observed["engine_timesteps"] = kwargs["timesteps"]
        return run(*args, **kwargs)

    monkeypatch.setattr(core.engine, "run", record_run)
    sample = pixel_batch(shell)
    sample["proprio"].requires_grad_()
    before = {
        name: value.clone() for name, value in core.state_dict().items()
        if name.startswith(("blocks.video.", "heads.video_flow."))
    }
    video_head_calls = []
    hook = core.heads["video_flow"].register_forward_hook(
        lambda *args: video_head_calls.append(True)
    )
    try:
        loss, metrics = shell(sample)
        loss.backward()
    finally:
        hook.remove()
    assert not video_head_calls
    assert isinstance(observed["draw"], DiffusionDraw)
    for name in ("video", "action"):
        assert torch.equal(observed["engine_timesteps"][name],
                           observed["runtime"].model_timesteps[name])
    assert torch.equal(observed["runtime"].timesteps["video"], torch.ones(2))
    assert tuple(h.name for h in core.spec.heads) == ("action_flow",)
    assert tuple(loss.head for loss in core.spec.losses) == ("action_flow",)
    assert not core.blocks["video"].training
    assert all(p.grad is None for p in core.blocks["video"].parameters())
    assert all(p.grad is None for p in core.heads["video_flow"].parameters())
    assert core.condition_encoders["proprio"].weight.grad.abs().sum() > 0
    assert sample["proprio"].grad.abs().sum() > 0
    assert torch.equal(metrics["loss_action"], loss.detach())
    assert metrics["loss_video"] == 0
    assert torch.isfinite(loss)
    torch.optim.AdamW(
        [p for p in core.parameters() if p.requires_grad],
        lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01,
    ).step()
    for name, value in before.items():
        assert torch.equal(value, core.state_dict()[name]), name


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_noise_and_timestep_rng_order(dtype):
    core = action_core()
    batch = fake_batch(core.spec)
    for stream in core.spec.streams:
        batch[stream.batch_key] = batch[stream.batch_key].to(dtype)
    video = batch[core.spec.stream("video").batch_key]
    action = batch[core.spec.stream("action").batch_key]
    torch.manual_seed(42)
    expected_video_noise = torch.randn_like(video)
    expected_action_noise = torch.randn_like(action)
    u = torch.rand(action.shape[0], dtype=torch.float32)
    expected_t = (5 * u / (1 + 4 * u) * 1000).to(dtype)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(42)
    draw = core.draw(batch)
    assert isinstance(draw, DiffusionDraw)
    runtime = core.add_noise(batch, draw)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert torch.equal(runtime.noise["video"], expected_video_noise)
    assert torch.equal(runtime.noise["action"], expected_action_noise)
    assert torch.equal(runtime.model_timesteps["action"], expected_t)
    assert torch.equal(runtime.model_timesteps["video"],
                       torch.full((video.shape[0],), 1000.0, dtype=dtype))
    assert torch.equal(runtime.timesteps["action"], expected_t / 1000)
    assert torch.equal(runtime.noised["video"], expected_video_noise)
    sigma = (expected_t / 1000).to(dtype).view(-1, 1, 1)
    assert torch.equal(
        runtime.noised["action"],
        (1 - sigma) * action + sigma * expected_action_noise,
    )
    assert torch.equal(runtime.targets["action"], expected_action_noise - action)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("padding", ["none", "pad", "terminal", "all"])
def test_generic_action_loss_matches_previous_runtime(dtype, padding):
    spec = tiny_spec("vpp2")
    spec = replace(spec, losses=tuple(
        replace(term, ramp=WeightRamp(0, 10, 0.5, 1.5))
        if term.head == "action_flow" else term for term in spec.losses))
    core = action_core(spec)
    batch = fake_batch(core.spec)
    for stream in core.spec.streams:
        batch[stream.batch_key] = batch[stream.batch_key].to(dtype)
    if padding != "none":
        batch["action_is_pad"] = torch.tensor(
            [[False, False, True, True], [True, True, True, True]])
        if padding == "all":
            batch["action_is_pad"].fill_(True)
        if padding == "terminal":
            batch["action_terminal_mask"] = torch.tensor(
                [[False, False, True, False], [False, True, False, False]])
        batch["action_loss_is_pad"] = _action_loss_is_pad(batch).clone()
    runtime = core.add_noise(batch, core.draw(batch))
    prediction = torch.randn_like(runtime.targets["action"]).requires_grad_()
    expected = weighted_action_loss(
        prediction, runtime.targets["action"], runtime.model_timesteps["action"],
        WanActionScheduler(5.0), _action_loss_is_pad(batch))
    total, metrics = core.compute_losses(
        None, runtime, {"action_flow": prediction}, step=7, batch=batch)
    torch.testing.assert_close(metrics["loss_action_flow"], expected, rtol=0, atol=0)
    torch.testing.assert_close(total, 1.2 * expected, rtol=0, atol=0)
    assert torch.equal(metrics["loss"], total.detach())
    total.backward()
    assert prediction.grad is not None
    if padding == "all":
        assert total == 0
        assert torch.count_nonzero(prediction.grad) == 0


@pytest.mark.parametrize("invalid", ["subset", "shape", "missing", "explicit", "context_mask"])
def test_runtime_rejects_invalid_action_masks(invalid):
    from test_arch_gate import make_shell, pixel_batch

    shell = make_shell(tiny_spec("vpp2"))
    sample = pixel_batch(shell)
    sample["action_is_pad"] = torch.zeros(2, 4, dtype=torch.bool)
    sample["action_terminal_mask"] = torch.zeros(2, 4, dtype=torch.bool)
    if invalid == "subset":
        sample["action_terminal_mask"][:, 0] = True
    elif invalid == "shape":
        sample["action_terminal_mask"] = torch.zeros(2, 3, dtype=torch.bool)
    elif invalid == "missing":
        del sample["action_is_pad"]
    elif invalid == "context_mask":
        del sample["context_mask"]
    else:
        sample["action_loss_is_pad"] = torch.ones(2, 4, dtype=torch.bool)
    with pytest.raises(ValueError):
        shell.encode_batch(sample)


def test_terminal_mask_does_not_infer_tail_supervision():
    padding = torch.tensor([[False, True, True, True]])
    assert torch.equal(_action_loss_is_pad({"action_is_pad": padding}), padding)
    terminal = torch.tensor([[False, True, False, False]])
    assert torch.equal(
        _action_loss_is_pad({
            "action_is_pad": padding, "action_terminal_mask": terminal,
        }),
        torch.tensor([[False, False, True, True]]),
    )
    with pytest.raises(ValueError, match="subset"):
        _action_loss_is_pad({
            "action_is_pad": padding,
            "action_terminal_mask": torch.ones_like(padding),
        })


def split_attention_case(key_valid=None):
    from loongforge.embodied.model.arch.builder import join_stream_visibility
    from loongforge.embodied.model.arch.streams.state import QKV
    from loongforge.embodied.model.arch.visibility.mask import AttentionPlan

    spec = tiny_spec("vpp2")
    layout = spec.build_layout()
    plan = AttentionPlan.from_visibility(
        join_stream_visibility(spec.visibility), layout, key_valid=key_valid)
    qkvs = {
        segment.stream: QKV(*(
            torch.randn(2, segment.length, 2, 8, requires_grad=True)
            for _ in range(3)))
        for segment in layout.segments
    }
    return layout, plan, qkvs


def test_split_mask_reused_and_rebuilt_for_new_batch_and_active_streams(monkeypatch):
    from loongforge.embodied.model.arch.streams.engine import (
        SplitStreamAttention)
    from loongforge.embodied.model.arch.visibility.mask import AttentionPlan

    layout, plan, qkvs = split_attention_case()
    override = SplitStreamAttention()
    calls, checks = [], []
    dense = AttentionPlan.dense_bool
    any_ = torch.Tensor.any

    def record_dense(self):
        calls.append(self)
        return dense(self)

    def record_any(self, *args, **kwargs):
        checks.append(self.device.type)
        return any_(self, *args, **kwargs)

    monkeypatch.setattr(AttentionPlan, "dense_bool", record_dense)
    monkeypatch.setattr(torch.Tensor, "any", record_any)
    for layer in range(4):
        override.run_attention(layer, qkvs, plan, layout)
    assert len(calls) == 1
    assert checks and set(checks) == {"cpu"}
    count = len(checks)
    override.run_attention(4, qkvs, plan, layout)
    assert len(checks) == count
    override.run_attention(5, {"video": qkvs["video"]}, plan, layout)
    assert len(calls) == 2
    valid = torch.ones(2, layout.total, dtype=torch.bool)
    valid[:, -1] = False
    new_plan = replace(plan, key_valid=valid)
    override.run_attention(0, qkvs, new_plan, layout)
    assert len(calls) == 3
    assert len(override._masks) == 1
    _, mask = override._prepare_mask(
        layout.stream_names, new_plan, layout, torch.device("cpu"))
    assert not mask[..., -1].any()
    _, migrated = override._prepare_mask(
        layout.stream_names, new_plan, layout, torch.device("meta"))
    assert migrated.device.type == "meta"
    assert mask.device.type == "cpu"


def test_split_unconstrained_single_stream_mask_uses_requested_device():
    from loongforge.embodied.model.arch.streams.engine import (
        SplitStreamAttention)

    layout, plan, _ = split_attention_case()
    plan = replace(plan, structural=None)
    override = SplitStreamAttention()
    sub_layout, mask = override._prepare_mask(
        ("video",), plan, layout, torch.device("meta"))
    assert sub_layout.stream_names == ("video",)
    assert mask.device.type == "meta"


@pytest.mark.parametrize("invalid", ["bidirectional", "edge", "padded_edge"])
def test_split_attention_rejects_illegal_frozen_visibility(invalid):
    from loongforge.embodied.model.arch.streams.engine import (
        SplitStreamAttention)

    layout, plan, qkvs = split_attention_case()
    if invalid == "bidirectional":
        plan = replace(plan, structural=None)
    else:
        structural = plan.structural.clone()
        structural[0, -1] = True
        valid = torch.ones(2, layout.total, dtype=torch.bool)
        valid[:, -1] = invalid != "padded_edge"
        plan = replace(plan, structural=structural, key_valid=valid)
    with pytest.raises(ValueError, match="must not attend"):
        SplitStreamAttention().run_attention(0, qkvs, plan, layout)


@pytest.mark.parametrize("padding", [False, True])
def test_split_attention_cached_mask_preserves_outputs_and_gradients(padding):
    from loongforge.embodied.model.arch.streams.engine import (
        SplitStreamAttention)
    from loongforge.embodied.model.arch.streams.state import QKV

    layout, plan, qkvs = split_attention_case()
    if padding:
        valid = torch.ones(2, layout.total, dtype=torch.bool)
        valid[0, -1] = False
        valid[1, 1] = False
        plan = replace(plan, key_valid=valid)
    refs = {
        name: QKV(*(tensor.detach().clone().requires_grad_()
                    for tensor in (bundle.q, bundle.k, bundle.v)))
        for name, bundle in qkvs.items()
    }
    override = SplitStreamAttention()
    override.run_attention(0, qkvs, plan, layout)
    outputs = override.run_attention(1, qkvs, plan, layout)
    expected = {}
    mask = plan.dense_bool()
    for segment in layout.segments:
        name = segment.stream
        bundle = refs[name]
        rows = mask[..., segment.start:segment.stop, :]
        if name == "video":
            k, v = bundle.k, bundle.v
            rows = rows[..., segment.start:segment.stop]
        else:
            k = torch.cat([refs[n].k for n in layout.stream_names], dim=1)
            v = torch.cat([refs[n].v for n in layout.stream_names], dim=1)
        with torch.set_grad_enabled(name != "video"):
            expected[name] = torch.nn.functional.scaled_dot_product_attention(
                bundle.q.transpose(1, 2), k.transpose(1, 2),
                v.transpose(1, 2), attn_mask=rows).transpose(1, 2).contiguous()
        torch.testing.assert_close(outputs[name], expected[name], rtol=0, atol=0)
    assert not outputs["video"].requires_grad
    outputs["action"].square().sum().backward()
    expected["action"].square().sum().backward()
    for name in qkvs:
        for actual, reference in zip(
                (qkvs[name].q, qkvs[name].k, qkvs[name].v),
                (refs[name].q, refs[name].k, refs[name].v)):
            if reference.grad is None:
                assert actual.grad is None
            else:
                torch.testing.assert_close(
                    actual.grad, reference.grad, rtol=0, atol=0)
