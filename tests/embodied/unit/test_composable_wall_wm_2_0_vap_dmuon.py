# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VAP optimizer boundaries, gradient accumulation and activation checkpointing."""

import math
import sys
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import load_file

from loongforge.models.embodied.composable.factory import WallWm20VapArchModel, WallWm20VapConfig
from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap import export_to_upstream_safetensors
from loongforge.engines.torch.optimizer.dmuon import DMuonOptimizerAdapter
from loongforge.training.embodied.sft import FinetuneTrainer
from loongforge.training.torch_args import TrainingArgs

from tests.embodied.unit.test_composable_wall_wm_2_0_vap_checkpoint import _VAE, _pixels
from tests.embodied.unit.test_composable_wall_wm_2_0_vap_training import _config


def _shell(**kwargs):
    cfg = _config(**kwargs)
    core = WallWm20VapArchModel.build_core(cfg.build_spec(), config=cfg)
    return WallWm20VapArchModel(cfg, core=core, vae=_VAE())


def test_all_muon_matrices_have_one_callable_boundary():
    with torch.device("meta"):
        cfg = WallWm20VapConfig()
        core = WallWm20VapArchModel.build_core(cfg.build_spec(), config=cfg)
    units = tuple(WallWm20VapArchModel.sharding_plan.sharding_units(core))
    assert len(units) == len(set(units)) == 131
    video, action = core.blocks["video_text"], core.blocks["action"]
    assert units[:9] == (
        video.video_patch_embedding, video.video_identity, video.text_input_projector,
        video.time.time_embedding, video.time.time_projection, action.action_encoder,
        action.action_identity, action.time.time_embedding, action.time.time_projection,
    )
    covered = Counter(p for module in units for p in module.parameters())
    expected = {module.weight for module in core.modules() if isinstance(module, torch.nn.Linear)}
    muon = WallWm20VapArchModel.sharding_plan.muon_weights(core)
    assert len(muon) == 492 and muon == expected
    assert len(set(core.parameters()) - muon) == 741
    assert set(covered.values()) == {1} and muon.issubset(covered)
    root = {name for name, p in core.named_parameters() if p not in covered}
    assert len(root) == 60 and all(name.endswith(".modulation") for name in root)


def test_missing_sharding_plan_is_rejected_before_the_storage_cast(monkeypatch):
    from loongforge.engines.torch.distributed.parallel import _wrap_dmuon_fsdp

    model = _shell()
    monkeypatch.setattr(model, "sharding_plan", None)
    cast = Mock()
    monkeypatch.setattr(model, "to", cast)
    with pytest.raises(ValueError, match="no sharding plan"):
        _wrap_dmuon_fsdp(model, TrainingArgs(), None, torch.bfloat16)
    cast.assert_not_called()


def test_unfrozen_vae_is_rejected_before_sharding_changes_parameters():
    model = _shell()
    model.vae.requires_grad_(True)
    before = dict(model.named_parameters())
    original_dtype = model._dtype
    with pytest.raises(ValueError, match="frozen"):
        model.convert_to_fsdp(mesh=SimpleNamespace(ndim=1), mp_policy=SimpleNamespace(param_dtype=torch.bfloat16),
                              use_dmuon=True)
    assert original_dtype == model._dtype
    assert all(before[name] is p for name, p in model.named_parameters())


def test_vap_rejects_non_paired_joint_mapping_even_if_all_local_blocks_are_reachable():
    from loongforge.models.embodied.composable.streams import LayerMapping

    spec = _config().build_spec()
    group, = spec.attention_groups
    strided = tuple(replace(s, layer_mapping=LayerMapping.STRIDED, stride=2) for s in group.streams)
    assert strided[0].resolve_layer_index_map(3) == {0: 0, 2: 1}
    with pytest.raises(ValueError, match="one-to-one"):
        WallWm20VapArchModel.build_core(
            replace(spec, attention_groups=(replace(group, streams=strided, num_layers=3),)))


@pytest.mark.parametrize("checkpoint", [False, True])
def test_tensor_boundaries_execute_and_recompute(checkpoint):
    model = _shell(mot_checkpoint_mixed_attn=checkpoint)
    counts = Counter()
    layers = set(model.sharding_plan.layer_modules(model.core))
    units = set(model.sharding_plan.sharding_units(model.core))

    def before(module, inputs):
        counts[module] += 1
        assert isinstance(inputs[0], torch.Tensor)

    def after(module, inputs, outputs):
        assert torch.is_tensor(outputs) or (isinstance(outputs, tuple) and all(map(torch.is_tensor, outputs)))

    for module in units:
        module.register_forward_pre_hook(before)
        module.register_forward_hook(after)
    loss, _ = model(_pixels(model), iteration=1)
    assert counts == Counter(units)
    loss.backward()
    assert counts == Counter(units) + (Counter(layers) if checkpoint else Counter())
    assert all(p.grad is not None for p in model.core.parameters())


def test_compile_preserves_state_names_and_excludes_collective_hooks(monkeypatch):
    calls = []

    def compile_forward(fn, **kwargs):
        calls.append(fn.__self__)
        return fn

    monkeypatch.setattr(torch, "compile", compile_forward)
    model = _shell(compile_blocks=True)
    assert calls == list(model.sharding_plan.layer_modules(model.core))
    assert model.state_dict().keys() == _shell().state_dict().keys()


@pytest.mark.parametrize("hybrid", [False, True])
def test_dmuon_precedes_sharding_and_preserves_momentum_dtype(monkeypatch, hybrid):
    model = _shell()
    mesh = {"shard": object(), "replica": object()}

    class Mesh:
        device_type = "cpu" if hybrid else "cuda"
        ndim = 2 if hybrid else 1
        mesh_dim_names = ("replica", "shard") if hybrid else ("fsdp",)

        def __getitem__(self, k):
            return mesh[k]

    device_mesh = Mesh()
    events = []

    def dedicate(shell, shard, **kwargs):
        assert shell is model and shard is (mesh["shard"] if hybrid else device_mesh)
        assert kwargs["replicate_mesh"] is (mesh["replica"] if hybrid else None)
        assert kwargs["param_policy"]["defaults"] == dict(param_dtype=torch.bfloat16, optim_dtype=torch.bfloat16)
        assert all(kwargs["hook_boundary_predicate"](m) for m in shell.sharding_plan.sharding_units(shell.core))
        assert not kwargs["hook_boundary_predicate"](shell.vae)
        group_key = kwargs["assignment_group_key_fn"]
        groups = Counter(group_key(n, p) for n, p in shell.named_parameters() if kwargs["predicate"](n, p))
        assert groups == {"0": 16, "1": 16, None: 12}
        for name, p in shell.named_parameters():
            parts = name.split(".")
            if kwargs["predicate"](name, p):
                assert group_key(name, p) == (parts[4] if parts[3:4] == ["blocks"] else None)
        events.append("dedicate")

    def shard(module, **kwargs):
        assert kwargs["mesh"] is device_mesh
        if module is model:
            assert kwargs["ignored_params"] == set(model.vae.parameters())
            assert kwargs["reshard_after_forward"] is None
        events.append(module)

    monkeypatch.setitem(sys.modules, "dmuon", SimpleNamespace(dedicate_params=dedicate))
    monkeypatch.setattr(torch.distributed.fsdp, "fully_shard", shard)
    move = Mock(return_value=model)
    monkeypatch.setattr(model, "to", move)
    policy = SimpleNamespace(param_dtype=torch.bfloat16)
    model.convert_to_fsdp(mesh=device_mesh, mp_policy=policy, use_dmuon=True)
    assert model._dtype == torch.bfloat16
    move.assert_called_once_with(device=torch.device(device_mesh.device_type))
    assert events == ["dedicate", *model.sharding_plan.sharding_units(model.core), model]


@pytest.mark.parametrize("fsdp_norm,dmuon_norm,expected", [
    (3., 4., 5.),
    (3e154, 4e154, 5e154),
    (math.inf, math.nan, math.nan),
    (math.nan, math.inf, math.nan),
])
def test_dmuon_reports_each_norm_without_a_second_clip(monkeypatch, fsdp_norm, dmuon_norm, expected):
    stats = SimpleNamespace(total_norm=dmuon_norm, as_dict=lambda: {"clip_coef": 0.25})
    muon = Mock(return_value=stats)
    fsdp = Mock(return_value=fsdp_norm)
    monkeypatch.setitem(sys.modules, "dmuon", SimpleNamespace(clip_grad_norm_=muon))
    monkeypatch.setattr("loongforge.engines.torch.optimizer.dmuon.clip_gradients", fsdp)
    inner = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
    model = torch.nn.Linear(1, 1)
    opt = DMuonOptimizerAdapter(inner, model, scheduler_peak_lr=0.1)
    assert opt.clip_grad_norm(1.0) == pytest.approx(expected, nan_ok=True)
    metrics = {"fsdp_norm": fsdp_norm, "dmuon_norm": dmuon_norm}
    assert opt.last_dmuon_clip_stats == stats.as_dict()
    assert opt.last_clip_metrics == pytest.approx(metrics, nan_ok=True)
    fsdp.assert_called_once_with(model, 1.)
    muon.assert_called_once_with(inner, 1.)


def test_clip_metrics_do_not_replace_model_outputs_or_leak_across_steps(monkeypatch):
    stats = SimpleNamespace(total_norm=4.0, as_dict=lambda: {"total_norm": 4.0})
    clip = Mock(return_value=stats)
    monkeypatch.setitem(sys.modules, "dmuon", SimpleNamespace(clip_grad_norm_=clip))
    monkeypatch.setattr("loongforge.engines.torch.optimizer.dmuon.clip_gradients", lambda model, limit: 3.0)
    model = torch.nn.Linear(1, 1)
    opt = DMuonOptimizerAdapter(torch.optim.SGD(model.parameters(), lr=0.1), model, scheduler_peak_lr=0.1)
    trainer = FinetuneTrainer(TrainingArgs(clip_grad=1., check_for_nan_in_loss_and_grad=False), None, None)
    trainer.optimizer = opt
    trainer.lr_scheduler = Mock()
    trainer._stage_timers = lambda _: nullcontext()
    trainer._run_forward_backward_block = lambda: {"loss": 1.25, "fsdp_norm": 9.0}
    metrics, norm = trainer._train_step()
    assert norm == 5.0
    assert metrics == {"loss": 1.25, "fsdp_norm": 9.0, "dmuon_norm": 4.0}
    opt.zero_grad()
    assert opt.last_clip_metrics == {}
    trainer.training_args = replace(trainer.training_args, clip_grad=0.)
    trainer._compute_grad_norm = lambda: 7.0
    metrics, norm = trainer._train_step()
    assert norm == 7.0 and "dmuon_norm" not in metrics
    assert clip.call_count == 1


def test_unrelated_optimizer_cannot_publish_arbitrary_clip_metrics():
    trainer = FinetuneTrainer(TrainingArgs(clip_grad=1., check_for_nan_in_loss_and_grad=False), None, None)
    trainer.optimizer = SimpleNamespace(step=Mock(), last_clip_metrics={"loss": 99., "other_loss": 88.})
    trainer.lr_scheduler = Mock()
    trainer._stage_timers = lambda _: nullcontext()
    trainer._run_forward_backward_block = lambda: {"loss": 1.25}
    trainer._clip_gradients = lambda _: 3.0
    metrics, norm = trainer._train_step()
    assert metrics == {"loss": 1.25} and norm == 3.0


def test_export_consolidated_dmuon_weights_and_reject_placeholders(tmp_path):
    shell = _shell()
    state = shell.state_dict()
    export_to_upstream_safetensors(shell, tmp_path / "local.safetensors", reference=_shell())
    export_to_upstream_safetensors(state, tmp_path / "gathered.safetensors", reference=shell)
    baseline = load_file(tmp_path / "local.safetensors")
    gathered = load_file(tmp_path / "gathered.safetensors")
    assert baseline.keys() == gathered.keys()
    assert all(torch.equal(baseline[k], gathered[k]) for k in baseline)
    weights = shell.sharding_plan.muon_weights(shell.core)
    key = next(k for k, p in shell.named_parameters() if p in weights)
    for placeholder in (torch.empty(0), torch.empty_like(state[key], device="meta")):
        state[key] = placeholder
        with pytest.raises(ValueError, match="Consolidate"):
            export_to_upstream_safetensors(state, tmp_path / "invalid.safetensors")
    assert not (tmp_path / "invalid.safetensors").exists()


def test_dmuon_accumulation_gates_both_groups_and_respects_model_no_sync(monkeypatch):
    trainer = FinetuneTrainer(TrainingArgs(gradient_accumulation_steps=2), None, None)
    trainer.ctx = SimpleNamespace(is_distributed=True)
    model = SimpleNamespace(_dedicated_comm_ctx=object(), set_requires_gradient_sync=Mock())
    trainer.model = model
    gate = Mock(return_value=nullcontext())
    monkeypatch.setitem(sys.modules, "dmuon", SimpleNamespace(no_sync=gate))

    for micro in (0, 1):
        with trainer._grad_sync_ctx(trainer._should_sync_grads(micro, 2)):
            pass
    gate.assert_called_once_with(model)
    model.set_requires_gradient_sync.assert_not_called()
    model.no_sync = Mock(return_value=nullcontext())
    with trainer._grad_sync_ctx(False):
        pass
    model.no_sync.assert_called_once_with()
    gate.assert_called_once()


def test_fsdp_accumulation_restores_sync_without_dmuon(monkeypatch):
    monkeypatch.setitem(sys.modules, "dmuon", None)
    trainer = FinetuneTrainer(TrainingArgs(gradient_accumulation_steps=2), None, None)
    trainer.ctx = SimpleNamespace(is_distributed=True)
    changes = []
    trainer.model = SimpleNamespace(_dedicated_comm_ctx=None, set_requires_gradient_sync=changes.append)
    with trainer._grad_sync_ctx(False):
        assert changes == [False]
    assert changes == [False, True]
    changes.clear()
    with pytest.raises(RuntimeError, match="microstep"):
        with trainer._grad_sync_ctx(False):
            raise RuntimeError("failed microstep")
    assert changes == [False, True]


@pytest.mark.parametrize("damage", ["head", "vae", "extra", "shape", "dtype", "collision"])
def test_export_rejects_damaged_consolidated_state_before_writing(tmp_path, damage):
    shell = _shell()
    state = shell.state_dict()
    key = "core.heads.video_flow.head.weight"
    if damage == "head":
        del state[key]
    elif damage == "vae":
        del state["vae.model.weight"]
    elif damage == "extra":
        state["core.heads.action_flow.extra"] = state[key]
    elif damage == "shape":
        state[key] = state[key][:1]
    elif damage == "dtype":
        state["vae.model.weight"] = state["vae.model.weight"].float()
    else:
        state["_orig_mod." + key] = state[key]
    path = tmp_path / "model.safetensors"
    with pytest.raises(ValueError):
        export_to_upstream_safetensors(state, path, reference=shell)
    assert not path.exists()


def test_export_validates_modules_against_independent_configured_shapes(monkeypatch, tmp_path):
    from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap import transfer

    shell = _shell()
    path = tmp_path / "keep.safetensors"
    path.write_bytes(b"previous")
    with pytest.raises(ValueError, match="independent"):
        export_to_upstream_safetensors(shell, path, reference=shell)
    with pytest.raises(ValueError, match="VAP export"):
        export_to_upstream_safetensors(shell, path)
    assert path.read_bytes() == b"previous"

    # Simulate an independently declared tiny VAE while rebuilding the actual configured core.
    monkeypatch.setattr(transfer, "wan_vae_meta_state", lambda geometry: _VAE().model.to("meta").state_dict())
    export_to_upstream_safetensors(shell, path)
    good = path.read_bytes()
    assert "core.video_head.head.weight" in load_file(path)

    def omit_head(module, state, prefix, metadata):
        del state["core.heads.video_flow.head.weight"]

    shell.register_state_dict_post_hook(omit_head)
    with pytest.raises(ValueError, match="missing=.*video_head.head.weight"):
        export_to_upstream_safetensors(shell, path)
    assert path.read_bytes() == good


def test_standard_export_shape_reference_is_storage_free():
    from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap.transfer import _standard_state

    state = _standard_state()
    assert len(state) == 1429 and all(x.is_meta for x in state.values())
    assert state["core.heads.video_flow.head.weight"].shape == (192, 3072)
    assert len([key for key in state if key.startswith("vae.model.")]) == 196
