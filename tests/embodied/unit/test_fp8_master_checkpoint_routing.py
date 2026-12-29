# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checkpoint routing contracts; no model-stack imports or training."""

import ast
import copy
import logging
import os
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.distributed.optim import ZeroRedundancyOptimizer


ROOT = Path(__file__).resolve().parents[3] / "loongforge"


def _extract(path, names, namespace):
    """Compile actual source definitions without executing heavyweight imports."""
    tree = ast.parse(path.read_text())
    selected = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    assert {node.name for node in selected} == set(names)
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0,
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[future] + selected, type_ignores=[]),
    )
    exec(compile(module, str(path), "exec"), namespace)


def _unexpected(*args, **kwargs):
    pytest.fail("Unexpected distributed, FSDP, DMuon, or RNG-restore operation")


@pytest.fixture
def checkpoint():
    namespace = {
        "torch": torch,
        "Mapping": Mapping,
        "os": os,
        "logger": logging.getLogger(__name__),
        "FSDPModule": type("UnusedFSDPModule", (), {}),
        "is_dmuon_model": lambda model: False,
        "dist": SimpleNamespace(all_gather_object=_unexpected),
        "get_state_dict": _unexpected,
        "set_state_dict": _unexpected,
        "restore_rank_rng_state": _unexpected,
        "_capture_rank_rng": Mock(return_value={"cpu_rng": "stub"}),
    }
    _extract(
        ROOT / "engines/torch" / "distributed/checkpoint.py",
        {
            "_is_zero_optimizer", "_zero_optimizer_children",
            "_owns_local_state", "_rank_local_optimizer",
            "_local_optimizer_state_dict", "_load_local_optimizer_state_dict",
            "_move_fused_step_to_param_device",
            "_save_training_state", "_resume_legacy",
            "_reject_unsupported_dcp_fp8_state",
        },
        namespace,
    )
    return SimpleNamespace(**namespace)


@pytest.fixture
def ctx():
    return SimpleNamespace(
        rank=0, world_size=1, is_main=True, is_distributed=False,
        barrier=_unexpected,
    )


class _CompleteLocalOptimizer:
    """Its normal state intentionally omits the authoritative master weights."""

    def __init__(self):
        self.param_groups = []
        self.state = {}
        self.optimizer_payload = {
            "state": {0: {"step": 7, "exp_avg": torch.tensor([0.125, -0.25])}},
            "param_groups": [{"params": [0], "lr": 0.03125}],
        }
        self.masters = [torch.tensor([1.03125, -2.0625], dtype=torch.float32)]
        self.state_dict = Mock(side_effect=lambda: copy.deepcopy(self.optimizer_payload))
        self.load_state_dict = Mock(side_effect=self._load_normal)
        self.local_checkpoint_state_dict = Mock(side_effect=self._save_complete)
        self.load_local_checkpoint_state_dict = Mock(side_effect=self._load_complete)
        self.consolidate_state_dict = Mock(side_effect=_unexpected)

    def _load_normal(self, payload):
        self.optimizer_payload = copy.deepcopy(payload)

    def _save_complete(self):
        return {
            "optimizer": copy.deepcopy(self.optimizer_payload),
            "master_params": [master.clone() for master in self.masters],
        }

    def _load_complete(self, payload):
        self.optimizer_payload = copy.deepcopy(payload["optimizer"])
        for master, saved in zip(self.masters, payload["master_params"]):
            master.copy_(saved)


class Float8BlockwiseQTensor:
    pass


def _assert_state_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert actual.dtype == expected.dtype
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_state_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for value, reference in zip(actual, expected):
            _assert_state_equal(value, reference)
    else:
        assert actual == expected


def _save(checkpoint, tmp_path, ctx, optimizer, scheduler=None):
    checkpoint._save_training_state(
        model=torch.nn.Module(), optimizer=optimizer, scheduler=scheduler,
        epoch=12, path=str(tmp_path), ctx=ctx,
        dataloader_state={"cursor": 23},
    )
    checkpoint._capture_rank_rng.assert_called_once_with(ctx)
    saved = torch.load(
        tmp_path / "training_state.pt", map_location="cpu", weights_only=False,
    )
    assert saved["epoch"] == 12
    assert saved["dataloader_state_per_rank"] == [{"cursor": 23}]
    assert saved["rng_state_per_rank"] == [{"cpu_rng": "stub"}]
    return saved


def _resume(checkpoint, tmp_path, ctx, optimizer, scheduler=None):
    result = checkpoint._resume_legacy(
        torch.nn.Module(), optimizer, scheduler, str(tmp_path), ctx,
        restore_rng=False,
    )
    assert result == (12, {"cursor": 23}, [{"cpu_rng": "stub"}])


@pytest.mark.parametrize("marker", [None, False])
def test_local_hooks_do_not_imply_sharded_optimizer(checkpoint, marker):
    optimizer = _CompleteLocalOptimizer()
    if marker is not None:
        optimizer._is_sharded_checkpoint_optimizer = marker
    assert not checkpoint._is_zero_optimizer(optimizer)
    with pytest.raises(TypeError, match="Unsupported ZeRO optimizer type"):
        checkpoint._zero_optimizer_children(optimizer)
    optimizer.local_checkpoint_state_dict.assert_not_called()


@pytest.mark.parametrize("local_hooks", [False, True])
def test_explicit_sharded_marker_controls_classification(checkpoint, local_hooks):
    optimizer = _CompleteLocalOptimizer() if local_hooks else SimpleNamespace()
    optimizer._is_sharded_checkpoint_optimizer = True
    assert checkpoint._is_zero_optimizer(optimizer)
    assert checkpoint._zero_optimizer_children(optimizer) == [optimizer]


def test_tensor_wise_declares_sharded_marker(checkpoint):
    path = ROOT / "engines/torch" / "optimizer/tensor_wise_optimizer/tensor_wise_optimizer.py"
    tree = ast.parse(path.read_text())
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "TensorWiseOptimizer"
    )
    declarations = [
        node for node in cls.body
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name)
            and target.id == "_is_sharded_checkpoint_optimizer"
            for target in node.targets
        )
    ]
    assert len(declarations) == 1
    namespace = {}
    module = ast.fix_missing_locations(
        ast.Module(body=declarations, type_ignores=[]),
    )
    exec(compile(module, str(path), "exec"), namespace)
    assert namespace["_is_sharded_checkpoint_optimizer"] is True
    optimizer = SimpleNamespace(**namespace)
    assert checkpoint._is_zero_optimizer(optimizer)
    assert checkpoint._zero_optimizer_children(optimizer) == [optimizer]


def test_real_zero_class_and_multi_dtype_wrapper_without_process_group(checkpoint):
    # Exercise the real isinstance branch, bypassing distributed initialization.
    children = [object.__new__(ZeroRedundancyOptimizer) for _ in range(2)]
    for child in children:
        assert checkpoint._is_zero_optimizer(child)
        assert checkpoint._zero_optimizer_children(child) == [child]
    wrapper = SimpleNamespace(
        _is_multi_dtype_zero_optimizer=True, _optimizers=children,
    )
    assert checkpoint._is_zero_optimizer(wrapper)
    assert checkpoint._zero_optimizer_children(wrapper) == children
    wrapper._optimizers = [_CompleteLocalOptimizer()]
    with pytest.raises(TypeError, match="Unsupported ZeRO optimizer type"):
        checkpoint._zero_optimizer_children(wrapper)


def test_complete_local_optimizer_legacy_roundtrip(checkpoint, ctx, tmp_path):
    optimizer = _CompleteLocalOptimizer()
    # Prove the ordinary API really would lose masters before testing routing.
    assert "master_params" not in optimizer.state_dict()
    optimizer.state_dict.reset_mock()
    expected = optimizer._save_complete()
    scheduler = SimpleNamespace(
        state_dict=Mock(return_value={"last_epoch": 11}),
        load_state_dict=Mock(),
    )

    saved = _save(checkpoint, tmp_path, ctx, optimizer, scheduler)
    assert saved["optimizer"].keys() == {"optimizer", "master_params"}
    _assert_state_equal(saved["optimizer"], expected)
    optimizer.local_checkpoint_state_dict.assert_called_once_with()
    optimizer.state_dict.assert_not_called()
    optimizer.consolidate_state_dict.assert_not_called()

    optimizer.masters[0].fill_(-99)
    optimizer.optimizer_payload = {"corrupted": True}
    _resume(checkpoint, tmp_path, ctx, optimizer, scheduler)
    optimizer.load_local_checkpoint_state_dict.assert_called_once()
    _assert_state_equal(
        optimizer.load_local_checkpoint_state_dict.call_args.args[0], expected,
    )
    optimizer.load_state_dict.assert_not_called()
    _assert_state_equal(optimizer._save_complete(), expected)
    scheduler.load_state_dict.assert_called_once_with({"last_epoch": 11})


def test_ordinary_optimizer_payload_and_loader_are_unchanged(
    checkpoint, ctx, tmp_path, monkeypatch,
):
    parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    optimizer = torch.optim.AdamW([parameter], lr=0.03125)
    # Seed state directly: checkpoint tests must not perform training steps.
    optimizer.state[parameter] = {
        "step": torch.tensor(7.0),
        "exp_avg": torch.tensor([0.125, -0.25]),
        "exp_avg_sq": torch.tensor([0.5, 0.75]),
    }
    expected = copy.deepcopy(optimizer.state_dict())
    state_dict = Mock(wraps=optimizer.state_dict)
    load_state_dict = Mock(wraps=optimizer.load_state_dict)
    monkeypatch.setattr(optimizer, "state_dict", state_dict)
    monkeypatch.setattr(optimizer, "load_state_dict", load_state_dict)
    assert not checkpoint._is_zero_optimizer(optimizer)

    saved = _save(checkpoint, tmp_path, ctx, optimizer)
    assert saved["optimizer"].keys() == {"state", "param_groups"}
    assert saved["scheduler"] is None
    _assert_state_equal(saved["optimizer"], expected)
    state_dict.assert_called_once_with()

    optimizer.state.clear()
    optimizer.param_groups[0]["lr"] = 99
    _resume(checkpoint, tmp_path, ctx, optimizer)
    load_state_dict.assert_called_once()
    _assert_state_equal(load_state_dict.call_args.args[0], expected)
    _assert_state_equal(optimizer.state_dict(), expected)


def test_real_fp8_master_adapter_legacy_roundtrip(
    checkpoint, ctx, tmp_path, monkeypatch,
):
    namespace = {
        "torch": torch, "nn": torch.nn, "MutableMapping": MutableMapping,
        "logger": logging.getLogger(__name__),
    }
    _extract(
        ROOT / "engines/torch" / "optimizer/optimizer.py",
        {
            "_FP32MasterStateProxy", "_FP32MasterOptimizerAdapter",
            "_make_fp32_master_optimizer_class", "_master_init_from",
            "_is_fp8_param", "_cast_masters_to_fp8",
            "_as_param_list", "_normalize_param_groups",
        },
        namespace,
    )
    adapter_cls = namespace["_make_fp32_master_optimizer_class"](
        torch.optim.AdamW, fp8_only=True,
    )
    exact = torch.tensor([1.03125, -2.0625], dtype=torch.float32)
    parameter = torch.nn.Parameter(exact.to(torch.float8_e4m3fn))
    parameter._pretrained_hp = exact.clone()
    optimizer = adapter_cls([parameter], lr=0.03125)
    master = optimizer._owned_pairs[0][1]
    assert not torch.equal(parameter.float(), exact)
    assert torch.equal(master, exact)
    assert not checkpoint._is_zero_optimizer(optimizer)
    optimizer._optimizer.state[master] = {
        "step": torch.tensor(7.0),
        "exp_avg": torch.tensor([0.125, -0.25]),
        "exp_avg_sq": torch.tensor([0.5, 0.75]),
    }
    expected = copy.deepcopy(optimizer.local_checkpoint_state_dict())
    local_save = Mock(wraps=optimizer.local_checkpoint_state_dict)
    local_load = Mock(wraps=optimizer.load_local_checkpoint_state_dict)
    monkeypatch.setattr(optimizer, "local_checkpoint_state_dict", local_save)
    monkeypatch.setattr(optimizer, "load_local_checkpoint_state_dict", local_load)
    monkeypatch.setattr(optimizer, "state_dict", Mock(side_effect=_unexpected))
    monkeypatch.setattr(optimizer, "load_state_dict", Mock(side_effect=_unexpected))

    saved = _save(checkpoint, tmp_path, ctx, optimizer)
    _assert_state_equal(saved["optimizer"], expected)
    local_save.assert_called_once_with()
    with torch.no_grad():
        master.fill_(-99)
    optimizer._optimizer.state.clear()
    optimizer._optimizer.param_groups[0]["lr"] = 99
    _resume(checkpoint, tmp_path, ctx, optimizer)
    local_load.assert_called_once()
    _assert_state_equal(local_load.call_args.args[0], expected)
    _assert_state_equal(optimizer.local_checkpoint_state_dict(), expected)
    assert master.dtype == torch.float32
    assert torch.equal(master, exact)
    # Legacy optimizer loading does not re-quantize separately loaded model weights.
    assert torch.equal(parameter.float(), exact.to(torch.float8_e4m3fn).float())


@pytest.mark.parametrize(
    "state",
    [
        {"model": {"weight": torch.ones(2, dtype=torch.float8_e4m3fn)}},
        {"model": {"weight": Float8BlockwiseQTensor()}},
    ],
)
def test_dcp_rejects_unresolved_fp8_primary_weight_abi(checkpoint, state):
    with pytest.raises(RuntimeError, match="sharding ABI is unresolved"):
        checkpoint._reject_unsupported_dcp_fp8_state(state)


def test_dcp_guard_accepts_dense_state(checkpoint):
    checkpoint._reject_unsupported_dcp_fp8_state(
        {"model": {"weight": torch.ones(2, dtype=torch.bfloat16)}}
    )


def test_primary_shard_name_strips_activation_checkpoint_wrapper():
    from loongforge.engines.torch.fp8.primary_te_storage import _strip_checkpoint_wrapper

    assert (
        _strip_checkpoint_wrapper("model.blocks.0._checkpoint_wrapped_module.ffn.0")
        == "model.blocks.0.ffn.0"
    )
    assert (
        _strip_checkpoint_wrapper("model.blocks.0._checkpoint_wrapped_module")
        == "model.blocks.0"
    )
    assert _strip_checkpoint_wrapper("model.blocks.0.ffn.0") == "model.blocks.0.ffn.0"
