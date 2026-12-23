# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only codec and loader contract tests, without importing TE/model stacks."""

import ast
import importlib.util
import json
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[3] / "loongforge"
CODEC_NAME = "loongforge.engines.torch.distributed.fp8_checkpoint"
CHECKPOINT_NAME = "loongforge.engines.torch.distributed.checkpoint"
spec = importlib.util.spec_from_file_location(CODEC_NAME, ROOT / "engines/torch" / "distributed/fp8_checkpoint.py")
codec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(codec)


def _extract(path, names, namespace, class_name=None):
    """Exercise actual source functions, avoiding heavyweight module imports."""
    tree = ast.parse(path.read_text())
    nodes = tree.body
    if class_name:
        nodes = next(node for node in nodes if isinstance(node, ast.ClassDef) and node.name == class_name).body
    selected = [node for node in nodes if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(selected) == len(names)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future] + selected, type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)


@pytest.fixture
def checkpoint(monkeypatch):
    ck = ModuleType(CHECKPOINT_NAME)
    ck.__dict__.update(
        torch=torch, nn=torch.nn, contextmanager=contextmanager,
        logger=logging.getLogger(CHECKPOINT_NAME), insert_mapped_tensor=codec.insert_mapped_tensor,
        read_checkpoint_state=codec.read_checkpoint_state,
        pack_fp8_state_dict=codec.pack_fp8_state_dict, FP8_META_KEY=codec.FP8_META_KEY,
        json=json, save_file=save_file, DTensor=type("UnusedDTensor", (), {}),
        _resolve_file=lambda path: path, os=os, _SAFETENSORS_FILE="model.safetensors",
        _PT_FILE="pytorch_model.pt", FP8_DATA_SUFFIX=codec.FP8_DATA_SUFFIX,
    )
    _extract(
        ROOT / "engines/torch" / "distributed/checkpoint.py",
        {"build_alias_map", "canonical_state_dict", "load_verified_state_dict",
         "load_pretrained", "_save_state_dict_safetensors", "is_framework_checkpoint"},
        ck.__dict__,
    )
    monkeypatch.setitem(sys.modules, CODEC_NAME, codec)
    monkeypatch.setitem(sys.modules, CHECKPOINT_NAME, ck)
    return ck


def _packed(name="weight", shape=(4, 4)):
    data = (torch.arange(shape[0] * shape[1], dtype=torch.float32) % 64).reshape(shape).to(torch.float8_e4m3fn)
    scale = torch.full((-(-shape[0] // 128), -(-shape[1] // 128)), 0.125)
    return {name + codec.FP8_DATA_SUFFIX: data, name + codec.FP8_SCALE_SUFFIX: scale}


def test_codec_roundtrip_partial_blocks_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("CUDA queried"))
    state = _packed(shape=(129, 130))
    dense = codec.unpack_fp8_state_dict(state)
    assert dense["weight"].device.type == "cpu"
    assert torch.equal(dense["weight"], (state["weight.fp8_data"].float() * 0.125).bfloat16())


@pytest.mark.parametrize("damage", ["missing", "orphan", "dense", "e5m2", "grid", "nonpower", "block"])
def test_malformed_codec_rejected(damage):
    state = _packed()
    meta = None
    if damage == "missing":
        state.pop("weight.fp8_scale_inv")
    elif damage == "orphan":
        state.pop("weight.fp8_data")
    elif damage == "dense":
        state["weight"] = torch.zeros(4, 4)
    elif damage == "e5m2":
        state["weight.fp8_data"] = state["weight.fp8_data"].to(torch.float8_e5m2)
    elif damage == "grid":
        state["weight.fp8_scale_inv"] = torch.ones(0, 1)
    elif damage == "nonpower":
        state["weight.fp8_scale_inv"].fill_(0.3)
    else:
        meta = {codec.FP8_META_KEY: json.dumps({"weight": {"shape": [4, 4], "block": 64, "dtype": "e4m3"}})}
    with pytest.raises(ValueError):
        codec.unpack_fp8_state_dict(state, metadata=meta)


class Float8BlockwiseQTensor:
    def __init__(self, format="E4M3", scaled=True):
        state = _packed()
        self._rowwise_data = state["weight.fp8_data"].view(torch.uint8)
        self._rowwise_scale_inv = state["weight.fp8_scale_inv"]
        self._fp8_dtype = format
        self._is_2D_scaled = scaled
        self.shape = (4, 4)

    def dim(self):
        return 2


@pytest.mark.parametrize("format,scaled", [("E5M2", True), ("E4M3", False)])
def test_unsupported_primary_format_fails_instead_of_dense_fallback(format, scaled):
    with pytest.raises(ValueError, match="Cannot pack"):
        codec.pack_fp8_state_dict({"weight": Float8BlockwiseQTensor(format, scaled)})


def test_safetensors_packed_save_metadata_and_load(checkpoint, tmp_path):
    path = tmp_path / "model.safetensors"
    checkpoint._save_state_dict_safetensors({"weight": Float8BlockwiseQTensor()}, str(path))
    dense, names = codec.read_checkpoint_state(path)
    assert names == {"weight"}
    assert torch.equal(dense["weight"], codec.unpack_fp8_state_dict(_packed())["weight"])


def test_strict_resume_all_canonical_tensors_and_marker(checkpoint, caplog):
    model = torch.nn.Module()
    model.first = torch.nn.Linear(4, 4)
    model.alias = model.first
    model.register_buffer("counter", torch.tensor(7))
    with checkpoint.canonical_state_dict(model):
        state = {key: value.clone() for key, value in model.state_dict().items()}
    with caplog.at_level(logging.INFO):
        checkpoint.load_verified_state_dict(model, state, strict=True)
    assert "Resume model load verified: 3 tensors equal" in caplog.text
    bad = {key: value for key, value in state.items() if key != "counter"}
    with pytest.raises(RuntimeError, match="missing"):
        checkpoint.load_verified_state_dict(model, bad, strict=True)


def test_strict_resume_detects_postload_tensor_corruption(checkpoint):
    model = torch.nn.Linear(4, 4)
    state = {key: value.clone() for key, value in model.state_dict().items()}
    def corrupt(module, incompatible):
        with torch.no_grad():
            module.weight.add_(1)
    model.register_load_state_dict_post_hook(corrupt)
    with pytest.raises(RuntimeError, match="differs"):
        checkpoint.load_verified_state_dict(model, state, strict=True)


def test_tied_canonical_alias_and_conflicting_alias(checkpoint):
    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(4, 4)
    model.head = torch.nn.Linear(4, 4, bias=False)
    model.head.weight = model.embed.weight
    source = codec.unpack_fp8_state_dict(_packed("embed.weight"))
    checkpoint.load_verified_state_dict(model, source, packed_targets={"embed.weight"})
    assert model.head.weight is model.embed.weight
    bad = {**source, "head.weight": source["embed.weight"] + 1}
    with pytest.raises(RuntimeError, match="alias"):
        checkpoint.load_verified_state_dict(model, bad, packed_targets={"embed.weight"})


@pytest.mark.parametrize("attr", [None, "core", "model"])
def test_framework_packed_checkpoint_loads_through_generic_loader(checkpoint, tmp_path, attr, caplog):
    # Framework checkpoints use the policy's own keys, so no model loader is needed.
    target = torch.nn.Linear(4, 4)
    policy = target if attr is None else torch.nn.Module()
    if attr:
        setattr(policy, attr, target)
    prefix = f"{attr}." if attr else ""
    state = {**_packed(prefix + "weight"), prefix + "bias": torch.ones(4)}
    path = tmp_path / "model.safetensors"
    save_file(state, str(path))
    with caplog.at_level(logging.INFO):
        checkpoint.load_pretrained(policy, str(path), SimpleNamespace(is_main=True))
    assert "FP8 load verified: 1 packed weights" in caplog.text
    assert torch.equal(target.weight, codec.unpack_fp8_state_dict(_packed())["weight"].float())
    # Packed loads are exact: a missing dense parameter is rejected.
    state.pop(prefix + "bias")
    save_file(state, str(path))
    with pytest.raises(RuntimeError, match="missing"):
        checkpoint.load_pretrained(policy, str(path), SimpleNamespace(is_main=True))


def test_prefix_mapping_collision_rejected(checkpoint, tmp_path):
    model = torch.nn.Linear(4, 4)
    state = {**_packed("model.weight"), "weight": torch.zeros(4, 4), "bias": torch.zeros(4)}
    path = tmp_path / "model.safetensors"
    save_file(state, str(path))
    with pytest.raises(RuntimeError, match="mapping collision"):
        checkpoint.load_pretrained(model, str(path), SimpleNamespace(is_main=True), strict=True)


def test_framework_checkpoint_detection(checkpoint, tmp_path):
    external = tmp_path / "external"
    external.mkdir()
    save_file({"weight": torch.zeros(4, 4)}, str(external / "model.safetensors"))
    assert not checkpoint.is_framework_checkpoint(str(external))
    # Packed FP8 payloads are only written by the framework saver.
    packed = tmp_path / "packed"
    packed.mkdir()
    save_file(_packed(), str(packed / "model.safetensors"))
    assert checkpoint.is_framework_checkpoint(str(packed))
    assert checkpoint.is_framework_checkpoint(str(packed / "model.safetensors"))
    # resume_meta.json marks any framework save, including BF16 weights.
    (external / "resume_meta.json").write_text("{}")
    assert checkpoint.is_framework_checkpoint(str(external))
    # DCP layouts without a single-file model keep the model's own loader.
    dcp = tmp_path / "dcp"
    dcp.mkdir()
    (dcp / "resume_meta.json").write_text("{}")
    assert not checkpoint.is_framework_checkpoint(str(dcp))


def test_shard_key_collision_rejected(tmp_path):
    save_file({"weight": torch.zeros(4, 4)}, str(tmp_path / "a.safetensors"))
    save_file({"weight": torch.ones(4, 4), "bias": torch.ones(4)}, str(tmp_path / "b.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"weight": "a.safetensors", "bias": "b.safetensors"},
    }))
    with pytest.raises(ValueError, match="shard key collision"):
        codec.read_checkpoint_state(tmp_path)
