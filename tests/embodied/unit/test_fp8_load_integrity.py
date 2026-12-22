# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only codec and loader contract tests, without importing TE/model stacks."""

import ast
import importlib.util
import json
import logging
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
        _resolve_file=lambda path: path,
    )
    _extract(
        ROOT / "engines/torch" / "distributed/checkpoint.py",
        {"build_alias_map", "canonical_state_dict", "load_verified_state_dict",
         "load_pretrained", "_save_state_dict_safetensors"},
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


@pytest.mark.parametrize("family,class_name,attr", [
    ("pi05", "PI05Pytorch", None),
    ("fastwam", "FastWAMPolicy", "core"),
    ("xvla", "XVLAPolicy", "model"),
    ("gr00t_n1_7", "GrootN1d7Policy", "model"),
])
def test_four_model_packed_loaders(checkpoint, tmp_path, family, class_name, attr, caplog):
    namespace = {"torch": torch, "Path": Path, "logger": logging.getLogger(family)}
    _extract(ROOT / "models" / f"embodied/{family}/modeling_{family}.py", {"load_pretrained"}, namespace, class_name)
    target = torch.nn.Linear(4, 4)
    policy = target if attr is None else torch.nn.Module()
    if attr:
        setattr(policy, attr, target)
    policy._processor_path = None
    prefix = f"{attr}." if attr else "model."
    state = {**_packed(prefix + "weight"), prefix + "bias": torch.ones(4)}
    path = tmp_path / "model.safetensors"
    save_file(state, str(path))
    with caplog.at_level(logging.INFO):
        namespace["load_pretrained"](policy, str(path))
    assert "FP8 load verified: 1 packed weights" in caplog.text
    assert torch.equal(target.weight, codec.unpack_fp8_state_dict(_packed())["weight"].float())
    # Do not permit a missing dense parameter in an otherwise packed load.
    state.pop(prefix + "bias")
    save_file(state, str(path))
    with pytest.raises(RuntimeError, match="missing"):
        namespace["load_pretrained"](policy, str(path))


def test_prefix_mapping_collision_rejected(checkpoint, tmp_path):
    model = torch.nn.Linear(4, 4)
    state = {**_packed("model.weight"), "weight": torch.zeros(4, 4), "bias": torch.zeros(4)}
    path = tmp_path / "model.safetensors"
    save_file(state, str(path))
    with pytest.raises(RuntimeError, match="mapping collision"):
        checkpoint.load_pretrained(model, str(path), SimpleNamespace(is_main=True), strict=True)


def test_pi05_explicit_embedding_precedes_head(checkpoint, tmp_path):
    namespace = {"torch": torch}
    _extract(ROOT / "models" / "embodied/pi05/modeling_pi05.py", {"load_pretrained"}, namespace, "PI05Pytorch")
    model = torch.nn.Module()
    model.paligemma_with_expert = torch.nn.Module()
    paligemma = torch.nn.Module()
    model.paligemma_with_expert.paligemma = paligemma
    paligemma.model = torch.nn.Module()
    paligemma.model.language_model = torch.nn.Module()
    paligemma.model.language_model.embed_tokens = torch.nn.Embedding(4, 4)
    paligemma.lm_head = torch.nn.Linear(4, 4, bias=False)
    base = "paligemma_with_expert.paligemma."
    head, embed = base + "lm_head.weight", base + "model.language_model.embed_tokens.weight"
    path = tmp_path / "model.safetensors"
    save_file({"model." + head: torch.ones(4, 4), "model." + embed: torch.full((4, 4), 2.)}, str(path))
    namespace["load_pretrained"](model, str(path))
    assert torch.equal(paligemma.model.language_model.embed_tokens.weight, torch.full((4, 4), 2.))
    save_file({"model." + head: torch.ones(4, 4)}, str(path))
    namespace["load_pretrained"](model, str(path))
    assert torch.equal(paligemma.model.language_model.embed_tokens.weight, torch.ones(4, 4))


@pytest.mark.parametrize("family,class_name,attr", [
    ("pi05", "PI05Pytorch", None),
    ("fastwam", "FastWAMPolicy", "core"),
    ("xvla", "XVLAPolicy", "model"),
    ("gr00t_n1_7", "GrootN1d7Policy", "model"),
])
def test_four_model_mapping_collisions(checkpoint, tmp_path, family, class_name, attr):
    namespace = {"torch": torch, "Path": Path, "logger": logging.getLogger(family)}
    _extract(ROOT / "models" / f"embodied/{family}/modeling_{family}.py", {"load_pretrained"}, namespace, class_name)
    model = torch.nn.Linear(4, 4)
    policy = model if attr is None else torch.nn.Module()
    if attr:
        setattr(policy, attr, model)
    policy._processor_path = None
    prefix = f"{attr}." if attr else "model."
    state = {**_packed(prefix + "weight"), "weight": torch.ones(4, 4), prefix + "bias": torch.ones(4)}
    path = tmp_path / "model.safetensors"
    save_file(state, str(path))
    with pytest.raises(RuntimeError, match="mapping collision"):
        namespace["load_pretrained"](policy, str(path))


def test_shard_key_collision_rejected(tmp_path):
    save_file({"weight": torch.zeros(4, 4)}, str(tmp_path / "a.safetensors"))
    save_file({"weight": torch.ones(4, 4), "bias": torch.ones(4)}, str(tmp_path / "b.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"weight": "a.safetensors", "bias": "b.safetensors"},
    }))
    with pytest.raises(ValueError, match="shard key collision"):
        codec.read_checkpoint_state(tmp_path)
