# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Frozen execution preserves storage contracts and trainable gradient paths."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from loongforge.models.embodied.composable.streams.blocks.wan_streams import (
    pack_cross_kv,
)
from loongforge.models.embodied.composable.streams.engine import (
    FrozenStreamAdapter, FrozenStreamExecution,
)
from loongforge.models.embodied.composable.streams.state import StreamState


@pytest.mark.parametrize("method", ["prepare", "pre_attn", "post_attn", "finalize"])
def test_adapter_disables_grad_without_freezing_parameters(method):
    layer = nn.Linear(3, 3)
    observed = []

    def run(value):
        observed.append(torch.is_grad_enabled())
        return layer(value)

    module = SimpleNamespace(**{method: run})
    value = torch.ones(2, 3, requires_grad=True)
    result = getattr(FrozenStreamAdapter(module), method)(value)
    assert observed == [False]
    assert not result.requires_grad
    assert all(p.requires_grad for p in layer.parameters())
    assert torch.is_grad_enabled()


def test_execution_preserves_module_registration_and_trainable_gradients():
    blocks = nn.ModuleDict({"video": nn.Linear(3, 3), "action": nn.Linear(3, 3)})
    refs = dict(blocks.named_parameters())
    state = {key: value.clone() for key, value in blocks.state_dict().items()}
    rng = torch.get_rng_state().clone()
    execution = FrozenStreamExecution(("video",))
    modules = execution.modules(blocks, ("video", "action"))
    assert modules["video"].module is blocks["video"]
    assert modules["action"] is blocks["action"]
    execution.set_eval(blocks)
    assert not blocks["video"].training
    assert blocks["action"].training
    assert all(p.requires_grad for p in blocks.parameters())
    for key, parameter in blocks.named_parameters():
        assert parameter is refs[key]
        assert torch.equal(parameter, state[key])
    assert torch.equal(torch.get_rng_state(), rng)
    value = torch.ones(2, 3, requires_grad=True)
    modules["action"](value).sum().backward()
    assert value.grad is not None
    assert all(p.grad is not None for p in blocks["action"].parameters())
    assert execution.attention_override() is not execution.attention_override()


def test_packed_context_preserves_values_order_and_shared_storage():
    slots = {"image": torch.full((2, 3, 4), 1.0),
             "text": torch.full((2, 5, 4), 2.0)}
    state = StreamState("video", torch.zeros(2, 8, 4),
                        extras={"cross_kv": slots, "marker": 7})
    packed = pack_cross_kv(state)
    assert packed.hidden is state.hidden
    assert packed.extras["marker"] == 7
    assert state.extras["cross_kv"] is slots
    views = packed.extras["cross_kv"]
    assert tuple(views) == tuple(slots)
    for name in slots:
        assert torch.equal(views[name], slots[name])
    image, text = views["image"], views["text"]
    assert image.untyped_storage().data_ptr() == text.untyped_storage().data_ptr()
    assert text.storage_offset() == image.numel() // image.shape[0]


@pytest.mark.parametrize("width,dtype,device", [
    (6, torch.float32, "cpu"),
    (4, torch.bfloat16, "cpu"),
    (4, torch.float32, "meta"),
])
def test_incompatible_context_slots_keep_their_original_tensors(width, dtype, device):
    slots = {"image": torch.zeros(2, 3, 4),
             "text": torch.zeros(2, 5, width, dtype=dtype, device=device)}
    state = StreamState("video", torch.zeros(2, 8, 4), extras={"cross_kv": slots})
    assert pack_cross_kv(state) is state
