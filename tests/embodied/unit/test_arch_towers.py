# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Frozen tower ownership, precision changes, and RNG-safe lazy loading."""

import pytest
import torch
from torch import nn

from loongforge.embodied.model.arch.towers import FrozenTower


def test_eager_tower_keeps_the_shell_module_namespace_and_ownership():
    shell = nn.Module()
    shell.vae = nn.Linear(2, 2)
    before = set(shell.state_dict())
    shell.towers = {"vae": FrozenTower(module=shell.vae)}
    shell.to(dtype=torch.bfloat16).train()
    tower = shell.towers["vae"]
    assert tower.get(device=torch.device("cpu"), dtype=torch.bfloat16) is shell.vae
    assert not shell.vae.training and not any(p.requires_grad for p in shell.vae.parameters())
    tower.close()
    assert tower.module is shell.vae
    assert set(shell.state_dict()) == before == {"vae.weight", "vae.bias"}


def test_lazy_tower_reuses_instances_and_reloads_for_precision_changes():
    calls = []

    def factory(*, device, dtype):
        module = nn.Linear(2, 2, device=device, dtype=dtype)
        calls.append(module)
        return module

    tower = FrozenTower(factory=factory)
    assert tower.module is None
    rng = torch.random.get_rng_state().clone()
    first = tower.get(device=torch.device("cpu"), dtype=torch.float32)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert not first.training and not any(p.requires_grad for p in first.parameters())
    assert tower.get(device=torch.device("cpu"), dtype=torch.float32) is first
    second = tower.get(device=torch.device("cpu"), dtype=torch.bfloat16)
    assert second is not first and second.weight.dtype == torch.bfloat16
    assert len(calls) == 2 and torch.equal(rng, torch.random.get_rng_state())
    tower.close()
    tower.close()
    assert tower.module is None
    assert tower.get(device=torch.device("cpu"), dtype=torch.bfloat16) is not second
    assert len(calls) == 3


def test_failed_lazy_reload_releases_the_previous_instance_and_preserves_rng():
    def factory(*, device, dtype):
        torch.rand(7)
        if dtype == torch.bfloat16:
            raise RuntimeError("failed to load weights")
        return nn.Linear(2, 2, device=device, dtype=dtype)

    tower = FrozenTower(factory=factory)
    tower.get(device=torch.device("cpu"), dtype=torch.float32)
    rng = torch.random.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="failed to load weights"):
        tower.get(device=torch.device("cpu"), dtype=torch.bfloat16)
    assert tower.module is None and torch.equal(rng, torch.random.get_rng_state())
    assert tower.get(device=torch.device("cpu"), dtype=torch.float32) is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA RNG requires a GPU")
def test_lazy_device_change_preserves_cpu_and_cuda_rng():
    def factory(*, device, dtype):
        torch.rand(7)
        return nn.Linear(2, 2, device=device, dtype=dtype)

    tower = FrozenTower(factory=factory)
    cpu = tower.get(device=torch.device("cpu"), dtype=torch.float32)
    device = torch.device("cuda", torch.cuda.current_device())
    cpu_rng = torch.random.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(device).clone()
    gpu = tower.get(device=device, dtype=torch.bfloat16)
    assert gpu is not cpu and gpu.weight.device == device
    assert torch.equal(cpu_rng, torch.random.get_rng_state())
    assert torch.equal(cuda_rng, torch.cuda.get_rng_state(device))
    assert tower.get(device=torch.device("cuda"), dtype=torch.bfloat16) is gpu
