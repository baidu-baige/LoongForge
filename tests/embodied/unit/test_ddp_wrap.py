# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""DDP uses its default reducer unless an explicit comm hook is selected."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("custom_hook", [False, True])
def test_ddp_only_registers_explicit_comm_hook(monkeypatch, deterministic, custom_hook):
    from loongforge.embodied.distributed import parallel

    args = SimpleNamespace(
        deterministic_mode=deterministic, dynamo_optimize_ddp=False,
        ddp_comm_hook="test" if custom_hook else None, ddp_comm_hook_logging=False,
        **{name: False for name in (
            "ddp_broadcast_buffers", "ddp_init_sync", "ddp_find_unused_parameters",
            "ddp_gradient_as_bucket_view", "ddp_static_graph",
            "ddp_skip_all_reduce_unused_params", "ddp_batched_grad_copy",
        )},
        ddp_bucket_cap_mb=25, ddp_bucket_cap_mb_list=None,
    )
    calls = []
    hook = lambda *args: None
    group = object()
    ddp = SimpleNamespace(
        process_group=group,
        register_comm_hook=lambda **kwargs: calls.append(kwargs),
    )
    monkeypatch.setattr(parallel, "DDP", lambda *args, **kwargs: ddp)
    monkeypatch.setattr(parallel, "resolve_comm_hook", lambda *args, **kwargs: hook)
    monkeypatch.setattr(parallel, "filter_kwargs", lambda *args: {})
    ctx = SimpleNamespace(device=torch.device("cpu"))
    assert parallel._wrap_ddp(nn.Linear(2, 1), args, ctx, torch.float32) is ddp
    assert ctx.data_parallel_group is group
    assert len(calls) == int(custom_hook)
    if calls:
        assert calls[0]["hook"] is hook
        assert calls[0]["state"] is None
