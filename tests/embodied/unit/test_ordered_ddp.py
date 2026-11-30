# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Ordered DDP plans, real hook futures, model declaration, and CPU DDP."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn

from loongforge.embodied.distributed.ddp_utils import ordered_allreduce as ordered


class FakeBucket:
    def __init__(self, params, values=None):
        self.params = tuple(params)
        self.tensor = torch.arange(
            1, 1 + sum(p.numel() for p in params), dtype=params[0].dtype,
        ) if values is None else values.clone()
        self.grads = [
            part.view(p.shape)
            for p, part in zip(params, self.tensor.split([p.numel() for p in params]))
        ]

    def parameters(self):
        return self.params

    def gradients(self):
        return self.grads

    def buffer(self):
        return self.tensor


def parameters(dtype=torch.float32):
    return tuple(nn.Parameter(torch.zeros(n, dtype=dtype)) for n in (2, 3, 1, 4))


def state(params, rebuilt=None):
    return ordered.OrderedAllreduceState(
        ordered.BucketOrder(params, (params[2], params[0]) if rebuilt is None else rebuilt),
        params, SimpleNamespace(size=lambda: 2),
    )


def test_initial_and_rebuilt_plans_and_fingerprint():
    a, b, c, d = params = parameters()
    hook_state = state(params)
    assert hook_state.plan(FakeBucket((d, c, b, a))) == (3, 2, 1, 0)
    assert hook_state.plan(FakeBucket(params)) == (0, 1, 2, 3)
    # The unknown-to-priority member b stays in its exact slot.
    assert hook_state.plan(FakeBucket((a, b, c))) == (2, 1, 0)
    assert hook_state.plan(FakeBucket((c, b, a))) == (0, 1, 2)
    assert hook_state.plan(FakeBucket((b, d))) == (0, 1)
    assert len(hook_state._plans) == 5
    hook_state.plan(FakeBucket((a, b, c)))
    assert len(hook_state._plans) == 5
    assert next(iter(hook_state._plans))[0] == (
        id(d), tuple(d.shape), d.numel(), d.dtype, d.device,
    )
    with pytest.raises(FrozenInstanceError):
        hook_state.order.initial = ()


@pytest.mark.parametrize("case", ["duplicate_initial", "duplicate_rebuilt",
                                  "unknown_rebuilt", "mutable", "empty", "not_parameter"])
def test_invalid_declaration(case):
    params = parameters()
    initial, rebuilt = params, ()
    if case == "duplicate_initial":
        initial += (params[0],)
    elif case == "duplicate_rebuilt":
        rebuilt = (params[0], params[0])
    elif case == "unknown_rebuilt":
        rebuilt = (nn.Parameter(torch.zeros(1)),)
    elif case == "mutable":
        initial = list(params)
    elif case == "empty":
        initial = ()
    else:
        initial = (torch.zeros(1),)
    with pytest.raises(ValueError):
        ordered.BucketOrder(initial, rebuilt)


@pytest.mark.parametrize("case", ["missing", "unknown", "frozen", "duplicate",
                                  "mixed_dtype", "noncontiguous", "zero"])
def test_registration_coverage_and_configuration(case):
    params = parameters()
    declared, actual = params, params
    if case == "missing":
        declared = params[:-1]
    elif case == "unknown":
        declared = params[:-1] + (nn.Parameter(torch.zeros(4)),)
    elif case == "frozen":
        params[0].requires_grad_(False)
    elif case == "duplicate":
        actual += (params[0],)
    elif case == "mixed_dtype":
        params[0].data = params[0].data.bfloat16()
    elif case == "noncontiguous":
        params[0].data = torch.zeros(2, 3).t()
    else:
        params[0].data = torch.zeros(0)
    with pytest.raises(ValueError):
        ordered.OrderedAllreduceState(ordered.BucketOrder(declared, ()), actual, None)


@pytest.mark.parametrize("case", ["duplicate", "unknown", "missing_gradient",
                                  "padding", "detached_slice", "wrong_shape",
                                  "wrong_dtype", "changed_parameter", "frozen"])
def test_bucket_validation_even_on_cached_noop(case):
    params = parameters()
    hook_state = state(params)
    bucket = FakeBucket(params)
    hook_state.plan(bucket)
    if case == "duplicate":
        bucket.params = (params[0],) * 4
    elif case == "unknown":
        bucket.params = (nn.Parameter(torch.zeros(2)),) + params[1:]
    elif case == "missing_gradient":
        bucket.grads.pop()
    elif case == "padding":
        bucket.tensor = torch.cat((bucket.tensor, torch.zeros(1)))
        bucket.grads = [bucket.tensor[:2], bucket.tensor[2:5],
                        bucket.tensor[5:6], bucket.tensor[6:10]]
    elif case == "detached_slice":
        bucket.grads[0] = bucket.grads[0].clone()
    elif case == "wrong_shape":
        bucket.grads[0] = bucket.grads[0].view(1, 2)
    elif case == "wrong_dtype":
        bucket.grads[0] = bucket.grads[0].bfloat16()
    elif case == "changed_parameter":
        params[0].data = torch.zeros(1, 2)
    else:
        params[0].requires_grad_(False)
    with pytest.raises(ValueError):
        hook_state.plan(bucket)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rebuilt", [False, True])
def test_real_hook_async_pack_mean_inverse_and_rng(monkeypatch, dtype, rebuilt):
    a, b, c, d = params = parameters(dtype)
    hook_state = state(params)
    bucket = FakeBucket((a, b, c) if rebuilt else (d, c, b, a))
    before = bucket.buffer().clone()
    rng = torch.get_rng_state().clone()
    identities = tuple(map(id, params))
    pending = torch.futures.Future()
    communicated = []

    def allreduce(tensor, *, op, group, async_op):
        assert op == dist.ReduceOp.SUM
        assert group is hook_state.process_group and async_op
        assert tensor.dtype == dtype
        communicated.append(tensor)
        return SimpleNamespace(get_future=lambda: pending)

    monkeypatch.setattr(ordered.dist, "all_reduce", allreduce)
    monkeypatch.setattr(
        ordered.default_hooks, "allreduce_hook",
        lambda *args: pytest.fail("permuted bucket took default path"),
    )
    plan = hook_state.plan(bucket)
    parts = before.split([p.numel() for p in bucket.parameters()])
    expected_packed = torch.cat([parts[i] for i in plan]).div(2)
    result = ordered.ordered_allreduce_hook(hook_state, bucket)
    assert not result.done()
    assert torch.equal(communicated[0], expected_packed)
    assert torch.equal(bucket.buffer(), before)
    # A different backend result tensor also exercises retained scratch lifetime.
    pending.set_result([communicated[0] * 3])
    assert result.wait() is bucket.buffer()
    assert torch.equal(bucket.buffer(), before.div(2).mul(3))
    assert tuple(map(id, params)) == identities
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize("subset", [False, True])
def test_real_hook_noop_delegates_exactly(monkeypatch, subset):
    params = parameters()
    hook_state = state(params)
    bucket = FakeBucket(params[1::2] if subset else params)
    sentinel = torch.futures.Future()
    calls = []

    def default(group, actual):
        calls.append((group, actual))
        return sentinel

    monkeypatch.setattr(ordered.default_hooks, "allreduce_hook", default)
    monkeypatch.setattr(ordered.dist, "all_reduce", lambda *a, **k: pytest.fail("packed"))
    assert ordered.ordered_allreduce_hook(hook_state, bucket) is sentinel
    assert calls == [(hook_state.process_group, bucket)]


def test_hook_future_propagates_failure(monkeypatch):
    params = parameters()
    pending = torch.futures.Future()
    monkeypatch.setattr(
        ordered.dist, "all_reduce",
        lambda *a, **k: SimpleNamespace(get_future=lambda: pending),
    )
    result = ordered.ordered_allreduce_hook(state(params), FakeBucket(params[::-1]))
    pending.set_exception(RuntimeError("collective failed"))
    with pytest.raises(RuntimeError, match="collective failed"):
        result.wait()


def test_hook_rejects_incompatible_future_result(monkeypatch):
    params = parameters()
    pending = torch.futures.Future()
    monkeypatch.setattr(
        ordered.dist, "all_reduce",
        lambda *a, **k: SimpleNamespace(get_future=lambda: pending),
    )
    result = ordered.ordered_allreduce_hook(state(params), FakeBucket(params[::-1]))
    pending.set_result([torch.zeros(10, dtype=torch.float64)])
    with pytest.raises(RuntimeError, match="incompatible tensor metadata"):
        result.wait()


def tiny_vpp2():
    from loongforge.embodied.model.arch.factory.vpp2.config import Vpp2Config
    from loongforge.embodied.model.arch.factory.vpp2.modeling import (
        Vpp2ActionWorldModel, Vpp2ArchModel,
    )
    from loongforge.embodied.model.arch.streams.engine import JointAttentionEngine
    from test_arch_blocks import tiny_spec

    spec = tiny_spec("vpp2")
    core = Vpp2ActionWorldModel(
        spec, engine=JointAttentionEngine(backend="dense"), layout=spec.build_layout(),
    )
    return Vpp2ArchModel(Vpp2Config(), core, vae=nn.Identity(), image_encoder=None)


def test_tiny_vpp2_declares_exact_names_shapes_coverage_without_mutation():
    model = tiny_vpp2()
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    refs = {name: id(p) for name, p in model.named_parameters()}
    names = {id(p): name for name, p in model.named_parameters()}
    rng = torch.get_rng_state().clone()
    order = model.ddp_bucket_order()
    linear = lambda prefix: [prefix + ".weight", prefix + ".bias"]
    action = "core.blocks.action."
    expected = (
        linear(action + "action_encoder")
        + linear(action + "context_embedding.text.0")
        + linear(action + "context_embedding.text.2")
        + linear(action + "time_embedding.0")
        + linear(action + "time_embedding.2")
        + linear(action + "time_projection.1")
    )
    for i in range(len(model.core.blocks["action"].blocks)):
        prefix = action + f"blocks.{i}."
        expected += [prefix + "modulation"]
        for part in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o"):
            expected += linear(prefix + part)
        expected += [prefix + "self_attn.norm_q.weight", prefix + "self_attn.norm_k.weight"]
        for part in ("cross_attn.q", "cross_attn.kv.text.k",
                     "cross_attn.kv.text.v", "cross_attn.o"):
            expected += linear(prefix + part)
        expected += [prefix + "cross_attn.norm_q.weight",
                     prefix + "cross_attn.kv.text.norm_k.weight"]
        expected += linear(prefix + "ffn.0") + linear(prefix + "ffn.2")
    expected += linear("core.heads.action_flow.head")
    expected += linear("core.condition_encoders.proprio")
    assert [names[id(p)] for p in order.initial] == expected
    actual = dict(model.named_parameters())
    assert [tuple(p.shape) for p in order.initial] == [tuple(actual[n].shape) for n in expected]
    assert [tuple(p.shape) for p in order.initial[:12]] == [
        (16, 6), (16,), (16, 4096), (16,), (16, 16), (16,),
        (16, 256), (16,), (16, 16), (16,), (96, 16), (96,),
    ]
    assert [tuple(p.shape) for p in order.initial[12:37]] == [
        (1, 6, 16),
        (16, 16), (16,), (16, 16), (16,), (16, 16), (16,),
        (16, 16), (16,), (16,), (16,),
        (16, 16), (16,), (16, 16), (16,), (16, 16), (16,),
        (16, 16), (16,), (16,), (16,),
        (16, 16), (16,), (16, 16), (16,),
    ]
    assert [tuple(p.shape) for p in order.initial[-4:]] == [
        (6, 16), (6,), (4096, 8), (4096,),
    ]
    rebuilt_expected = []
    for prefix in ("context_embedding.text", "action_encoder",
                   "time_projection", "time_embedding"):
        rebuilt_expected += list(reversed([n for n in expected if n.startswith(action + prefix + ".")]))
    rebuilt_expected += list(reversed(linear("core.condition_encoders.proprio")))
    assert [names[id(p)] for p in order.rebuilt] == rebuilt_expected
    assert set(map(id, order.initial)) == {id(p) for p in model.parameters() if p.requires_grad}
    # Captured final bucket prefix remains untouched.
    modulation = model.core.blocks["action"].blocks[0].modulation
    bucket = FakeBucket((modulation,) + order.rebuilt[::-1])
    plan = state(order.initial, order.rebuilt).plan(bucket)
    assert plan[0] == 0
    assert [id(bucket.params[i]) for i in plan[1:]] == list(map(id, order.rebuilt))
    assert refs == {name: id(p) for name, p in model.named_parameters()}
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(torch.equal(before[n], t) for n, t in model.state_dict().items())
    model.core.extra_trainable = nn.Parameter(torch.zeros(1))
    with pytest.raises(ValueError, match="exactly cover"):
        model.ddp_bucket_order()


@pytest.mark.parametrize("deterministic,declares,other_hook", [
    (True, True, False), (False, True, False), (True, False, False),
    (False, True, True), (True, False, True), (True, True, True),
])
def test_wrap_ddp_opt_in_and_conflict(monkeypatch, deterministic, declares, other_hook):
    from loongforge.embodied.distributed import parallel

    model = nn.Linear(2, 1)
    if declares:
        model.ddp_bucket_order = lambda: ordered.BucketOrder(tuple(model.parameters()), ())
    args = SimpleNamespace(
        deterministic_mode=deterministic, dynamo_optimize_ddp=False,
        ddp_comm_hook="test" if other_hook else None, ddp_comm_hook_logging=False,
        **{name: False for name in (
            "ddp_broadcast_buffers", "ddp_init_sync", "ddp_find_unused_parameters",
            "ddp_gradient_as_bucket_view", "ddp_static_graph",
            "ddp_skip_all_reduce_unused_params", "ddp_batched_grad_copy",
        )},
        ddp_bucket_cap_mb=25, ddp_bucket_cap_mb_list=None,
    )
    calls = []
    default = lambda *args: None
    fake_ddp = SimpleNamespace(
        process_group=SimpleNamespace(size=lambda: 1),
        register_comm_hook=lambda **kwargs: calls.append(kwargs),
    )
    monkeypatch.setattr(parallel, "DDP", lambda *a, **k: fake_ddp)
    monkeypatch.setattr(parallel, "resolve_comm_hook", lambda *a, **k: default)
    monkeypatch.setattr(parallel, "filter_kwargs", lambda *a: {})
    ctx = SimpleNamespace(device=torch.device("cpu"))
    if deterministic and declares and other_hook:
        with pytest.raises(ValueError, match="another ddp_comm_hook"):
            parallel._wrap_ddp(model, args, ctx, torch.float32)
        assert not calls
    else:
        assert parallel._wrap_ddp(model, args, ctx, torch.float32) is fake_ddp
        expected = ordered.ordered_allreduce_hook if deterministic and declares else default
        assert len(calls) == int((deterministic and declares) or other_hook)
        if calls:
            assert calls[0]["hook"] is expected


def test_wrap_rejects_skipped_reductions_before_ddp(monkeypatch):
    from loongforge.embodied.distributed import parallel

    model = nn.Linear(2, 1)
    model.ddp_bucket_order = lambda: ordered.BucketOrder(tuple(model.parameters()), ())
    args = SimpleNamespace(deterministic_mode=True, ddp_comm_hook=None,
                           ddp_skip_all_reduce_unused_params=True)
    monkeypatch.setattr(parallel, "DDP", lambda *a, **k: pytest.fail("constructed DDP"))
    with pytest.raises(ValueError, match="cannot skip"):
        parallel._wrap_ddp(model, args, None, torch.float32)


def _gloo_worker(rank, world_size, port, dtype, bucket_view):
    from datetime import timedelta

    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(123)
        model = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 1)).to(dtype)
        ddp = nn.parallel.DistributedDataParallel(model, bucket_cap_mb=0.00001,
                                                gradient_as_bucket_view=bucket_view)
        params = tuple(model.parameters())
        hook_state = ordered.OrderedAllreduceState(
            ordered.BucketOrder(params[::-1], (params[-1], params[0])),
            params, ddp.process_group,
        )
        ddp.register_comm_hook(hook_state, ordered.ordered_allreduce_hook)
        reference = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 1)).to(dtype)
        reference.load_state_dict(model.state_dict())
        reference_ddp = nn.parallel.DistributedDataParallel(reference)
        reference_ddp.register_comm_hook(
            reference_ddp.process_group, ordered.default_hooks.allreduce_hook,
        )
        for step in range(3):
            ddp.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            x = torch.full((2, 2), float(rank + step + 1), dtype=dtype)
            if step == 2:
                with ddp.no_sync():
                    ddp(x).sum().backward()
                with reference_ddp.no_sync():
                    reference_ddp(x).sum().backward()
            ddp(x).sum().backward()
            reference_ddp(x).sum().backward()
            for p, ref in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(p.grad, ref.grad, rtol=0, atol=0)
        assert len(hook_state._plans) > 1  # Initial and rebuilt real buckets.
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="gloo unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bucket_view", [False, True])
def test_cpu_gloo_two_ranks_initial_and_rebuilt(dtype, bucket_view):
    import socket

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    torch.multiprocessing.spawn(
        _gloo_worker, args=(2, port, dtype, bucket_view), nprocs=2, join=True,
    )
