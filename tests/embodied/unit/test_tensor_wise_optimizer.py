# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU (gloo) tests for ``TensorWiseOptimizer``.

Ranks are started with ``spawn``, not ``fork``: importing the checkpoint backend
can initialize CUDA in the parent (through the optional ``dmuon`` package), and a
forked child then fails as soon as anything touches CUDA.
"""

from __future__ import annotations

import copy
import os
import re
import socket
import sys
import tempfile
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from loongforge.engines.torch.distributed import checkpoint
from loongforge.engines.torch.optimizer.muon_builder import build_muon_optimizer
from loongforge.engines.torch.optimizer.tensor_wise_optimizer.config import TensorWiseConfig
from loongforge.engines.torch.optimizer.tensor_wise_optimizer.precision_policy import (
    DefaultParameterPolicy,
    ParameterClassPolicy,
)
from loongforge.engines.torch.optimizer.tensor_wise_optimizer.tensor_wise_optimizer import (
    CollectiveConfig,
    TensorWiseOptimizer,
)
from loongforge.training.torch_args import TrainingArgs, parse_train_args, validate_muon_args

if TYPE_CHECKING:
    from loongforge.training.embodied.sft import FinetuneTrainer

WORLD_SIZE = 2
GRAD_ACCUM = 2
LR = 1e-2


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _run(worker, *args, world_size=WORLD_SIZE):
    """Run ``worker(rank, *args)`` on ``world_size`` gloo ranks."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(_free_port())
    mp.start_processes(
        _bootstrap,
        args=(worker, args, world_size),
        nprocs=world_size,
        start_method="spawn",
    )


def _bootstrap(rank, worker, args, world_size):
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        worker(rank, *args)
    finally:
        dist.destroy_process_group()


def _model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(8, 16), nn.LayerNorm(16), nn.Linear(16, 4))


def _batch(step, micro, rank):
    generator = torch.Generator().manual_seed(1000 * step + 10 * micro + rank)
    return torch.randn(3, 8, generator=generator), torch.randn(3, 4, generator=generator)


def _mse_loss(model, step, micro, rank):
    x, y = _batch(step, micro, rank)
    dtype = next(model.parameters()).dtype
    return nn.functional.mse_loss(model(x.to(dtype)).float(), y)


def _adamw_factory(dp):
    return torch.optim.AdamW(
        [p for _, p in dp.optimizer_view().named_parameters()], lr=LR, foreach=False
    )


def _muon_factory(dp):
    muon, adamw = dp.parameter_plan.split_masters_by_optimizer()
    return build_muon_optimizer(muon, lr=LR, adamw_parameters=adamw)


def _build(model, factory, policy=None, **config):
    config.setdefault("gradient_reduce_dtype", "fp32")
    return TensorWiseOptimizer(
        model,
        policy or DefaultParameterPolicy(),
        factory,
        rank=dist.get_rank(),
        world_size=dist.get_world_size(),
        collective_config=CollectiveConfig(**config),
    )


def _train(model, optimizer, steps, start=0, clip=1.0, loss_fn=_mse_loss):
    norms = []
    for step in range(start, start + steps):
        optimizer.zero_grad()
        for micro in range(GRAD_ACCUM):
            if micro == GRAD_ACCUM - 1:
                optimizer.prepare_for_backward()
            loss = loss_fn(model, step, micro, dist.get_rank()) / GRAD_ACCUM
            loss.backward()
        optimizer.scrub_nan_gradients()
        norms.append(optimizer.clip_grad_norm_(clip))
        optimizer.step()
    return norms


def _replicas(model):
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def _assert_replicas_agree(model):
    for name, parameter in model.named_parameters():
        gathered = [torch.empty_like(parameter) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, parameter.detach().contiguous())
        assert all(torch.equal(gathered[0], other) for other in gathered[1:]), name


# -- model structures beyond the plain MLP --------------------------------------


def _frozen_model():
    """A frozen first layer, like a frozen vision tower or teacher."""
    model = _model()
    model[0].requires_grad_(False)
    return model


class _Routed(nn.Module):
    """Three experts; the loss picks one per micro-batch and never picks expert 2."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(8, 16)
        self.experts = nn.ModuleList([nn.Linear(16, 16) for _ in range(3)])
        self.out = nn.Linear(16, 4)

    def forward(self, x, expert):
        return self.out(self.experts[expert](torch.tanh(self.inp(x))))


def _routed_loss(model, step, micro, rank):
    # Steps 0-1 send the ranks to different experts, so each of experts 0/1 has
    # a gradient on some ranks only; step 2 uses expert 0 everywhere, so expert 1
    # has none on any rank.
    expert = (rank + step) % 2 if step < 2 else 0
    x, y = _batch(step, micro, rank)
    return nn.functional.mse_loss(model(x, expert), y)


class _Tied(nn.Module):
    """Two layers sharing one weight, as tied embeddings and LM heads do."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(8, 8)
        self.mid = nn.Linear(8, 8)
        self.mid.weight = self.inp.weight
        self.out = nn.Linear(8, 4)

    def forward(self, x):
        return self.out(torch.tanh(self.mid(torch.tanh(self.inp(x)))))


class _Transformer(nn.Module):
    """One self-attention block (packed ``in_proj_weight``) over 4 tokens."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(8, 4 * 16)
        self.block = nn.TransformerEncoderLayer(
            16, nhead=2, dim_feedforward=32, dropout=0.0, batch_first=True
        )
        self.out = nn.Linear(16, 4)

    def forward(self, x):
        return self.out(self.block(self.inp(x).view(x.shape[0], 4, 16)).mean(dim=1))


class _FusedExperts(nn.Module):
    """A fused ``[experts, in, out]`` weight stack, as MoE layers store them."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(8, 16)
        self.experts = nn.Parameter(torch.randn(3, 16, 16) / 4)
        self.out = nn.Linear(16, 4)

    def forward(self, x):
        hidden = torch.einsum("bi,eio->bo", torch.tanh(self.inp(x)), self.experts) / 3
        return self.out(hidden)


def _qwen2_model():
    """A two-layer random-init HF Qwen2 with tied embeddings."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=16,
        tie_word_embeddings=True,
        attn_implementation="eager",
    )
    return Qwen2ForCausalLM(config)


def _qwen2_loss(model, step, micro, rank):
    generator = torch.Generator().manual_seed(1000 * step + 10 * micro + rank)
    ids = torch.randint(0, 32, (2, 6), generator=generator)
    return model(input_ids=ids, labels=ids, use_cache=False).loss


def _seeded(build):
    def make():
        torch.manual_seed(0)
        return build()

    return make


# name -> (model factory, loss); workers receive the name, so nothing is pickled.
_CASES = {
    "mlp": (_model, _mse_loss),
    "frozen": (_frozen_model, _mse_loss),
    "routed": (_seeded(_Routed), _routed_loss),
    "tied": (_seeded(_Tied), _mse_loss),
    "transformer": (_seeded(_Transformer), _mse_loss),
    "fused_experts": (_seeded(_FusedExperts), _mse_loss),
    "qwen2": (_seeded(_qwen2_model), _qwen2_loss),
}


def _reference_train(case, steps, build_optimizer):
    """One process stepping on the mean gradient of every rank's micro-batches."""
    make, loss_fn = _CASES[case]
    world_size = dist.get_world_size()
    reference = make()
    optimizer = build_optimizer(reference)
    norms = []
    for step in range(steps):
        optimizer.zero_grad()
        for micro in range(GRAD_ACCUM):
            for source_rank in range(world_size):
                loss = loss_fn(reference, step, micro, source_rank)
                (loss / (GRAD_ACCUM * world_size)).backward()
        grads = [p.grad for p in reference.parameters() if p.grad is not None]
        norms.append(float(torch.norm(torch.stack([g.norm() for g in grads]))))
        optimizer.step()
    return reference, norms


def _reference_adamw(module):
    return torch.optim.AdamW(
        [p for p in module.parameters() if p.requires_grad], lr=LR, foreach=False
    )


def _key_bias_slice(name):
    """Elements of an attention key bias, or ``None`` for any other tensor.

    The softmax ignores a shift shared by every key, so the key bias gets a
    (near-)zero gradient and AdamW turns reduction-order roundoff into lr-sized
    steps. Those elements are covered by ``_assert_replicas_agree`` only.
    """
    if name.endswith("in_proj_bias"):
        return slice(16, 32)  # packed [q | k | v] with d_model 16
    if name.endswith("k_proj.bias"):
        return slice(None)
    return None


def _assert_matches(model, reference):
    for (name, got), want in zip(model.named_parameters(), reference.parameters()):
        got, want = got.detach().clone(), want.detach().clone()
        skip = _key_bias_slice(name)
        if skip is not None:
            got[skip] = 0
            want[skip] = 0
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6, msg=name)


def _check_frozen(model, optimizer, initial):
    frozen = {name for name, p in model.named_parameters() if not p.requires_grad}
    assert frozen == {"0.weight", "0.bias"}
    parameters = dict(model.named_parameters())
    for name in frozen:
        assert torch.equal(parameters[name], initial[name]), name
    assert not frozen & set(optimizer.master)
    owners = {p["name"]: p["owner_rank"] for p in optimizer.parameter_manifest()["parameters"]}
    assert all(owners[name] is None for name in frozen)


def _check_routed(model, optimizer, initial):
    parameters = dict(model.named_parameters())
    for name in ("experts.2.weight", "experts.2.bias"):
        assert torch.equal(parameters[name], initial[name]), name


def _check_tied(model, optimizer, initial):
    assert model.mid.weight is model.inp.weight
    names = [p["name"] for p in optimizer.parameter_manifest()["parameters"]]
    assert "inp.weight" in names and "mid.weight" not in names


_CHECKS = {"frozen": _check_frozen, "routed": _check_routed, "tied": _check_tied}


# -- data-parallel equivalence ------------------------------------------------


def _worker_matches_reference(rank, case, overlap):
    make, loss_fn = _CASES[case]
    model = make()
    initial = _replicas(model)
    optimizer = _build(model, _adamw_factory, grad_overlap=overlap, param_overlap=overlap)
    norms = _train(model, optimizer, steps=3, clip=0.0, loss_fn=loss_fn)

    reference, ref_norms = _reference_train(case, 3, _reference_adamw)
    assert norms == pytest.approx(ref_norms, rel=1e-5)
    _assert_matches(model, reference)
    _assert_replicas_agree(model)
    if case in _CHECKS:
        _CHECKS[case](model, optimizer, initial)


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("case", ["mlp", "frozen", "routed", "tied", "transformer"])
def test_matches_single_process_reference(case, overlap):
    _run(_worker_matches_reference, case, overlap)


@pytest.mark.parametrize("case", ["mlp", "routed"])
def test_matches_reference_on_three_ranks(case):
    # Three ranks over six or ten tensors: owners carry unequal loads.
    _run(_worker_matches_reference, case, True, world_size=3)


def test_matches_reference_on_hf_qwen2():
    pytest.importorskip("transformers")
    _run(_worker_matches_reference, "qwen2", True)


# -- Muon route: 3-D expert stacks, bf16 compute, LR scheduler -----------------


def _split_by_ndim(module):
    muon, adamw = [], []
    for name, parameter in module.named_parameters():
        (muon if parameter.ndim in (2, 3) else adamw).append((name, parameter))
    return muon, adamw


def _reference_muon(module):
    muon, adamw = _split_by_ndim(module)
    return build_muon_optimizer(muon, lr=LR, adamw_parameters=adamw)


def _worker_muon_3d(rank):
    model = _CASES["fused_experts"][0]()
    # fp32 compute and collectives, so the reduction order is the only
    # difference from the reference; matrices and the 3-D stack go to Muon.
    policy = ParameterClassPolicy(compute_fp32_markers=("inp", "experts", "out"))
    optimizer = _build(model, _muon_factory, policy)
    assert "experts" in optimizer.parameter_plan.muon_parameter_names()
    norms = _train(model, optimizer, steps=3, clip=0.0)

    reference, ref_norms = _reference_train("fused_experts", 3, _reference_muon)
    assert norms == pytest.approx(ref_norms, rel=1e-5)
    _assert_matches(model, reference)
    _assert_replicas_agree(model)


def test_muon_route_handles_3d_expert_stacks():
    _run(_worker_muon_3d)


def _worker_muon_bf16(rank):
    model = _model()
    # No markers: bf16 compute replicas, matrices on Muon, 1-D tensors on AdamW.
    optimizer = _build(
        model, _muon_factory, ParameterClassPolicy(),
        gradient_reduce_dtype="bf16", parameter_sync_precision="bf16",
    )
    assert optimizer.in_step_names == set(optimizer.parameter_plan.muon_parameter_names())
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.5 ** step)
    before = _replicas(model)
    for step in range(3):
        _train(model, optimizer, steps=1, start=step)
        scheduler.step()
    assert all(group["lr"] == LR * 0.125 for group in optimizer.optim.param_groups)
    assert any(not torch.equal(before[n], p) for n, p in model.named_parameters())
    for name, master in optimizer.master.items():
        replica = dict(model.named_parameters())[name]
        assert torch.equal(master.to(replica.dtype), replica.detach()), name
    _assert_replicas_agree(model)


def test_muon_route_publishes_bf16_replicas():
    _run(_worker_muon_bf16)


def test_default_policy_routes_to_muon_only_when_opted_in():
    matrix = nn.Parameter(torch.zeros(4, 4))
    vector = nn.Parameter(torch.zeros(4))
    stack = nn.Parameter(torch.zeros(2, 4, 4))
    assert DefaultParameterPolicy().optimizer_kind("w", matrix) == "adamw"
    policy = DefaultParameterPolicy(muon_ndims=(2, 3))
    assert policy.optimizer_kind("layer.weight", matrix) == "muon"
    assert policy.optimizer_kind("layer.experts", stack) == "muon"
    assert policy.optimizer_kind("layer.bias", vector) == "adamw"
    assert policy.optimizer_kind("model.Embed_tokens.weight", matrix) == "adamw"
    assert policy.optimizer_kind("lm_head.weight", matrix) == "adamw"


def _build_finetune_trainer(
    training_args: TrainingArgs, model: nn.Module, rank: int, overlap: bool = True,
) -> FinetuneTrainer:
    from loongforge.training.embodied.sft import FinetuneTrainer

    model_config = SimpleNamespace(
        model_type="pi05",
        disable_train_autocast=True,
        tensor_wise=TensorWiseConfig(
            grad_reduce_dtype="fp32", param_sync_precision="fp32", grad_overlap=overlap, param_overlap=overlap,
        ),
    )
    trainer = FinetuneTrainer(training_args, model_config, None)
    trainer.ctx = SimpleNamespace(
        rank=rank,
        world_size=dist.get_world_size(),
        is_main=rank == 0,
        is_distributed=True,
        device=torch.device("cpu"),
    )
    trainer.model = model
    trainer._wrap_model_for_training()
    trainer.optimizer = trainer._build_optimizer()
    return trainer


def _worker_finetune_trainer_muon(rank: int) -> None:
    training_args = TrainingArgs(
        distributed_strategy="ddp", use_tensor_wise_optimizer=True, dtype="float32",
        optimizer="muon", lr_base=LR, weight_decay=0.0, muon_momentum=0.95,
        muon_nesterov=True, muon_ns_steps=5, muon_adjust_lr_fn="match_rms_adamw",
        save_training_state=False,
    )
    model = _model()
    trainer = _build_finetune_trainer(training_args, model, rank)
    optimizer = trainer.optimizer
    assert isinstance(optimizer, TensorWiseOptimizer)
    try:
        assert optimizer.parameter_plan.muon_parameter_names() == ["0.weight", "2.weight"]
        assert optimizer.in_step_names == {"0.weight", "2.weight"}
        before = _replicas(model)
        _train(model, optimizer, steps=2)
        assert all(not torch.equal(before[n], p) for n, p in model.named_parameters())
        _assert_replicas_agree(model)
    finally:
        optimizer.close()


def test_finetune_trainer_builds_tensor_wise_muon() -> None:
    _run(_worker_finetune_trainer_muon)


class _FinetuneLossModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = _model()

    def forward(self, batch: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        inputs, targets = batch
        loss = nn.functional.mse_loss(self.layers(inputs), targets)
        return loss, {"loss": loss}


def _worker_finetune_train_step(rank: int, tensor_wise: bool, overlap: bool, clip: float) -> None:
    # Keep TensorBoard imports local so optimizer-only tests can run without it.
    from loongforge.engines.torch.utils.logging import StageTimers

    training_args = TrainingArgs(
        distributed_strategy="ddp", use_tensor_wise_optimizer=tensor_wise, dtype="float32",
        ddp_find_unused_parameters=False, gradient_accumulation_steps=GRAD_ACCUM,
        clip_grad=clip, check_for_nan_in_loss_and_grad=True, save_training_state=False,
        optimizer="AdamW", weight_decay=0.0, lr_base=LR,
        lr_decay_style="linear", lr_warmup_iters=0, train_iters=2,
    )
    model = _FinetuneLossModel()
    trainer = _build_finetune_trainer(training_args, model, rank, overlap)
    optimizer = trainer.optimizer
    try:
        if tensor_wise:
            assert trainer.model is model
            assert isinstance(optimizer, TensorWiseOptimizer)
            assert optimizer.collective_summary()["grad_overlap"] is overlap
            assert optimizer.collective_summary()["param_overlap"] is overlap
        else:
            assert isinstance(trainer.model, DistributedDataParallel)
            assert isinstance(optimizer, torch.optim.AdamW)

        trainer._stage_timers = StageTimers()
        trainer.lr_scheduler = trainer._build_scheduler()
        batches = [_batch(step, micro, rank) for step in range(training_args.train_iters) for micro in range(GRAD_ACCUM)]
        trainer.dataloaders["vla"] = DataLoader(batches, batch_size=None)
        trainer._init_data_iterator("vla")

        reference = _FinetuneLossModel()
        reference_optimizer = torch.optim.AdamW(
            reference.parameters(), lr=LR, weight_decay=0.0,
            betas=(training_args.adam_beta1, training_args.adam_beta2), eps=training_args.adam_eps,
        )
        reference_scheduler = torch.optim.lr_scheduler.LinearLR(
            reference_optimizer, start_factor=1.0, end_factor=0.0, total_iters=training_args.train_iters,
        )
        world_size = dist.get_world_size()
        for step in range(training_args.train_iters):
            reference_optimizer.zero_grad()
            expected_loss = 0.0
            for micro in range(GRAD_ACCUM):
                for source_rank in range(world_size):
                    loss, _ = reference(_batch(step, micro, source_rank))
                    if source_rank == rank:
                        expected_loss += loss.item() / GRAD_ACCUM
                    (loss / (GRAD_ACCUM * world_size)).backward()
            expected_norm = float(nn.utils.clip_grad_norm_(reference.parameters(), clip or float("inf")))
            assert expected_norm > clip
            reference_optimizer.step()
            reference_scheduler.step()

            before = _replicas(model)
            trainer.completed_steps = step
            losses, norm = trainer._train_step()
            assert losses["loss"] == pytest.approx(expected_loss, rel=1e-6)
            assert norm == pytest.approx(expected_norm, rel=1e-5)
            assert all(not torch.equal(before[name], parameter) for name, parameter in model.named_parameters())
            _assert_matches(model, reference)
            _assert_replicas_agree(model)
            assert trainer.lr_scheduler.optimizer is optimizer
            assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(reference_scheduler.get_last_lr())
            if isinstance(optimizer, TensorWiseOptimizer):
                for name, master in optimizer.master.items():
                    torch.testing.assert_close(master, reference.get_parameter(name), rtol=1e-5, atol=1e-6, msg=name)
    finally:
        if isinstance(optimizer, TensorWiseOptimizer):
            optimizer.close()


@pytest.mark.parametrize("clip", [0.0, 0.1], ids=["unclipped", "clipped"])
@pytest.mark.parametrize(
    "tensor_wise, overlap",
    [(False, False), (True, False), (True, True)],
    ids=["ddp", "tensor-wise-serial", "tensor-wise-overlap"],
)
def test_finetune_train_step_matches_reference(tensor_wise: bool, overlap: bool, clip: float) -> None:
    _run(_worker_finetune_train_step, tensor_wise, overlap, clip)


def _plain_muon_model():
    torch.manual_seed(0)
    # Linear, norm, linear, plus an "embed" matrix that must stay on AdamW.
    model = nn.Sequential(nn.Linear(8, 16), nn.LayerNorm(16), nn.Linear(16, 4))
    model.embed = nn.Parameter(torch.randn(5, 8))
    return model


def _plain_muon_args():
    return SimpleNamespace(
        optimizer="muon", lr_base=LR, weight_decay=0.0, muon_momentum=0.95,
        muon_nesterov=True, muon_ns_steps=5, muon_adjust_lr_fn="match_rms_adamw",
    )


def _step_plain(model, optimizer, steps, start=0):
    for step in range(start, start + steps):
        torch.manual_seed(100 + step)
        optimizer.zero_grad()
        (model(torch.randn(3, 8)).square().sum() + model.embed.square().sum()).backward()
        optimizer.step()


def _train_losses(model, optimizer, steps):
    losses = []
    for step in range(steps):
        torch.manual_seed(100 + step)
        optimizer.zero_grad()
        loss = model(torch.randn(3, 8)).square().sum() + model.embed.square().sum()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    return losses


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="torch.optim.Muon needs torch >= 2.9")
def test_plain_ddp_muon_loss_matches_torch_muon_bitwise():
    """``--optimizer muon`` against the community reference over 10 steps.

    The control is torch's own ``torch.optim.Muon`` on the 2-D weights plus
    ``torch.optim.AdamW`` on the rest, built by hand from the same rule; every
    step's loss must be bitwise equal.
    """
    from loongforge.engines.torch.optimizer.optimizer import build_optimizer

    ours_model = _plain_muon_model()
    ours = build_optimizer(ours_model, _plain_muon_args())

    ref_model = _plain_muon_model()
    named = list(ref_model.named_parameters())
    matrices = [p for n, p in named if p.ndim == 2 and "embed" not in n]
    others = [p for n, p in named if not (p.ndim == 2 and "embed" not in n)]
    reference = [
        torch.optim.Muon(
            matrices, lr=LR, weight_decay=0.0, momentum=0.95, nesterov=True,
            ns_steps=5, adjust_lr_fn="match_rms_adamw",
        ),
        torch.optim.AdamW(
            others, lr=LR, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0,
            fused=False, foreach=True,
        ),
    ]

    class _Both:
        def zero_grad(self):
            for opt in reference:
                opt.zero_grad()

        def step(self):
            for opt in reference:
                opt.step()

    ours_losses = _train_losses(ours_model, ours, steps=10)
    ref_losses = _train_losses(ref_model, _Both(), steps=10)
    for step, (a, b) in enumerate(zip(ours_losses, ref_losses), start=1):
        assert torch.equal(a, b), f"step {step}: {a.item()!r} != {b.item()!r}"
    for (name, p), (_, q) in zip(ours_model.named_parameters(), ref_model.named_parameters()):
        assert torch.equal(p, q), name


def test_plain_ddp_muon_routes_and_updates_every_parameter():
    from loongforge.engines.torch.optimizer.optimizer import build_optimizer

    model = _plain_muon_model()
    optimizer = build_optimizer(model, _plain_muon_args())
    muon_opt, adamw_opt = optimizer.optimizers
    names = {id(p): n for n, p in model.named_parameters()}
    assert sorted(names[id(p)] for g in muon_opt.param_groups for p in g["params"]) == [
        "0.weight", "2.weight",
    ]
    assert sorted(names[id(p)] for g in adamw_opt.param_groups for p in g["params"]) == [
        "0.bias", "1.bias", "1.weight", "2.bias", "embed",
    ]
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    _step_plain(model, optimizer, steps=2)
    assert all(not torch.equal(before[n], p) for n, p in model.named_parameters())


def test_plain_ddp_muon_works_with_the_lr_scheduler():
    from loongforge.engines.torch.optimizer.lr_scheduler import build_scheduler
    from loongforge.engines.torch.optimizer.optimizer import build_optimizer

    model = _plain_muon_model()
    optimizer = build_optimizer(model, _plain_muon_args())
    args = SimpleNamespace(
        lr_decay_style="cosine_with_min_lr", custom_lr_lambda=False, min_lr=1e-6,
        lr_warmup_iters=2, lr_decay_iters=None, train_iters=10,
        lr_end=None, polynomial_power=None, num_cycles=None,
        lr_decay_start_iters=0,
    )
    scheduler = build_scheduler(optimizer, args)
    _step_plain(model, optimizer, steps=3)
    scheduler.step()
    assert 0 < optimizer.param_groups[0]["lr"] <= LR


def test_plain_ddp_muon_leaves_conv1d_on_adamw():
    from loongforge.engines.torch.optimizer.optimizer import build_optimizer

    # A Conv1d weight is 3-D but not an expert stack, so it must not reach Muon.
    model = nn.Sequential(nn.Linear(8, 8), nn.Conv1d(8, 8, kernel_size=3, groups=8))
    muon_opt, adamw_opt = build_optimizer(model, _plain_muon_args()).optimizers
    assert [p for g in muon_opt.param_groups for p in g["params"]] == [model[0].weight]
    assert any(p is model[1].weight for g in adamw_opt.param_groups for p in g["params"])


def _plain_state_dict(model, optimizer):
    return optimizer.state_dict()


def _plain_load_state_dict(model, optimizer, state):
    optimizer.load_state_dict(state)


def _dcp_state_dict(model, optimizer):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict

    options = StateDictOptions(full_state_dict=False, cpu_offload=False)
    return get_state_dict(model, optimizers=[optimizer], options=options)[1]


def _dcp_load_state_dict(model, optimizer, state):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_state_dict

    options = StateDictOptions(full_state_dict=False, cpu_offload=False)
    set_state_dict(
        model, optimizers=[optimizer], model_state_dict={},
        optim_state_dict=state, options=options,
    )


@pytest.mark.parametrize(
    "save, load",
    [(_plain_state_dict, _plain_load_state_dict), (_dcp_state_dict, _dcp_load_state_dict)],
    ids=["plain", "dcp"],
)
def test_plain_ddp_muon_state_round_trip_is_bitwise(save, load):
    from loongforge.engines.torch.optimizer.optimizer import build_optimizer

    model = _plain_muon_model()
    optimizer = build_optimizer(model, _plain_muon_args())
    _step_plain(model, optimizer, steps=2)
    # state_dict() aliases the live state tensors, which later steps update in place.
    saved_state = copy.deepcopy(save(model, optimizer))
    saved_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    _step_plain(model, optimizer, steps=2, start=2)
    uninterrupted = {n: p.detach().clone() for n, p in model.named_parameters()}

    resumed = _plain_muon_model()
    resumed.load_state_dict(saved_params)
    resumed_opt = build_optimizer(resumed, _plain_muon_args())
    load(resumed, resumed_opt, saved_state)
    _step_plain(resumed, resumed_opt, steps=2, start=2)
    for name, parameter in resumed.named_parameters():
        assert torch.equal(parameter.detach(), uninterrupted[name]), name


# -- rank-local checkpoint round trip ------------------------------------------


def _checkpoint_ctx(rank):
    return SimpleNamespace(
        rank=rank, world_size=dist.get_world_size(), is_main=rank == 0, barrier=dist.barrier
    )


def _worker_checkpoint(rank, path):
    ctx = _checkpoint_ctx(rank)
    model = _model()
    optimizer = _build(model, _muon_factory, ParameterClassPolicy())
    _train(model, optimizer, steps=2)
    checkpoint._save_zero_optimizer_state(path, optimizer, ctx)
    _train(model, optimizer, steps=2, start=2)
    uninterrupted = _replicas(model)

    resumed_model = _model()
    resumed = _build(resumed_model, _muon_factory, ParameterClassPolicy())
    checkpoint._load_zero_optimizer_state(path, resumed, ctx)
    # Replicas come from the published masters, not from the module state.
    _train(resumed_model, resumed, steps=2, start=2)
    for name, parameter in resumed_model.named_parameters():
        assert torch.equal(parameter.detach(), uninterrupted[name]), name


def test_checkpoint_round_trip_is_bitwise():
    with tempfile.TemporaryDirectory() as path:
        _run(_worker_checkpoint, path)


def _worker_dcp_scheduler_resume(rank: int, path: str) -> None:
    ctx = _checkpoint_ctx(rank)
    ctx.device = torch.device("cpu")
    ctx.is_distributed = True
    policy = DefaultParameterPolicy(muon_ndims=(2,))
    model = _model()
    optimizer = _build(model, _muon_factory, policy)
    assert len(optimizer.param_groups) == (1, 2)[rank]
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    _train(model, optimizer, steps=1)
    scheduler.step()
    checkpoint.save_checkpoint(
        model, optimizer, scheduler, 1, path, ctx, _training_args(save_training_state=True, async_save=False),
    )

    resumed_model = _model()
    resumed_optimizer = _build(resumed_model, _muon_factory, policy)
    resumed_scheduler = torch.optim.lr_scheduler.StepLR(resumed_optimizer, step_size=1, gamma=0.5)
    checkpoint.resume_training_state(
        resumed_model, resumed_optimizer, resumed_scheduler, os.path.join(path, "steps_1"), ctx,
    )

    for current_model, current_optimizer, current_scheduler in (
        (model, optimizer, scheduler),
        (resumed_model, resumed_optimizer, resumed_scheduler),
    ):
        _train(current_model, current_optimizer, steps=1, start=1)
        current_scheduler.step()

    assert resumed_scheduler.state_dict() == scheduler.state_dict(), f"rank {rank}"
    assert [group["lr"] for group in resumed_optimizer.param_groups] == scheduler.get_last_lr()


def test_dcp_resume_preserves_rank_local_scheduler(monkeypatch: pytest.MonkeyPatch) -> None:
    """DCP resumes each rank's schedule when Muon and AdamW groups differ."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with tempfile.TemporaryDirectory() as path:
        _run(_worker_dcp_scheduler_resume, path)


def _worker_rejects_other_precision(rank, path):
    ctx = _checkpoint_ctx(rank)
    kwargs = dict(gradient_reduce_dtype="bf16")
    model = _model()
    saved = _build(model, _muon_factory, ParameterClassPolicy(), parameter_sync_precision="bf16", **kwargs)
    _train(model, saved, steps=1)
    checkpoint._save_zero_optimizer_state(path, saved, ctx)

    other = _build(_model(), _muon_factory, ParameterClassPolicy(), parameter_sync_precision="fp32", **kwargs)
    with pytest.raises(RuntimeError, match="wire configuration mismatch"):
        checkpoint._load_zero_optimizer_state(path, other, ctx)


def test_checkpoint_rejects_a_different_precision_plan():
    with tempfile.TemporaryDirectory() as path:
        _run(_worker_rejects_other_precision, path)


# -- startup validation ---------------------------------------------------------


@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(gradient_reduce_dtype="fp16"), "gradient_reduce_dtype"),
        (dict(parameter_sync_precision="int8"), "parameter_sync_precision"),
        (dict(grad_inflight_mb=0), "grad_inflight_mb"),
        (dict(bucket_mb=-1), "bucket_mb"),
    ],
)
def test_collective_config_rejects_invalid_plans(overrides, match):
    with pytest.raises(ValueError, match=match):
        CollectiveConfig(**overrides).validate()


def test_policy_rejects_a_bare_string_marker():
    with pytest.raises(ValueError, match="sequence of non-empty strings"):
        ParameterClassPolicy(compute_fp32_markers="inp")


def _training_args(**overrides: bool | int | str) -> TrainingArgs:
    training_args = TrainingArgs(
        use_tensor_wise_optimizer=True,
        distributed_strategy="ddp",
        save_interval=0,
        save_training_state=False,
        save_format="dcp",
    )
    return replace(training_args, **overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(),
        dict(optimizer="muon"),
        dict(save_interval=10, save_training_state=True),
        dict(use_tensor_wise_optimizer=False, optimizer="AdamW", ddp_bucket_cap_mb=25, zero_optimizer=True),
        dict(use_tensor_wise_optimizer=False, optimizer="muon", ddp_bucket_cap_mb=25),
    ],
)
def test_finetune_trainer_accepts_supported_options(overrides: dict[str, bool | int | str]) -> None:
    from loongforge.training.embodied.sft import FinetuneTrainer

    training_args = _training_args(**overrides)
    trainer = FinetuneTrainer(training_args, SimpleNamespace(model_type="pi05"), None)
    assert trainer.training_args is training_args


@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(distributed_strategy="fsdp"), "requires --distributed-strategy=ddp"),
        (dict(zero_optimizer=True), "incompatible with --zero-optimizer"),
        (dict(ddp_bucket_cap_mb=25), "Remove: --ddp-bucket-cap-mb"),
        (dict(fp8=True), "--fp8 is not supported"),
        (dict(init_on_meta=True), "--init-on-meta is not supported"),
        (dict(save_interval=10, save_training_state=True, save_format="hf"), "--save-format=dcp"),
        (dict(save_interval=10, save_training_state=True, use_lora=True), "--save-format=dcp"),
    ],
)
def test_finetune_trainer_rejects_unsupported_options(overrides: dict[str, bool | int | str], match: str) -> None:
    from loongforge.training.embodied.sft import FinetuneTrainer

    with pytest.raises(ValueError, match=re.escape(match)):
        FinetuneTrainer(_training_args(**overrides), SimpleNamespace(model_type="pi05"), None)


@pytest.mark.parametrize(
    "options, match",
    [
        ([], "requires --distributed-strategy=ddp"),
        (["--distributed-strategy", "ddp", "--zero-optimizer"], "incompatible with --zero-optimizer"),
    ],
)
def test_torch_parser_checks_tensor_wise_options(
    monkeypatch: pytest.MonkeyPatch, options: list[str], match: str,
) -> None:
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--model-name", "pi05", "--use-tensor-wise-optimizer", "--no-save-training-state", *options,
    ])
    with pytest.raises(ValueError, match=re.escape(match)):
        parse_train_args()


@pytest.mark.parametrize("tensor_wise", [False, True], ids=["ddp", "tensor-wise"])
def test_muon_validation_accepts_ddp(tensor_wise: bool) -> None:
    validate_muon_args(_training_args(use_tensor_wise_optimizer=tensor_wise, optimizer="muon"))
    validate_muon_args(_training_args(use_tensor_wise_optimizer=tensor_wise, distributed_strategy="fsdp"))


@pytest.mark.parametrize("tensor_wise", [False, True], ids=["ddp", "tensor-wise"])
@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(distributed_strategy="fsdp"), "add --distributed-strategy ddp"),
        (dict(zero_optimizer=True), "incompatible with --zero-optimizer"),
        (dict(lr_group="model.vlm=1e-5"), "--lr-group is not supported"),
    ],
)
def test_muon_validation_rejects_unsupported_combinations(
    tensor_wise: bool, overrides: dict[str, bool | int | str], match: str,
) -> None:
    training_args = _training_args(use_tensor_wise_optimizer=tensor_wise, optimizer="muon", **overrides)
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_muon_args(training_args)


# -- fp8 codec ------------------------------------------------------------------


@pytest.mark.parametrize("numel", [1, 127, 128, 129, 1000])
def test_block_rows_pad_to_whole_scale_blocks(numel):
    from loongforge.engines.torch.optimizer.tensor_wise_optimizer import parameter_sync as sync

    rows = sync._as_block_rows(torch.arange(numel, dtype=torch.float32) + 1)
    assert rows.shape == (sync._fp8_scale_count(numel), sync.FP8_BLOCK)
    assert rows.reshape(-1)[:numel].tolist() == list(range(1, numel + 1))
    assert not rows.reshape(-1)[numel:].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP8 codec needs CUDA")
@pytest.mark.parametrize("numel", [1, 129, 1000, 1 << 20])
def test_fp8_codec_round_trip_keeps_wire_sizes(numel):
    from loongforge.engines.torch.optimizer.tensor_wise_optimizer import parameter_sync as sync

    if not sync._fp8_is_available():
        pytest.skip("TransformerEngine blockwise quantizer unavailable")
    x = torch.randn(numel, device="cuda") * 1e-3
    data, scales = sync._quantize_flat(x)
    assert data.numel() == numel and scales.numel() == sync._fp8_scale_count(numel)
    decoded = sync._dequantize_flat(data, scales, numel)
    assert decoded.shape == x.shape
    assert (decoded - x).norm() <= 0.05 * x.norm()
