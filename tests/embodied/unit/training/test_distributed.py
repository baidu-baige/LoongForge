# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run the production parallel wrapper and checkpoint paths on two Gloo ranks."""

from datetime import timedelta
from functools import partial
import json
from pathlib import Path

import pytest
import torch
from torch import distributed as dist, nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_flatten, tree_map

from loongforge.engines.torch import base_trainer, lora as lora_utils
from loongforge.engines.torch.distributed import DistributedContext, checkpoint
from loongforge.engines.torch.distributed.fsdp_utils import builders
from loongforge.training.torch_args import TrainingArgs
from tests.embodied.unit.training.harness import _Policy, _Trainer, _run


class _Block(nn.Linear):
    def __init__(self):
        super().__init__(2, 2)


class _DeterministicPolicy(_Policy):
    """Deterministic target for independent single-process global-batch reference checks."""

    def forward(self, batch: torch.Tensor) -> tuple[torch.Tensor, dict]:
        assert self.training and not self.encoder[1].training
        assert all(not p.requires_grad for p in self.encoder.parameters())
        encoded = self.encoder(batch.to(self.encoder[0].weight.dtype)).to(batch.dtype)
        prediction = self.head(self.features(encoded).to(self.head.weight.dtype)).float()
        loss = (prediction - 0.5 * batch).square().mean()
        return loss, {"policy_loss": loss.detach()}


class _ParallelTrainer(_Trainer):
    def _build_model(self):
        model = super()._build_model()
        model.features = nn.Sequential(_Block(), _Block())
        if self.training_args.zero_master_param_dtype == "fp32":
            model.head.bfloat16()
        return model

    def _build_dataloaders(self):
        loaders = super()._build_dataloaders()
        loaders["vla"].dataset.add_(self.ctx.rank * 4)
        return loaders

    def _wrap_model_for_training(self):
        super()._wrap_model_for_training()
        self.sync = []
        if self.training_args.use_tensor_wise_optimizer:
            assert self._tensor_wise is not None
        elif self.training_args.distributed_strategy == "fsdp":
            from torch.distributed.fsdp import FSDPModule

            assert isinstance(self.model, FSDPModule)
            assert all(isinstance(block, FSDPModule) for block in self.model.features)
            assert not isinstance(self.model.encoder[0].weight, DTensor)
            assert isinstance(self.model.head.weight, DTensor)
            if self.training_args.fsdp_original_param_dtype == "float32":
                assert self.model.head.weight.dtype == torch.float32
                assert all(
                    "CheckpointWrapper" in type(block).__name__
                    and not isinstance(block._checkpoint_wrapped_module, FSDPModule)
                    for block in self.model.features
                )
        else:
            assert isinstance(self.model, nn.parallel.DistributedDataParallel)
            assert self.model.static_graph == self.training_args.ddp_static_graph
            self.model.register_forward_pre_hook(lambda m, args: self.sync.append(m.require_backward_grad_sync))


class _DeterministicParallelTrainer(_ParallelTrainer):
    def _build_model(self):
        model = _DeterministicPolicy()
        model.features = nn.Sequential(_Block(), _Block())
        return model


class _GatedFuture:
    """Wrap an async DCP Future so each rank can independently hold back readiness."""

    def __init__(self, inner, gate: list[bool]):
        self._inner = inner
        self._gate = gate

    def done(self) -> bool:
        return self._gate[0] and self._inner.done()

    def result(self, timeout=None):
        return self._inner.result(timeout)


def _local_state(trainer):
    optimizer = trainer.optimizer
    if trainer.training_args.zero_optimizer:
        states = [checkpoint._local_optimizer_state_dict(checkpoint._rank_local_optimizer(child))
                  for child in checkpoint._zero_optimizer_children(optimizer)]
    else:
        states = [checkpoint._local_optimizer_state_dict(optimizer)]
    for state in states:
        for group in state.get("param_groups", []):
            group["betas"] = tuple(group["betas"])
    return tree_map(lambda x: x.to_local() if isinstance(x, DTensor) else x, states)


def _assert_parameter_movement(first: _Trainer, last: _Trainer, *, lora: bool) -> None:
    """Confirm training and resume actually update trainable weights while keeping frozen weights intact."""
    if lora:
        assert any(not torch.equal(first.final_params[k], first.initial_params[k]) for k in first.final_params if "lora_" in k)
        assert any(not torch.equal(last.final_params[k], first.final_params[k]) for k in last.final_params if "lora_" in k)
        assert all(torch.equal(last.final_params[k], first.initial_params[k]) for k in last.final_params if "lora_" not in k)
    else:
        assert any(not torch.equal(first.final_params[k], first.initial_params[k]) for k in first.final_params if "encoder" not in k)
        assert any(not torch.equal(last.final_params[k], first.final_params[k]) for k in last.final_params if "encoder" not in k)
        assert all(torch.equal(last.final_params[k], first.initial_params[k]) for k in last.final_params if "encoder" in k)


def _distributed_step(rank: int, root: Path, mode: str) -> None:
    fsdp = mode.startswith("fsdp")
    lora = mode.endswith("-lora")
    cut = 2 if mode == "async" else 1
    async_save = checkpoint.dcp.async_save
    paths = iter(["continuous", "first", "resume"])

    def init(ctx):
        dist.init_process_group(
            "gloo", init_method=(root / next(paths)).as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=45)
        )
        # CPU DCP and training both use Gloo. Isolate concurrent collectives as on NCCL + Gloo.
        if mode == "async":
            ctx.stage_timing_group = dist.new_group(backend="gloo")
            patch.setattr(checkpoint.dcp, "async_save", partial(async_save, process_group=ctx.stage_timing_group))
        ctx.rank, ctx.world_size, ctx._initialized = rank, 2, True

    def run(folder, steps, resume=False):
        fsdp_mp = mode == "fsdp-mp"
        save_format = "dcp" if (not fsdp or lora or fsdp_mp) else mode.split("-")[1]
        return _run(
            folder, steps, trainer_cls=_ParallelTrainer, resume=resume, clip_grad=0.0, lr_warmup_iters=0,
            distributed_strategy="fsdp" if fsdp else "ddp", ddp_static_graph=mode == "static",
            dtype="bfloat16" if fsdp_mp else "float32",
            fsdp_original_param_dtype="float32" if fsdp_mp else None,
            activation_checkpoint_module_patterns=["features.*"] if fsdp_mp else None,
            fsdp_wrap_modules=["_Block"], fsdp_ignored_param_names=["encoder"],
            fsdp_forward_prefetch_distance=1, fsdp_backward_prefetch_distance=1,
            save_format=save_format,
            zero_optimizer=mode in ("zero", "mixed_zero"), use_tensor_wise_optimizer=mode == "tensor_wise",
            zero_master_param_dtype="fp32" if mode == "mixed_zero" else "none",
            use_lora=lora, lora_target_modules="head", lora_r=1,
            async_save=mode == "async", save_interval=1 if mode == "async" else 7,
        )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(base_trainer, "setup_logging", lambda *args: None)
        patch.setattr(DistributedContext, "init", init)
        patch.setattr(builders, "init_device_mesh", lambda device, *a, **kw: init_device_mesh("cpu", *a, **kw))
        reference = run(root / "reference", cut + 1)
        expected = torch.rand(4)
        first = run(root, cut)
        saved = root / "checkpoints" / f"steps_{cut}"
        if mode == "tensor_wise":
            assert (saved / f"zero_optimizer/rank_{rank}.pt").is_file()
            assert (saved / f"scheduler_rank{rank}.pt").is_file()
        if lora:
            assert (saved / "adapter_model.safetensors").is_file()
        last = run(root, cut + 1, resume=True)
        assert torch.equal(torch.rand(4), expected)
        _assert_parameter_movement(first, last, lora=lora)
        torch.save(last.final_params, root / f"rank_{rank}_params.pt")
        if last.sync:
            assert last.sync == [mode == "static", True]
            assert reference.sync == last.sync + [False, True] * cut
        models = [getattr(t.model, "module", t.model) for t in (first, last, reference)]
        assert models[0].events + models[1].events[2:] == models[2].events
        assert last.lr_scheduler.state_dict() == reference.lr_scheduler.state_dict()
        if mode in ("zero", "mixed_zero"):
            with pytest.raises(RuntimeError, match="original world size"):
                checkpoint._load_zero_optimizer_state(saved, last.optimizer, DistributedContext())
        # Static DDP repeats its bootstrap reduction on restart, changing FP32 addition order across steps.
        tolerance = 4 * torch.finfo(torch.float32).eps if mode == "static" else 0
        for extract in (lambda t: tree_map(lambda x: x.to_local() if isinstance(x, DTensor) else x,
                                          t.model.state_dict()), _local_state):
            actual, layout = tree_flatten(extract(last))
            expected_vals, expected_layout = tree_flatten(extract(reference))
            assert layout == expected_layout
            for a, b in zip(actual, expected_vals):
                if torch.is_tensor(a):
                    torch.testing.assert_close(a, b, rtol=tolerance, atol=0)
                else:
                    assert a == b


def _global_batch_worker(rank: int, root: Path, wrapper: str) -> None:
    fsdp = wrapper == "fsdp"
    lora = wrapper.endswith("-lora")

    def init(ctx):
        dist.init_process_group(
            "gloo", init_method=(root / "global_ref").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=45)
        )
        ctx.rank, ctx.world_size, ctx._initialized = rank, 2, True

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(base_trainer, "setup_logging", lambda *args: None)
        patch.setattr(DistributedContext, "init", init)
        patch.setattr(builders, "init_device_mesh", lambda device, *a, **kw: init_device_mesh("cpu", *a, **kw))
        trainer = _run(
            root, 1, trainer_cls=_DeterministicParallelTrainer, clip_grad=0.0,
            distributed_strategy="fsdp" if fsdp else "ddp",
            fsdp_wrap_modules=["_Block"], fsdp_ignored_param_names=["encoder"],
            zero_optimizer=wrapper == "zero", use_tensor_wise_optimizer=wrapper == "tensor_wise",
            use_lora=lora, lora_target_modules="head", lora_r=1,
            optimizer="AdamW", lr_base=0.05, lr_warmup_iters=0, lr_decay_style="constant",
            weight_decay=0.0, weight_decay_grouping="all", adam_beta1=0.9, adam_beta2=0.999, adam_eps=1e-8,
            async_save=False, save_format="dcp",
        )
        if rank == 0:
            torch.save(trainer.initial_params, root / "init_params.pt")
        torch.save(trainer.final_params, root / f"rank_{rank}_params.pt")


def _async_barrier_worker(rank: int, root: Path) -> None:
    real_async_save = checkpoint.dcp.async_save
    real_flush = checkpoint.flush_pending_save
    gate = [rank == 0]
    inner_futures = []
    flush_calls = [0]

    def init(ctx):
        dist.init_process_group(
            "gloo", init_method=(root / "async_barrier").as_uri(), rank=rank, world_size=2,
            timeout=timedelta(seconds=45),
        )
        ctx.stage_timing_group = dist.new_group(backend="gloo")
        ctx.rank, ctx.world_size, ctx._initialized = rank, 2, True

    def gated_async_save(*args, **kwargs):
        fut = real_async_save(*args, **kwargs)
        inner_futures.append(fut)
        return _GatedFuture(fut, gate)

    def counted_flush(ctx=None, step=None):
        if checkpoint._pending_async_save is not None:
            flush_calls[0] += 1
        return real_flush(ctx, step)

    class _AsyncBarrierTrainer(_ParallelTrainer):
        def _build_model(self):
            model = super()._build_model()
            base_hook = model.on_after_train_batch_fetch

            def hook(*, completed_steps, micro_step, batch, **kwargs):
                base_hook(completed_steps=completed_steps, micro_step=micro_step, batch=batch, **kwargs)
                if completed_steps == 3 and micro_step == 0:
                    assert checkpoint._pending_async_save is not None
                    if rank == 0:
                        inner_futures[0].result()
                        assert checkpoint._pending_async_save["future"].done() is True
                    else:
                        assert checkpoint._pending_async_save["future"].done() is False
                elif completed_steps == 4 and micro_step == 0:
                    # Step 4 polled with rank 0 ready (1) and rank 1 pending (0): MIN must hold back both ranks.
                    assert checkpoint._pending_async_save is not None
                    assert flush_calls[0] == 0
                    assert not (Path(self.checkpoint_dir) / "steps_3" / "resume_meta.json").exists()
                    if rank == 1:
                        inner_futures[0].result()
                        gate[0] = True
                        assert checkpoint._pending_async_save["future"].done() is True

            model.on_after_train_batch_fetch = hook
            return model

        def _finalize(self):
            # Step 5 polled with both ranks ready (1, 1): maybe_finalize_pending_save must have committed before exit.
            assert checkpoint._pending_async_save is None
            assert flush_calls[0] == 1
            assert (Path(self.checkpoint_dir) / "steps_3" / "resume_meta.json").is_file()
            super()._finalize()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(base_trainer, "setup_logging", lambda *args: None)
        patch.setattr(DistributedContext, "init", init)
        patch.setattr(
            checkpoint.dcp, "async_save",
            lambda *a, **kw: gated_async_save(*a, **{**kw, "process_group": trainer_pg[0]}),
        )
        patch.setattr(checkpoint, "flush_pending_save", counted_flush)
        trainer_pg = [None]
        orig_init = init

        def init_with_pg(ctx):
            orig_init(ctx)
            trainer_pg[0] = ctx.stage_timing_group

        patch.setattr(DistributedContext, "init", init_with_pg)
        _run(
            root, 5, trainer_cls=_AsyncBarrierTrainer, clip_grad=0.0,
            distributed_strategy="ddp", save_format="dcp", async_save=True, save_interval=3,
        )


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU distributed training requires Gloo")
@pytest.mark.parametrize("mode", [
    "ddp", "static", "zero", "mixed_zero", "fsdp-dcp", "fsdp-safetensors", "fsdp-pt", "fsdp-mp",
    "tensor_wise", "async", "ddp-lora", "fsdp-lora",
])
def test_parallel_resume(tmp_path: Path, mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if mode.endswith("-lora"):
        pytest.importorskip("peft")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    torch.multiprocessing.spawn(_distributed_step, args=(tmp_path, mode), nprocs=2)

    rank0 = torch.load(tmp_path / "rank_0_params.pt", map_location="cpu", weights_only=True)
    rank1 = torch.load(tmp_path / "rank_1_params.pt", map_location="cpu", weights_only=True)
    assert set(rank0) == set(rank1)
    tolerance = 4 * torch.finfo(torch.float32).eps if mode == "static" else 0
    for key in rank0:
        torch.testing.assert_close(rank0[key], rank1[key], rtol=tolerance, atol=0)

    def metrics(folder):
        return list(map(json.loads, (folder / "metrics.jsonl").read_text().splitlines()))

    rows, reference = metrics(tmp_path), metrics(tmp_path / "reference")
    assert len(rows) == len(reference) == (3 if mode == "async" else 2)
    for actual, expected in zip(rows, reference):
        for key in ("step", "consumed_samples", "lr", "grad_norm", "policy_loss"):
            if mode == "static" and key == "grad_norm":
                assert actual[key] == pytest.approx(expected[key], rel=4 * torch.finfo(torch.float32).eps)
            else:
                assert actual[key] == expected[key]
    assert rows[0]["consumed_samples"] == 8


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU distributed training requires Gloo")
@pytest.mark.parametrize("wrapper", ["ddp", "zero", "fsdp", "tensor_wise", "ddp-lora"])
def test_distributed_matches_global_batch_reference(
    tmp_path: Path, wrapper: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare 2-rank parallel updates against an independent single-process global-batch reference."""
    lora = wrapper.endswith("-lora")
    if lora:
        pytest.importorskip("peft")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    torch.multiprocessing.spawn(_global_batch_worker, args=(tmp_path, wrapper), nprocs=2)

    init_params = torch.load(tmp_path / "init_params.pt", map_location="cpu", weights_only=True)
    rank0 = torch.load(tmp_path / "rank_0_params.pt", map_location="cpu", weights_only=True)
    rank1 = torch.load(tmp_path / "rank_1_params.pt", map_location="cpu", weights_only=True)

    ref_model = _DeterministicPolicy()
    ref_model.features = nn.Sequential(_Block(), _Block())
    for param in ref_model.encoder.parameters():
        param.requires_grad = False
    if lora:
        ref_model = lora_utils.apply_lora(ref_model, TrainingArgs(use_lora=True, lora_target_modules="head", lora_r=1))
    ref_model.load_state_dict(init_params, strict=True)
    ref_model.train()
    ref_model.set_frozen_modules_to_eval_mode()

    trainable = [p for p in ref_model.parameters() if p.requires_grad]
    ref_opt = torch.optim.AdamW(trainable, lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, foreach=False)
    global_batch = torch.arange(8).float().view(-1, 1)
    ref_loss, _ = ref_model(global_batch)
    ref_loss.backward()
    ref_grad_norm = torch.sqrt(sum(p.grad.detach().pow(2).sum() for p in trainable)).item()
    ref_opt.step()

    rows = list(map(json.loads, (tmp_path / "metrics.jsonl").read_text().splitlines()))
    assert len(rows) == 1
    assert rows[0]["consumed_samples"] == 8
    assert rows[0]["policy_loss"] == pytest.approx(ref_loss.item(), rel=1e-5)
    # TensorWise reduces gradients in BF16; tolerance still catches 2x sum/avg mismatch by >200x.
    grad_rel = 5e-3 if wrapper == "tensor_wise" else 1e-5
    param_rtol, param_atol = (5e-3, 1e-4) if wrapper == "tensor_wise" else (1e-5, 1e-6)
    assert rows[0]["grad_norm"] == pytest.approx(ref_grad_norm, rel=grad_rel)

    ref_params = {k: v.detach().cpu() for k, v in ref_model.named_parameters()}
    assert set(rank0) == set(rank1) == set(ref_params)
    for key, expected in ref_params.items():
        torch.testing.assert_close(rank0[key], expected, rtol=param_rtol, atol=param_atol)
        torch.testing.assert_close(rank1[key], expected, rtol=param_rtol, atol=param_atol)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU distributed training requires Gloo")
def test_async_save_min_barrier_and_step_poll(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify maybe_finalize_pending_save waits for all ranks via all_reduce(MIN) and commits mid-loop."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    torch.multiprocessing.spawn(_async_barrier_worker, args=(tmp_path,), nprocs=2)
    assert (tmp_path / "checkpoints" / "steps_3" / "resume_meta.json").is_file()
