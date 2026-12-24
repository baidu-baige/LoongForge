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
from torch.utils._pytree import tree_map, tree_flatten

from loongforge.engines.torch import base_trainer
from loongforge.engines.torch.distributed import DistributedContext, checkpoint
from loongforge.engines.torch.distributed.fsdp_utils import builders
from tests.embodied.unit.training.harness import _Trainer, _run


class _Block(nn.Linear):
    def __init__(self):
        super().__init__(2, 2)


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
            folder, steps, trainer_cls=_ParallelTrainer, resume=resume, clip_grad=0.0,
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
        if last.sync:
            assert last.sync == [mode == "static", True]
            assert reference.sync == last.sync + [False, True] * cut
        models = [getattr(t.model, "module", t.model) for t in (first, last, reference)]
        assert models[0].events + models[1].events[2:] == models[2].events
        assert last.lr_scheduler.state_dict() == reference.lr_scheduler.state_dict()
        if mode in ("zero", "mixed_zero"):
            with pytest.raises(RuntimeError, match="original world size"):
                checkpoint._load_zero_optimizer_state(saved, last.optimizer, DistributedContext())
        # Static DDP repeats its bootstrap reduction on restart, changing FP32 addition order.
        tolerance = 2 * torch.finfo(torch.float32).eps if mode == "static" else 0
        for extract in (lambda t: tree_map(lambda x: x.to_local() if isinstance(x, DTensor) else x,
                                          t.model.state_dict()), _local_state):
            actual, layout = tree_flatten(extract(last))
            expected, expected_layout = tree_flatten(extract(reference))
            assert layout == expected_layout
            for a, b in zip(actual, expected):
                if torch.is_tensor(a):
                    torch.testing.assert_close(a, b, rtol=tolerance, atol=0)
                else:
                    assert a == b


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

    def metrics(folder):
        return list(map(json.loads, (folder / "metrics.jsonl").read_text().splitlines()))

    rows, reference = metrics(tmp_path), metrics(tmp_path / "reference")
    assert len(rows) == len(reference) == (3 if mode == "async" else 2)
    for actual, expected in zip(rows, reference):
        for key in ("step", "consumed_samples", "lr", "grad_norm", "policy_loss"):
            if mode == "static" and key == "grad_norm":
                assert actual[key] == pytest.approx(expected[key], rel=2 * torch.finfo(torch.float32).eps)
            else:
                assert actual[key] == expected[key]
    assert rows[0]["consumed_samples"] == 8
