# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the shared SFT loop with real gradients, checkpoints and JSONL logs."""

from dataclasses import dataclass, replace
from datetime import timedelta
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import distributed as dist, nn
from torchdata.stateful_dataloader import StatefulDataLoader

from loongforge.data.embodied.dataloader import _apply_transform
from loongforge.engines.torch.distributed import DistributedContext, checkpoint
from loongforge.engines.torch.distributed.checkpoint import get_latest_checkpoint, resume_training_state
from loongforge.engines.torch.optimizer.optimizer import build_optimizer
from loongforge.engines.torch.utils.logging import TrainingLogger
from loongforge.training.embodied.sft import FinetuneTrainer
from loongforge.training.torch_args import TrainingArgs
from tests.embodied.execution.metrics import parse_jsonl, parse_line
from tests.embodied.reporting.baseline import compare


class _Policy(nn.Module):
    """One trainable scalar, one checkpointed buffer and a model-specific metric."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0]))
        self.register_buffer("offset", torch.tensor([0.25]))
        self.seen = []

    def forward(self, batch: torch.Tensor, *, iteration: int) -> tuple[torch.Tensor, dict]:
        self.seen.append((iteration, batch.tolist()))
        loss = (self.weight * batch - self.offset).square().mean()
        return loss, {"policy_loss": loss.detach(), "aux_loss": 2 * loss.detach()}


def _trainer(root: Path, steps: int, model: nn.Module | None = None) -> FinetuneTrainer:
    root.mkdir(exist_ok=True)
    args = TrainingArgs(
        train_iters=steps, per_device_batch_size=2, gradient_accumulation_steps=2,
        distributed_strategy="ddp", log_interval=1, detail_log_interval=0,
        save_interval=0, async_save=False, save_training_state=True, clip_grad=1.0,
        check_for_nan_in_loss_and_grad=True, loss_spike_threshold=1e6,
    )
    cfg = SimpleNamespace(model_type="test", disable_train_autocast=True)
    trainer = FinetuneTrainer(args, cfg, None)
    trainer.ctx = DistributedContext()
    trainer.output_dir = str(root)
    trainer.checkpoint_dir = str(root / "checkpoints")
    trainer.logger = TrainingLogger(str(root))
    trainer.model = model if model is not None else _Policy()
    trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=0.02, foreach=False)
    trainer.lr_scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, step_size=1, gamma=0.8)
    trainer.dataloaders = {"vla": StatefulDataLoader(torch.arange(12).float(), batch_size=2)}
    return trainer


def _metrics(root: Path) -> list[dict]:
    return [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]


def _restore(trainer: FinetuneTrainer) -> None:
    path, step, epoch = get_latest_checkpoint(trainer.checkpoint_dir)
    trainer._handle_resume(path, step, epoch)
    saved_epoch, loaders, rng = resume_training_state(
        trainer.model, trainer.optimizer, trainer.lr_scheduler, path, trainer.ctx, restore_rng=False
    )
    assert saved_epoch == epoch
    assert loaders.keys() == {"vla"} and rng is not None
    trainer._resume_dataloader_state = loaders
    trainer._resume_rng_per_rank = rng
    trainer._restore_dataloader_states()


def test_accumulation_clipping_and_metrics(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO", logger=TrainingLogger.__module__)
    trainer = _trainer(tmp_path, 2)
    trainer._training_loop()
    rows = _metrics(tmp_path)
    assert [row["step"] for row in rows] == [1, 2]
    assert [row["consumed_samples"] for row in rows] == [4, 8]
    assert trainer.model.seen == [(0, [0, 1]), (0, [2, 3]), (1, [4, 5]), (1, [6, 7])]
    # Analytical full batch reference for mean((w*x - 0.25)^2), x=0..3, w=1.
    assert rows[0]["policy_loss"] == pytest.approx(2.8125)
    assert rows[0]["grad_norm"] == pytest.approx(6.25)
    assert trainer.model.weight.grad.norm().item() == pytest.approx(1.0)
    for row in rows:
        assert row["aux_loss"] == 2 * row["policy_loss"]
        assert row["lr"] == pytest.approx(0.02 * 0.8 ** row["step"])
        assert row["samples_per_sec"] * row["step_time"] == pytest.approx(4)
        assert row["nan_iterations"] == row["skipped_iterations"] == 0
    console = [record for line in caplog.messages if (record := parse_line(line))]
    assert [r["policy_loss"] for r in console] == pytest.approx([r["policy_loss"] for r in rows])
    records = parse_jsonl(tmp_path / "metrics.jsonl")
    assert [r["policy_loss"] for r in records] == [r["policy_loss"] for r in rows]


@pytest.mark.parametrize("accumulation", [1, 2, 4])
def test_sgd_matches_full_batch_updates(tmp_path: Path, accumulation: int) -> None:
    """Independent reference for scaling, gradient reset, and the LR used for each update."""
    trainer = _trainer(tmp_path, 3)
    batch_size = 4 // accumulation
    trainer.training_args = replace(
        trainer.training_args, per_device_batch_size=batch_size,
        gradient_accumulation_steps=accumulation, clip_grad=0.0,
    )
    samples = torch.arange(12).float() / 10
    trainer.dataloaders["vla"] = StatefulDataLoader(samples, batch_size=batch_size)
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.1)
    trainer.lr_scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, step_size=1, gamma=0.8)
    trainer._training_loop()

    weight = 1.0
    rows = _metrics(tmp_path)
    assert len(rows) == 3
    for step, inputs in enumerate(samples.double().split(4)):
        residual = weight * inputs - 0.25
        gradient = 2 * (residual * inputs).mean().item()
        assert rows[step]["policy_loss"] == pytest.approx(residual.square().mean().item())
        assert rows[step]["grad_norm"] == pytest.approx(abs(gradient))
        weight -= 0.1 * 0.8**step * gradient
    assert trainer.model.weight.item() == pytest.approx(weight)


def test_log_interval_counts_optimizer_steps(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path, 5)
    trainer.training_args = replace(trainer.training_args, log_interval=2)
    trainer._training_loop()
    assert [(r["step"], r["consumed_samples"]) for r in _metrics(tmp_path)] == [(2, 8), (4, 16)]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1e5])
def test_loss_guard_reports_bad_step_and_recovers(tmp_path: Path, value: float) -> None:
    trainer = _trainer(tmp_path, 2)
    data = torch.ones(8)
    data[0] = value
    trainer.dataloaders["vla"] = StatefulDataLoader(data, batch_size=2)
    trainer._training_loop()
    first, second = _metrics(tmp_path)
    assert first["skipped_iterations"] == second["skipped_iterations"] == 1
    assert first["nan_iterations"] == second["nan_iterations"] == int(not np.isfinite(value))
    if np.isfinite(value):
        assert first["policy_loss"] > trainer.training_args.loss_spike_threshold
    else:
        # Preserve evidence of numerical failure for the regression checker.
        failures, _ = compare(parse_jsonl(tmp_path / "metrics.jsonl"), [{"iteration": 1, "policy_loss": 0.0}], 0, 0)
        assert any("policy_loss@iter1: actual is non-finite" in failure for failure in failures)
    assert not trainer._step_loss_spiked and not trainer._step_loss_is_nan
    assert np.isfinite(second["policy_loss"]) and torch.isfinite(trainer.model.weight).all()


def test_incomplete_latest_checkpoint_does_not_silently_rewind(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path, 1)
    assert get_latest_checkpoint(trainer.checkpoint_dir) == (None, 0, 0)
    trainer.training_args = replace(trainer.training_args, save_interval=1)
    trainer._training_loop()
    assert get_latest_checkpoint(trainer.checkpoint_dir)[1:] == (1, 0)
    (Path(trainer.checkpoint_dir) / "steps_10").mkdir()
    with pytest.raises(FileNotFoundError, match="resume_meta"):
        get_latest_checkpoint(trainer.checkpoint_dir)


def test_weights_only_export_cannot_resume(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path, 1)
    trainer.training_args = replace(trainer.training_args, save_interval=1, save_training_state=False)
    trainer._training_loop()
    with pytest.raises(FileNotFoundError, match="training state"):
        get_latest_checkpoint(trainer.checkpoint_dir)
    assert get_latest_checkpoint(trainer.checkpoint_dir, require_training_state=False)[1:] == (1, 0)


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_nonfinite_backward_with_finite_loss(tmp_path: Path, bad: float) -> None:
    trainer = _trainer(tmp_path, 1)
    weight = trainer.model.weight
    weight.register_hook(lambda grad: torch.full_like(grad, bad))
    trainer._training_loop()
    row, = _metrics(tmp_path)
    assert row["policy_loss"] == pytest.approx(2.8125)
    assert row["grad_norm"] == row["skipped_iterations"] == row["nan_iterations"] == 0
    assert weight.grad.item() == 0 and torch.isfinite(weight).all()
    assert trainer.optimizer.state[weight]["exp_avg"].item() == 0


def _distributed_step(rank: int, root: Path, mode: str) -> None:
    """Compare a two-step run with a checkpoint restart after step one."""
    dist.init_process_group(
        "gloo", init_method=(root / "init").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )

    fsdp = mode.startswith("fsdp")
    zero = mode in ("zero", "mixed_zero")

    def run(folder: Path, steps: int, resume: bool = False) -> FinetuneTrainer:
        trainer = _trainer(folder, steps)
        trainer.training_args = replace(
            trainer.training_args, clip_grad=0.0, save_interval=int(steps == 1),
            save_format=mode.split("-")[1] if fsdp else "dcp", distributed_strategy="fsdp" if fsdp else "ddp",
            resume=resume, zero_optimizer=zero, lr_base=0.02, dtype="float32",
            zero_master_param_dtype="fp32" if mode == "mixed_zero" else "none",
        )
        trainer.ctx.rank, trainer.ctx.world_size, trainer.ctx._initialized = rank, 2, True
        trainer.logger = TrainingLogger(str(folder), is_main=rank == 0)
        sync = []
        if mode == "mixed_zero":
            trainer.model.offset = nn.Parameter(trainer.model.offset.bfloat16())
        if fsdp:
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.fsdp import fully_shard

            trainer.model = fully_shard(trainer.model, mesh=init_device_mesh("cpu", (2,)))
        else:
            trainer.model = nn.parallel.DistributedDataParallel(trainer.model, static_graph=mode == "static")
            trainer.model.register_forward_pre_hook(lambda model, args: sync.append(model.require_backward_grad_sync))
        trainer.optimizer = build_optimizer(trainer.model, trainer.training_args)
        trainer.lr_scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, step_size=1, gamma=0.8)
        samples = torch.arange(8).float() + rank * 4
        trainer.dataloaders["vla"] = StatefulDataLoader(samples, batch_size=2)
        torch.random.default_generator.manual_seed((10 if resume else 100) + rank)
        if resume:
            _restore(trainer)
        trainer._training_loop()
        if not fsdp:
            assert sync == [mode == "static", True] + ([False, True] if steps == 2 and not resume else [])
            if steps == 1:
                assert trainer.model.module.weight.grad.item() == pytest.approx(33.25)
        return trainer

    try:
        reference = run(root / "reference", 2)
        expected = torch.rand(4)
        first = run(root, 1)
        dist.barrier()
        last = run(root, 2, resume=True)
        assert torch.equal(torch.rand(4), expected)
        models = [t.model if fsdp else t.model.module for t in (first, last, reference)]
        assert models[0].seen + models[1].seen == models[2].seen
        assert last.lr_scheduler.state_dict() == reference.lr_scheduler.state_dict()
        torch.testing.assert_close(last.model.state_dict(), reference.model.state_dict(), rtol=0, atol=0)
        if zero:
            with pytest.raises(RuntimeError, match="original world size"):
                checkpoint._load_zero_optimizer_state(
                    root / "checkpoints/steps_1", last.optimizer, DistributedContext(),
                )
            for trainer in (last, reference):
                trainer.optimizer.consolidate_state_dict(to=0)
            if rank != 0:
                return

        def states(trainer: FinetuneTrainer) -> list:
            state = trainer.optimizer.state_dict()
            if mode == "mixed_zero":
                assert len(state) == 2
                return state
            return [state]

        for left, right in zip(states(last), states(reference)):
            # Consolidated FSDP checkpoints represent beta tuples as lists.
            for group in left["param_groups"] + right["param_groups"]:
                group["betas"] = tuple(group["betas"])
            assert left["param_groups"] == right["param_groups"]
            # Static DDP repeats its bootstrap reduction after restart, changing FP32 addition order.
            tolerance = 2 * torch.finfo(torch.float32).eps if mode == "static" else 0
            torch.testing.assert_close(left["state"], right["state"], rtol=tolerance, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU DDP requires Gloo")
@pytest.mark.parametrize("mode", ["ddp", "static", "zero", "mixed_zero", "fsdp-dcp", "fsdp-safetensors", "fsdp-pt"])
def test_global_mean_and_rank_local_resume(tmp_path: Path, mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    torch.multiprocessing.spawn(_distributed_step, args=(tmp_path, mode), nprocs=2)
    rows = _metrics(tmp_path)
    reference = _metrics(tmp_path / "reference")
    assert len(rows) == len(reference) == 2
    for actual, expected in zip(rows, reference):
        for key in ("step", "consumed_samples", "lr", "grad_norm", "policy_loss"):
            if mode == "static" and key == "grad_norm":
                assert actual[key] == pytest.approx(expected[key], rel=2 * torch.finfo(torch.float32).eps)
            else:
                assert actual[key] == expected[key]
    row = rows[0]
    # Reference covers both ranks, x=0..7. Avoid clipping both local gradients to the same value.
    assert row["policy_loss"] == pytest.approx(15.8125)
    norm = (33.25**2 + 6.5**2)**0.5 if mode == "mixed_zero" else 33.25
    assert row["grad_norm"] == pytest.approx(norm)
    assert row["consumed_samples"] == 8
    assert row["samples_per_sec"] * row["step_time"] == pytest.approx(4)


@dataclass
class _SequenceBatch:
    values: torch.Tensor
    valid: torch.Tensor

    def to(self, device: torch.device) -> "_SequenceBatch":
        return _SequenceBatch(self.values.to(device), self.valid.to(device))


def _collate(sequences: list[torch.Tensor]) -> _SequenceBatch:
    values = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=-100.0)
    return _SequenceBatch(values, values != -100)


class _SequencePolicy(nn.Module):
    """No iteration keyword. The auxiliary loss has its own reporting scale."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))
        self.encoder = nn.Linear(1, 1, bias=False)
        nn.init.ones_(self.encoder.weight)

    def forward(self, batch: _SequenceBatch) -> tuple[torch.Tensor, dict]:
        features = self.encoder(batch.values.unsqueeze(-1)).squeeze(-1)
        video = (features[batch.valid] * self.scale).square().mean()
        action = (self.scale - 1).square()
        return video + 0.5 * action, {"video_loss": video.detach(), "action_loss": action.detach()}


def test_online_and_cached_sequences_train_identically(tmp_path: Path) -> None:
    def encode(index: int) -> torch.Tensor:
        return torch.arange(1 + index % 4).float() + index

    runs = []
    cached = [torch.tensor([i + j for j in range(i % 4 + 1)], dtype=torch.float32) for i in range(12)]
    for mode in ("online", "cached"):
        dataset = range(12)
        data = _apply_transform(dataset, encode) if mode == "online" else cached
        trainer = _trainer(tmp_path / mode, 3, _SequencePolicy())
        trainer.dataloaders["vla"] = StatefulDataLoader(data, batch_size=2, collate_fn=_collate)
        trainer._freeze_modules("encoder")
        trainer._training_loop()
        assert trainer.model.encoder.weight.grad is None
        assert trainer.model.encoder.weight.item() == 1.0
        assert trainer.model.scale.item() != 0.5
        rows = _metrics(tmp_path / mode)
        assert len(rows) == 3 and rows[0]["action_loss"] == pytest.approx(0.25)
        # Average the two micro-batch means over valid positions only.
        assert rows[0]["video_loss"] == pytest.approx(0.25 * (5 / 3 + 115 / 7) / 2)
        runs.append((trainer.model.state_dict(), [(r["video_loss"], r["action_loss"]) for r in rows]))
    torch.testing.assert_close(*runs, rtol=0, atol=0)
