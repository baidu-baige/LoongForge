# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the shared SFT loop with real gradients, checkpoints and JSONL logs."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torchdata.stateful_dataloader import StatefulDataLoader

from loongforge.engines.torch.distributed.checkpoint import get_latest_checkpoint
from loongforge.engines.torch.utils.logging import TrainingLogger
from loongforge.training.torch_args import TrainingArgs
from tests.embodied.execution.metrics import parse_jsonl, parse_line
from tests.embodied.reporting.baseline import compare
from tests.embodied.unit.training.harness import _Config, _Trainer


class _ScalarPolicy(nn.Module):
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


class _AnalyticTrainer(_Trainer):
    """Keep the update rule explicit for the independent full-batch reference."""

    def _build_model(self):
        return self.scalar

    def _build_dataloaders(self):
        return {"vla": StatefulDataLoader(self.samples, batch_size=self.training_args.per_device_batch_size)}

    def _build_optimizer(self):
        if self.training_args.optimizer == "SGD":
            return torch.optim.SGD(self.model.parameters(), lr=0.1)
        return torch.optim.AdamW(self.model.parameters(), lr=0.02, foreach=False)

    def _build_scheduler(self):
        return torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=0.8)


def _trainer(root: Path, steps: int) -> _AnalyticTrainer:
    args = TrainingArgs(
        output_dir=str(root), dtype="float32", train_iters=steps, per_device_batch_size=2,
        gradient_accumulation_steps=2, distributed_strategy="ddp", log_interval=1, detail_log_interval=0,
        save_interval=0, async_save=False, save_training_state=True, clip_grad=1.0,
        check_for_nan_in_loss_and_grad=True, loss_spike_threshold=1e6,
    )
    trainer = _AnalyticTrainer(args, _Config(), _Config())
    trainer.scalar = _ScalarPolicy()
    trainer.samples = torch.arange(12).float()
    return trainer


def _metrics(root: Path) -> list[dict]:
    return [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]


def test_accumulation_clipping_and_metrics(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO", logger=TrainingLogger.__module__)
    trainer = _trainer(tmp_path, 2)
    trainer.train()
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
        gradient_accumulation_steps=accumulation, clip_grad=0.0, optimizer="SGD",
    )
    samples = torch.arange(12).float() / 10
    trainer.samples = samples
    trainer.train()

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
    trainer.train()
    assert [(r["step"], r["consumed_samples"]) for r in _metrics(tmp_path)] == [(2, 8), (4, 16)]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1e5])
def test_loss_guard_reports_bad_step_and_recovers(tmp_path: Path, value: float) -> None:
    trainer = _trainer(tmp_path, 2)
    data = torch.ones(8)
    data[0] = value
    trainer.samples = data
    trainer.train()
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
    assert get_latest_checkpoint(str(tmp_path / "checkpoints")) == (None, 0, 0)
    trainer.training_args = replace(trainer.training_args, save_interval=1)
    trainer.train()
    assert get_latest_checkpoint(trainer.checkpoint_dir)[1:] == (1, 0)
    (Path(trainer.checkpoint_dir) / "steps_10").mkdir()
    with pytest.raises(FileNotFoundError, match="resume_meta"):
        get_latest_checkpoint(trainer.checkpoint_dir)


def test_weights_only_export_cannot_resume(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path, 1)
    trainer.training_args = replace(trainer.training_args, save_interval=1, save_training_state=False)
    trainer.train()
    with pytest.raises(FileNotFoundError, match="training state"):
        get_latest_checkpoint(trainer.checkpoint_dir)
    assert get_latest_checkpoint(trainer.checkpoint_dir, require_training_state=False)[1:] == (1, 0)


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_nonfinite_backward_with_finite_loss(tmp_path: Path, bad: float) -> None:
    trainer = _trainer(tmp_path, 1)
    weight = trainer.scalar.weight
    weight.register_hook(lambda grad: torch.full_like(grad, bad))
    trainer.train()
    row, = _metrics(tmp_path)
    assert row["policy_loss"] == pytest.approx(2.8125)
    assert row["grad_norm"] == row["skipped_iterations"] == row["nan_iterations"] == 0
    assert weight.grad.item() == 0 and torch.isfinite(weight).all()
    assert trainer.optimizer.state[weight]["exp_avg"].item() == 0
