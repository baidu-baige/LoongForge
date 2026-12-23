# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the shared SFT loop with real gradients, checkpoints and JSONL logs."""

from dataclasses import dataclass, replace
from datetime import timedelta
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import distributed as dist, nn
from torchdata.stateful_dataloader import StatefulDataLoader

from loongforge.data.embodied.dataloader import _apply_transform
from loongforge.engines.torch.distributed import DistributedContext
from loongforge.engines.torch.distributed.checkpoint import get_latest_checkpoint, resume_training_state
from loongforge.engines.torch.utils.logging import TrainingLogger
from loongforge.training.embodied.sft import FinetuneTrainer
from loongforge.training.torch_args import TrainingArgs
from tests.embodied.execution.metrics import parse_jsonl, parse_line


class _Policy(nn.Module):
    """One trainable scalar, one checkpointed buffer and a model-specific metric."""

    def __init__(self, stochastic: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0]))
        self.register_buffer("offset", torch.tensor([0.25]))
        self.stochastic = stochastic
        self.seen = []

    def forward(self, batch: torch.Tensor, *, iteration: int) -> tuple[torch.Tensor, dict]:
        self.seen.append((iteration, batch.tolist()))
        target = self.offset
        if self.stochastic:
            target = target + torch.rand(1) + random.random() + np.random.random()
        loss = (self.weight * batch - target).square().mean()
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


@pytest.mark.parametrize("fmt", ["dcp", "safetensors", "pt"])
@pytest.mark.parametrize("cut", [2, 3, 4], ids=["mid-epoch", "boundary", "next-epoch"])
def test_resume_matches_uninterrupted_steps(tmp_path: Path, fmt: str, cut: int) -> None:
    trainer = _trainer(tmp_path, cut, _Policy(stochastic=True))
    trainer.training_args = replace(trainer.training_args, save_format=fmt, save_interval=cut)
    trainer._training_loop()
    resumed = _trainer(tmp_path, 6, _Policy(stochastic=True))
    resumed.training_args = replace(resumed.training_args, save_format=fmt, resume=True)
    with torch.no_grad():
        resumed.model.weight.zero_()
        resumed.model.offset.zero_()
    # A restart cannot rely on random streams left behind by the interrupted run.
    random.seed(7)
    np.random.seed(8)
    torch.random.default_generator.manual_seed(9)
    _restore(resumed)
    assert resumed.completed_steps == cut
    resumed._training_loop()

    random.seed(42)
    np.random.seed(42)
    torch.random.default_generator.manual_seed(42)
    reference = _trainer(tmp_path / "reference", 6, _Policy(stochastic=True))
    reference._training_loop()
    assert trainer.model.seen + resumed.model.seen == reference.model.seen
    expected = _metrics(tmp_path / "reference")
    actual = _metrics(tmp_path)
    assert len(actual) == len(expected) == 6
    for row, baseline in zip(actual, expected):
        for key in ("step", "consumed_samples", "lr", "grad_norm", "policy_loss", "aux_loss"):
            assert row[key] == baseline[key], (row["step"], key)
    for attr in ("model", "optimizer", "lr_scheduler"):
        torch.testing.assert_close(
            getattr(resumed, attr).state_dict(), getattr(reference, attr).state_dict(), rtol=0, atol=0
        )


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
        trainer.training_args, per_device_batch_size=batch_size, gradient_accumulation_steps=accumulation, clip_grad=0.0,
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


def _ddp_trainer(root: Path, rank: int) -> FinetuneTrainer:
    trainer = _trainer(root, 1)
    trainer.training_args = replace(trainer.training_args, clip_grad=0.0, save_interval=1, save_format="dcp")
    trainer.ctx.rank, trainer.ctx.world_size, trainer.ctx._initialized = rank, 2, True
    trainer.logger = TrainingLogger(str(root), is_main=rank == 0)
    trainer.model = nn.parallel.DistributedDataParallel(trainer.model)
    samples = torch.arange(8).float() + rank * 4
    trainer.dataloaders["vla"] = StatefulDataLoader(samples, batch_size=2)
    return trainer


def _distributed_step(rank: int, root: Path) -> None:
    """Exercise DDP no_sync, rank averaging and per-rank DCP state on CPU."""
    dist.init_process_group(
        "gloo", init_method=(root / "init").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        torch.random.default_generator.manual_seed(100 + rank)
        trainer = _ddp_trainer(root, rank)
        sync = []
        trainer.model.register_forward_pre_hook(lambda model, args: sync.append(model.require_backward_grad_sync))
        trainer._training_loop()
        assert sync == [False, True]
        assert trainer.model.module.weight.grad.item() == pytest.approx(33.25)

        expected = torch.rand(4)
        dist.barrier()
        restarted = _ddp_trainer(root, rank)
        _restore(restarted)
        restarted._init_data_iterator("vla")
        assert torch.equal(torch.rand(4), expected)
        assert torch.equal(restarted._fetch_batch_cpu("vla"), trainer._fetch_batch_cpu("vla"))
        assert torch.equal(restarted.model.module.weight, trainer.model.module.weight)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU DDP requires Gloo")
def test_ddp_global_mean_and_rank_local_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    torch.multiprocessing.spawn(_distributed_step, args=(tmp_path,), nprocs=2)
    row, = _metrics(tmp_path)
    # Reference covers both ranks, x=0..7. Avoid clipping both local gradients to the same value.
    assert row["policy_loss"] == pytest.approx(15.8125)
    assert row["grad_norm"] == pytest.approx(33.25)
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

    def __init__(self):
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
    for mode in ("online", "cached"):
        dataset = range(12)
        data = _apply_transform(dataset, encode) if mode == "online" else [encode(i) for i in dataset]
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
