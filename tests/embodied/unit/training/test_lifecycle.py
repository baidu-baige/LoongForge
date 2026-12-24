# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run the public Torch entry point with only model and input construction replaced."""

from dataclasses import dataclass, replace
import gc
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torchdata.stateful_dataloader import StatefulDataLoader

from loongforge.engines.torch import base_trainer
from loongforge.engines.torch.distributed import checkpoint
from loongforge.training.embodied.sft import FinetuneTrainer
from loongforge.training.torch_args import TrainingArgs
from tests.embodied.unit.training.recipes import build_recipe


@dataclass
class _Config:
    model_type: str = "tiny"
    disable_train_autocast: bool = True


class _Policy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(1, 2), nn.Dropout(0.5))
        self.head = nn.Linear(2, 1)
        self.events = []

    @property
    def policy(self) -> nn.Module:
        return self.head

    def lora_requires_pretrained_checkpoint(self) -> bool:
        return False

    def on_train_begin(self, **kwargs) -> None:
        self.events.append("begin")

    def on_after_data_iterators_initialized(self, *, completed_steps, **kwargs) -> None:
        self.events.append(("ready", completed_steps))

    def set_frozen_modules_to_eval_mode(self) -> None:
        self.encoder.eval()

    def on_after_train_batch_fetch(self, *, completed_steps, micro_step, batch, **kwargs) -> None:
        self.events.append((completed_steps, micro_step, batch.flatten().tolist()))

    def forward(self, batch: torch.Tensor) -> tuple[torch.Tensor, dict]:
        assert self.training and not self.encoder[1].training
        assert all(not p.requires_grad for p in self.encoder.parameters())
        prediction = self.head(self.encoder(batch).to(self.head.weight.dtype)).float()
        target = torch.rand_like(batch) + random.random() + np.random.random()
        loss = (prediction - target).square().mean()
        return loss, {"policy_loss": loss.detach()}


def _loaders() -> dict:
    return {"vla": StatefulDataLoader(torch.arange(12).float().view(-1, 1), batch_size=2)}


class _Trainer(FinetuneTrainer):
    def _build_model(self) -> nn.Module:
        return _Policy()

    def _build_dataloaders(self) -> dict:
        return _loaders()


def _run(root: Path, steps: int, *, resume: bool = False, **options) -> _Trainer:
    args = TrainingArgs(
        output_dir=str(root), train_iters=steps, resume=resume, per_device_batch_size=2,
        gradient_accumulation_steps=2, log_interval=1, detail_log_interval=0, lr_decay_iters=6, lr_warmup_iters=1,
        lr_base=0.01, freeze_modules="encoder", distributed_strategy="ddp", dtype="float32",
        save_interval=7, save_training_state=True, manual_gc=True, **options,
    )
    trainer = _Trainer(args, _Config(), _Config())
    trainer.train()
    assert not trainer._data_iters
    assert gc.isenabled()
    assert checkpoint._pending_async_save is None
    assert checkpoint.get_latest_checkpoint(trainer.checkpoint_dir)[1] == steps
    return trainer


@pytest.fixture(autouse=True)
def keep_pytest_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    # setup_logging(force=True) closes pytest's own capture handlers.
    monkeypatch.setattr(base_trainer, "setup_logging", lambda *args: None)


@pytest.mark.parametrize("fmt,cut", [
    *[(fmt, cut) for fmt in ("dcp", "pt", "safetensors") for cut in (2, 3, 4)],
    ("async", 2), ("lora", 2),
])
def test_public_train_resume(tmp_path: Path, fmt: str, cut: int) -> None:
    lora = fmt == "lora"
    if lora:
        pytest.importorskip("peft")
    options = dict(
        save_format="dcp" if fmt in ("async", "lora") else fmt, async_save=fmt == "async",
        use_lora=lora, lora_target_modules="head", lora_r=1,
    )
    ref = _run(tmp_path / "reference", 6, **options)
    first = _run(tmp_path, cut, **options)
    if lora:
        saved = tmp_path / "checkpoints/steps_2"
        assert (saved / "adapter_meta.json").is_file() and (saved / "adapter_model.safetensors").is_file()
        assert all("lora_" in n for n, p in first.model.named_parameters() if p.requires_grad)
    last = _run(tmp_path, 6, resume=True, **options)
    assert first.model.events[:2] == ["begin", ("ready", 0)]
    assert last.model.events[:2] == ["begin", ("ready", cut)]
    assert len(ref.model.events) == 14
    assert first.model.events + last.model.events[2:] == ref.model.events
    left, right = last.optimizer.state_dict(), ref.optimizer.state_dict()
    assert left["param_groups"] == right["param_groups"]
    torch.testing.assert_close(left["state"], right["state"], atol=0, rtol=0)
    for attr in ("model", "lr_scheduler"):
        torch.testing.assert_close(getattr(last, attr).state_dict(), getattr(ref, attr).state_dict(), atol=0, rtol=0)
    keys = ("step", "consumed_samples", "lr", "grad_norm", "policy_loss")

    def metrics(root: Path) -> list:
        return [[row[k] for k in keys] for row in map(json.loads, (root / "metrics.jsonl").read_text().splitlines())]

    assert len(metrics(tmp_path)) == 6
    assert metrics(tmp_path) == metrics(tmp_path / "reference")


@pytest.mark.parametrize("name", ["gr00t_n1_6", "gr00t_n1_7"])
def test_groot_eager_step(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recipe = build_recipe(name, tmp_path, monkeypatch)
    args = TrainingArgs(
        train_iters=1, output_dir=str(tmp_path), distributed_strategy="ddp", dtype="float32",
        freeze_modules="encoder", save_interval=0, log_interval=1, per_device_batch_size=2,
    )
    trainer = type(recipe)(args, recipe.model_cfg, recipe.data_cfg)
    monkeypatch.setattr(trainer, "_build_model", _Policy)
    monkeypatch.setattr(trainer, "_build_dataloaders", _loaders)
    trainer.train()
    assert trainer.completed_steps == 1
    assert trainer.model.events[2] == (0, 0, [0, 1])
    assert trainer.optimizer.state[trainer.model.head.weight]["step"] == 1


def test_vlda_resume_metadata_and_ema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = build_recipe("vlda", tmp_path, monkeypatch)
    trainer.training_args = replace(trainer.training_args, save_format="dcp", distributed_strategy="ddp")
    with pytest.raises(ValueError, match="safetensors"):
        trainer._build_model()
    trainer.training_args = replace(
        trainer.training_args, save_format="pt", dataset_strategy="vlda", distributed_strategy="ddp",
        output_dir=str(tmp_path), train_iters=2, log_interval=1, save_interval=2,
        dtype="float32", freeze_modules="encoder",
        save_training_state=True, async_save=False,
    )
    trainer = type(trainer)(trainer.training_args, trainer.model_cfg, trainer.data_cfg)
    policy = _Policy()
    ema = []
    policy.update_teacher_ema = ema.append
    policy.model = SimpleNamespace(initialize_training_modules=lambda seed: None)
    from loongforge.training.embodied import sft

    monkeypatch.setattr(sft, "build_model", lambda cfg: policy)
    data = torch.arange(12).float().view(-1, 1)
    data.meta = SimpleNamespace(stats={"action": {"mean": torch.ones(1)}})
    data.fingerprint = "fixture"
    monkeypatch.setattr(sft, "build_dataloader", lambda *args: StatefulDataLoader(data, batch_size=2))
    trainer.train()
    start, end = trainer.model_cfg.ema_start, trainer.model_cfg.ema_end
    assert ema == pytest.approx([start, (start + end) / 2])
    saved = tmp_path / "checkpoints/steps_2"
    monkeypatch.setattr(trainer, "_load_pretrained", lambda path: None)
    trainer._handle_resume(saved, 2, 0)
    data.fingerprint = "different"
    with pytest.raises(ValueError, match="dataset metadata"):
        trainer._build_dataloaders()
    trainer.training_args = replace(trainer.training_args, seed=trainer.training_args.seed + 1)
    with pytest.raises(ValueError, match="configuration changed"):
        trainer._handle_resume(saved, 2, 0)
    (saved / "assets/norm_stats.json").write_text("{}")
    with pytest.raises(ValueError, match="normalization statistics"):
        trainer._handle_resume(saved, 2, 0)


def test_teacher_queue_saves_unconsumed_position(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recipe = build_recipe("lingbot_vla_v2", tmp_path, monkeypatch)
    calls = []
    teacher = SimpleNamespace(
        has_executor=True, setup=lambda *args: None, submit=lambda batch: batch.clone(), close=lambda: None,
        prepare_batch=lambda policy, batch, handle: calls.append((batch.clone(), handle)),
    )
    args = TrainingArgs(
        train_iters=2, output_dir=str(tmp_path), distributed_strategy="ddp", dtype="float32", freeze_modules="encoder",
        per_device_batch_size=2, gradient_accumulation_steps=2, save_training_state=True,
        save_interval=1, save_format="dcp", async_save=False, use_tensor_wise_optimizer=True,
    )
    trainer = type(recipe)(args, recipe.model_cfg, recipe.data_cfg)
    monkeypatch.setattr(trainer, "_batch_enricher", teacher)
    monkeypatch.setattr(trainer, "_build_model", _Policy)
    monkeypatch.setattr(trainer, "_build_dataloaders", _loaders)
    trainer.train()
    assert len(calls) == 4 and calls[0][1] is None
    for batch, handle in calls[2:]:
        assert torch.equal(batch, handle)
    assert not trainer._lookahead
    saved = tmp_path / "checkpoints/steps_1/dataloader/dl_rank0.pt"
    state = torch.load(saved, map_location="cpu", weights_only=False)
    loader = _loaders()["vla"]
    loader.load_state_dict(state["vla"])
    iterator = iter(loader)
    assert all(torch.equal(next(iterator), batch) for batch, _ in calls[2:])


def test_lingbot_loss_guard_and_metric_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = build_recipe("lingbot_va_libero", tmp_path, monkeypatch)
    from loongforge.engines.torch.utils.logging import StageTimers, TrainingLogger
    from loongforge.training.embodied.custom.lingbot_va import lingbot_finetune_trainer as module

    # Exercise the same guard on CPU without requiring an Inductor compiler.
    monkeypatch.setattr(module, "_COMPILED_DEVICE_LOSS_GUARD", module._device_loss_guard)
    trainer.logger = TrainingLogger(str(tmp_path))
    trainer._stage_timers = StageTimers()
    trainer.training_args = replace(trainer.training_args, loss_spike_threshold=10)
    trainer._step_loss_spiked = trainer._step_loss_is_nan = False
    logs = {}
    for value, grad in ((2.0, 0.5), (100.0, 0.0)):
        loss = torch.tensor(value, requires_grad=True)
        mapped = module._map_loss_log_dict(
            {"video loss": loss.detach(), "action loss": loss.detach()},
            backward_loss=loss, gradient_accumulation_steps=2,
        )
        trainer._backward_loss(loss, mapped, logs, 2)
        assert loss.grad.item() == grad
    trainer._finish_device_loss_guard(logs, 2)
    assert logs == {"lingbot_video_loss": 51, "lingbot_diffusion_action_loss": 51, "action_loss": 102}
    assert trainer._step_loss_spiked and not trainer._step_loss_is_nan
    assert not trainer._lingbot_loss_guard_records


def test_step_zero_resume_loads_saved_state(tmp_path: Path) -> None:
    """A valid steps_0 must restore its weights even though completed_steps is falsy."""
    args = TrainingArgs(
        output_dir=str(tmp_path), train_iters=1, freeze_modules="encoder", distributed_strategy="ddp",
        dtype="float32", save_format="pt", save_training_state=True, async_save=False, save_interval=0,
    )
    first = _Trainer(args, _Config(), _Config())
    first._setup()
    with torch.no_grad():
        first.model.head.bias.fill_(7.0)
    first._save_checkpoint()
    first._finalize()
    assert checkpoint.get_latest_checkpoint(first.checkpoint_dir)[1] == 0
    restarted = _Trainer(replace(args, resume=True), _Config(), _Config())
    restarted.train()
    assert restarted.completed_steps == 1
    assert restarted.model.head.bias.item() == pytest.approx(7.0, abs=0.01)


class _ChangedRandomStream(AssertionError):
    pass


@pytest.mark.xfail(strict=True, raises=_ChangedRandomStream, reason="Second iterator consumes restored CPU RNG")
def test_auxiliary_loader_resume_rng(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def loaders(self) -> dict:
        return {**_loaders(), "aux": StatefulDataLoader(torch.arange(8), batch_size=2)}

    monkeypatch.setattr(_Trainer, "_build_dataloaders", loaders)
    options = dict(save_format="pt", async_save=False)
    ref = _run(tmp_path / "reference", 2, **options)
    _run(tmp_path, 1, **options)
    resumed = _run(tmp_path, 2, resume=True, **options)
    assert resumed.model.events[2:] == ref.model.events[4:]
    if not torch.equal(resumed.model.head.weight, ref.model.head.weight):
        raise _ChangedRandomStream("Model update differs with identical samples after auxiliary loader initialization")


def test_finalize_stops_persistent_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    loader = StatefulDataLoader(
        torch.arange(12).float().view(-1, 1), batch_size=2, num_workers=1, persistent_workers=True, timeout=60,
    )
    workers = []

    def record_workers(self, **kwargs) -> None:
        workers.extend(loader._iterator._workers)

    monkeypatch.setattr(_Trainer, "_build_dataloaders", lambda self: {"vla": loader})
    monkeypatch.setattr(_Policy, "on_after_train_batch_fetch", record_workers)
    _run(tmp_path, 1, save_format="pt", async_save=False)
    assert loader._iterator is None and workers and all(not w.is_alive() for w in workers)
