# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run the public Torch entry point with only model and input construction replaced."""

from dataclasses import dataclass, replace
import gc
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torchdata.stateful_dataloader import StatefulDataLoader

from loongforge.engines.torch.distributed import checkpoint
from loongforge.training.embodied.sft import FinetuneTrainer
from loongforge.training.torch_args import TrainingArgs


@dataclass
class _Config:
    model_type: str = "tiny"
    disable_train_autocast: bool = True


class _Policy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(1, 2), nn.Dropout(0.5))
        self.features = nn.Identity()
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
        encoded = self.encoder(batch.to(self.encoder[0].weight.dtype)).to(batch.dtype)
        prediction = self.head(self.features(encoded).to(self.head.weight.dtype)).float()
        target = torch.rand_like(batch) + random.random() + np.random.random()
        loss = (prediction - target).square().mean()
        return loss, {"policy_loss": loss.detach()}


def _loaders() -> dict:
    return {"vla": StatefulDataLoader(torch.arange(12).float().view(-1, 1), batch_size=2)}


def full_model_params(trainer: FinetuneTrainer) -> dict[str, torch.Tensor]:
    """Snapshot full CPU parameters while distributed collectives are still active."""
    module = getattr(trainer.model, "module", trainer.model)
    return {
        name: (param.full_tensor() if hasattr(param, "full_tensor") else param).detach().cpu().clone()
        for name, param in module.named_parameters()
    }


class _Trainer(FinetuneTrainer):
    def _build_model(self) -> nn.Module:
        return _Policy()

    def _build_dataloaders(self) -> dict:
        return _loaders()

    def _wrap_model_for_training(self) -> None:
        super()._wrap_model_for_training()
        self.initial_params = full_model_params(self)

    def _finalize(self) -> None:
        self.final_params = full_model_params(self)
        super()._finalize()


def _run(root: Path, steps: int, *, resume: bool = False, trainer_cls=_Trainer, **options) -> _Trainer:
    args = TrainingArgs(
        output_dir=str(root), train_iters=steps, resume=resume, per_device_batch_size=2,
        gradient_accumulation_steps=2, log_interval=1, detail_log_interval=0, lr_decay_iters=6, lr_warmup_iters=1,
        lr_base=0.01, freeze_modules="encoder", distributed_strategy="ddp", dtype="float32",
        save_interval=7, save_training_state=True, manual_gc=True,
    )
    trainer = trainer_cls(replace(args, **options), _Config(), _Config())
    trainer.train()
    assert not trainer._data_iters
    assert gc.isenabled()
    assert checkpoint._pending_async_save is None
    assert checkpoint.get_latest_checkpoint(trainer.checkpoint_dir)[1] == steps
    return trainer
