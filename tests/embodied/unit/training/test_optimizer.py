# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the production optimizer groups and all advertised LR schedules."""

from dataclasses import fields

import pytest
from torch import nn

from loongforge.engines.torch.optimizer.lr_scheduler import build_param_groups, build_scheduler
from loongforge.engines.torch.optimizer.optimizer import build_optimizer
from loongforge.training.torch_args import TrainingArgs


_STYLES = next(f.metadata["choices"] for f in fields(TrainingArgs) if f.name == "lr_decay_style")


@pytest.mark.parametrize("style", _STYLES)
def test_scheduler_resume_through_warmup_and_decay(style: str) -> None:
    args = TrainingArgs(
        train_iters=9, lr_warmup_iters=2, lr_decay_iters=8, lr_base=0.01, min_lr=0.001, lr_decay_style=style,
    )

    def build():
        optimizer = build_optimizer(nn.Linear(1, 1), args)
        return optimizer, build_scheduler(optimizer, args)

    optimizer, scheduler = build()
    # Interrupt before warmup ends.
    optimizer.step()
    scheduler.step()
    restored, schedule = build()
    restored.load_state_dict(optimizer.state_dict())
    schedule.load_state_dict(scheduler.state_dict())
    for _ in range(8):
        for opt, sched in ((optimizer, scheduler), (restored, schedule)):
            opt.step()
            sched.step()
        assert schedule.get_last_lr() == scheduler.get_last_lr()
        assert [group["lr"] for group in restored.param_groups] == scheduler.get_last_lr()
        assert all(0 <= lr < float("inf") for lr in schedule.get_last_lr())


def test_parameter_groups_first_match_and_decay_exemptions() -> None:
    model = nn.Module()
    model.block = nn.Sequential(nn.Linear(2, 2), nn.LayerNorm(2), nn.Linear(2, 2))
    model.no_weight_decay = lambda: {"block.2.weight"}
    model.block[2].bias.requires_grad_(False)
    args = TrainingArgs(lr_group="block.0=0.01,block=0.02", weight_decay=0.2, weight_decay_grouping="bias_norm")
    groups = build_param_groups(model, args)
    actual = [(p, group["lr"], group["weight_decay"]) for group in groups for p in group["params"]]
    assert len(actual) == len({id(p) for p, _, _ in actual}) == 5
    assert {p: (lr, decay) for p, lr, decay in actual} == {
        model.block[0].weight: (0.01, 0.2), model.block[0].bias: (0.01, 0.0),
        model.block[1].weight: (0.02, 0.0), model.block[1].bias: (0.02, 0.0),
        model.block[2].weight: (0.02, 0.0),
    }
