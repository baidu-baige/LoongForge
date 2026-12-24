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
@pytest.mark.parametrize("cut", [1, 2, 5])
def test_scheduler_resume_through_warmup_and_decay(style: str, cut: int) -> None:
    args = TrainingArgs(
        train_iters=9, lr_warmup_iters=2, lr_decay_iters=8, lr_base=0.01, min_lr=0.001, lr_decay_style=style,
        lr_group="0=0.02",
    )

    def build():
        optimizer = build_optimizer(nn.Sequential(nn.Linear(1, 1), nn.Linear(1, 1)), args)
        assert len(optimizer.param_groups) == 2
        return optimizer, build_scheduler(optimizer, args)

    optimizer, scheduler = build()
    for _ in range(cut):
        optimizer.step()
        scheduler.step()
    restored, schedule = build()
    restored.load_state_dict(optimizer.state_dict())
    schedule.load_state_dict(scheduler.state_dict())
    for _ in range(args.train_iters - cut):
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


def test_custom_cosine_plateau_and_group_floors() -> None:
    args = TrainingArgs(
        train_iters=8, lr_warmup_iters=2, lr_decay_iters=8, lr_decay_start_iters=4,
        lr_base=0.01, lr_group="0=0.02", min_lr=0.001, lr_decay_style="cosine_with_min_lr", custom_lr_lambda=True,
    )

    def build():
        opt = build_optimizer(nn.Sequential(nn.Linear(1, 1), nn.Linear(1, 1)), args)
        return opt, build_scheduler(opt, args)

    opt, schedule = build()
    restored, resumed = None, None
    for step, scale in enumerate((1 / 3, 2 / 3, 1, 1, 1, None, 0.55, None, 0.1)):
        if scale is not None:
            assert sorted(schedule.get_last_lr()) == pytest.approx([0.01 * scale, 0.02 * scale])
        if step == 3:
            # Interrupt mid-plateau between warmup end (2) and decay start (4).
            restored, resumed = build()
            restored.load_state_dict(opt.state_dict())
            resumed.load_state_dict(schedule.state_dict())
        opt.step()
        schedule.step()
        if restored is not None:
            restored.step()
            resumed.step()
            assert resumed.get_last_lr() == schedule.get_last_lr()
            assert [group["lr"] for group in restored.param_groups] == schedule.get_last_lr()


def test_coat_rejects_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    from loongforge.engines.torch.optimizer.optimizer import OPTIMIZER_REGISTRY

    # Only exercise argument validation, even on hosts without Triton.
    monkeypatch.setitem(OPTIMIZER_REGISTRY, "COATAdamW", object())

    model = nn.Linear(2, 2)
    with pytest.raises(ValueError, match="does not support --zero-optimizer"):
        build_optimizer(model, TrainingArgs(optimizer="COATAdamW", zero_optimizer=True))


def test_muon_routes_matrices() -> None:
    model = nn.Linear(2, 2)
    optimizer = build_optimizer(model, TrainingArgs(optimizer="muon", distributed_strategy="ddp"))
    muon, adam = optimizer.optimizers
    assert muon.param_groups[0]["params"] == [model.weight]
    assert adam.param_groups[0]["params"] == [model.bias]
