# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the custom cosine scheduler's lr_decay_start_iters parameter.

The default lr_decay_start_iters=0 must reproduce the pre-change schedule
(cosine decay beginning immediately after warmup); a value above the warmup
length adds a constant-LR hold before the decay.
"""

import math
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from loongforge.embodied.optimizer.lr_scheduler import build_scheduler
from loongforge.embodied.train.training_args import TrainingArgs
from loongforge.embodied.train.validators import validate

PEAK_LR = 5e-5
MIN_LR = 1e-5
WARMUP_ITERS = 10000
TRAIN_ITERS = 30000


def _args(lr_decay_start_iters):
    return SimpleNamespace(
        lr_decay_style="cosine_with_min_lr",
        custom_lr_lambda=True,
        lr_warmup_iters=WARMUP_ITERS,
        min_lr=MIN_LR,
        lr_decay_iters=None,
        train_iters=TRAIN_ITERS,
        lr_decay_start_iters=lr_decay_start_iters,
    )


def _build_lambda(lr_decay_start_iters):
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=PEAK_LR)
    scheduler = build_scheduler(optimizer, _args(lr_decay_start_iters))
    assert len(scheduler.lr_lambdas) == 1
    return scheduler.lr_lambdas[0]


def _reference_lambda(step):
    """Pre-change schedule: warmup, then immediate cosine decay to end_lr."""
    if step < WARMUP_ITERS:
        init_lr = PEAK_LR / (WARMUP_ITERS + 1)
        current_lr = init_lr + (PEAK_LR - init_lr) * step / WARMUP_ITERS
        return current_lr / PEAK_LR
    decay_steps = TRAIN_ITERS - WARMUP_ITERS
    progress = min(1.0, (step - WARMUP_ITERS) / max(1, decay_steps))
    cos = 0.5 * (1 + math.cos(math.pi * progress))
    current_lr = MIN_LR + (PEAK_LR - MIN_LR) * cos
    return current_lr / PEAK_LR


def test_default_decay_start_matches_pre_change_curve():
    """lr_decay_start_iters=0 reproduces the original curve at every step."""
    current = _build_lambda(0)
    for step in range(TRAIN_ITERS + 1):
        assert math.isclose(
            current(step), _reference_lambda(step), rel_tol=0.0, abs_tol=1e-12
        ), f"LR multiplier diverged at step {step}"


def test_nonzero_decay_start_holds_peak_then_differs():
    """A decay start above warmup holds the peak LR and departs from the original."""
    held = _build_lambda(20000)
    # Warmup end through the decay start stays exactly at the peak LR.
    assert held(WARMUP_ITERS) == 1.0
    assert held(15000) == 1.0
    assert held(19999) == 1.0
    # The hold makes it strictly higher than the original, which is already decaying.
    assert _reference_lambda(15000) < 1.0
    assert held(15000) > _reference_lambda(15000)
    # Decay begins at the configured step and reaches min_lr at the end.
    assert held(20000) == 1.0
    assert held(20001) < 1.0
    assert math.isclose(held(TRAIN_ITERS), MIN_LR / PEAK_LR, rel_tol=1e-9)


@pytest.mark.parametrize("factor", [0.0, -0.1, 1.1, float("nan"), float("inf"), True, "0.5"])
def test_invalid_warmup_factor_is_rejected_before_scheduling(factor):
    args = TrainingArgs(lr_decay_style="linear_warmup_cosine_annealing", lr_warmup_start_factor=factor)
    with pytest.raises(ValueError, match="--lr-warmup-start-factor"):
        validate(args, SimpleNamespace(), SimpleNamespace())
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=PEAK_LR)
    with pytest.raises(ValueError, match="--lr-warmup-start-factor"):
        build_scheduler(optimizer, args)


@pytest.mark.parametrize("overrides, message", [
    (dict(lr_warmup_start_factor=0.0), "must be a number"),
    (dict(lr_warmup_iters=0), "effective warmup steps"),
    (dict(train_iters=1), "effective warmup steps"),
    (dict(lr_decay_iters=1), "effective warmup steps"),
    (dict(lr_decay_style="cosine_decay_with_warmup"), "requires linear_warmup_cosine_annealing"),
])
def test_warmup_factor_constraints_in_parser_and_scheduler(overrides, message):
    # The parser runs validation on a DictConfig before instantiating TrainingArgs.
    cfg = OmegaConf.merge(OmegaConf.structured(TrainingArgs(
        lr_decay_style="linear_warmup_cosine_annealing", lr_warmup_iters=5, train_iters=100,
        lr_warmup_start_factor=0.1,
    )), overrides)
    with pytest.raises(ValueError, match=message):
        validate(cfg, SimpleNamespace(), SimpleNamespace())
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=PEAK_LR)
    with pytest.raises(ValueError, match=message):
        build_scheduler(optimizer, OmegaConf.to_object(cfg))


def test_linear_warmup_keeps_default_when_start_factor_is_absent():
    args = SimpleNamespace(
        lr_decay_style="linear_warmup_cosine_annealing", lr_warmup_iters=5, lr_decay_iters=50, train_iters=50,
        min_lr=MIN_LR,
    )
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=PEAK_LR)
    scheduler = build_scheduler(optimizer, args)
    assert scheduler.get_last_lr()[0] == pytest.approx(PEAK_LR / 5)


def test_lambda_linear_does_not_require_train_or_decay_steps():
    args = SimpleNamespace(
        lr_decay_style="lambda_linear",
        lr_warmup_iters=10,
        lambda_f_min=0.1,
        lambda_f_max=1.0,
        lambda_f_start=0.01,
        lambda_cycle_length=100,
    )
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=PEAK_LR)
    assert build_scheduler(optimizer, args) is not None


@pytest.mark.parametrize("decay, expected", [(0, 0.2), (-1, None)])
def test_direct_warmup_factor_uses_effective_steps(decay, expected):
    args = SimpleNamespace(
        lr_decay_style="linear_warmup_cosine_annealing", lr_warmup_iters=5, lr_warmup_start_factor=0.2,
        lr_decay_iters=decay, train_iters=50, min_lr=MIN_LR,
    )
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=PEAK_LR)
    if expected is None:
        with pytest.raises(ValueError, match="effective warmup steps"):
            build_scheduler(optimizer, args)
        assert optimizer.param_groups[0]["lr"] == PEAK_LR
    else:
        assert build_scheduler(optimizer, args).get_last_lr()[0] == pytest.approx(PEAK_LR * expected)
