# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the custom cosine scheduler's lr_decay_start_iters parameter.

The default lr_decay_start_iters=0 must reproduce the pre-change schedule
(cosine decay beginning immediately after warmup); a value above the warmup
length adds a constant-LR hold before the decay.
"""

import math
from types import SimpleNamespace

import torch

from loongforge.embodied.optimizer.lr_scheduler import build_scheduler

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


def test_warmup_start_factor_rejects_zero_effective_warmup_in_validator_and_scheduler():
    import pytest
    from loongforge.embodied.train.training_args import TrainingArgs
    from loongforge.embodied.train.validators import validate

    model_cfg = SimpleNamespace(model_type="internw0_delta")
    data_cfg = SimpleNamespace()
    for warmup_iters, train_iters in ((0, 100), (5, 1)):
        args = TrainingArgs(
            lr_decay_style="linear_warmup_cosine_annealing",
            lr_warmup_iters=warmup_iters,
            train_iters=train_iters,
            lr_warmup_start_factor=0.1,
        )
        with pytest.raises(ValueError, match="effective warmup steps"):
            validate(args, model_cfg, data_cfg)
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=PEAK_LR)
        with pytest.raises(ValueError, match="effective warmup steps"):
            build_scheduler(optimizer, args)
    non_cosine = TrainingArgs(
        lr_decay_style="cosine_decay_with_warmup",
        lr_warmup_iters=10,
        train_iters=100,
        lr_warmup_start_factor=0.1,
    )
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=PEAK_LR)
    with pytest.raises(ValueError, match="linear_warmup_cosine_annealing"):
        build_scheduler(optimizer, non_cosine)
    bool_factor = TrainingArgs(
        lr_decay_style="linear_warmup_cosine_annealing",
        lr_warmup_iters=10,
        train_iters=100,
        lr_warmup_start_factor=True,
    )
    with pytest.raises(ValueError, match="linear_warmup_cosine_annealing"):
        validate(bool_factor, model_cfg, data_cfg)
    with pytest.raises(ValueError, match="linear_warmup_cosine_annealing"):
        build_scheduler(optimizer, bool_factor)
    # lambda_linear must not require train_iters / lr_decay_iters when start_factor is None.
    lambda_args = SimpleNamespace(
        lr_decay_style="lambda_linear",
        lr_warmup_iters=10,
        lambda_f_min=0.1,
        lambda_f_max=1.0,
        lambda_f_start=0.01,
        lambda_cycle_length=100,
    )
    assert build_scheduler(optimizer, lambda_args) is not None
    bad_str = SimpleNamespace(**vars(lambda_args), lr_warmup_start_factor="0.5")
    with pytest.raises(ValueError, match="linear_warmup_cosine_annealing"):
        build_scheduler(optimizer, bad_str)
