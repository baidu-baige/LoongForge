# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Per-module LR groups + scheduler factory."""

import logging
import numbers
import math
from collections.abc import Iterable
from typing import TYPE_CHECKING, Dict, List, Protocol, runtime_checkable

if TYPE_CHECKING:
    from loongforge.embodied.train.training_args import TrainingArgs

import torch.nn as nn

from loongforge.embodied.distributed.utils import is_rank_zero, unwrap_model
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LinearLR, SequentialLR
from loongforge.embodied.optimizer.custom_lr_scheduler import LambdaLinearScheduler
from transformers import get_scheduler

logger = logging.getLogger(__name__)


_NORM_CLASSES = (
    nn.LayerNorm,
    nn.GroupNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
    nn.LocalResponseNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
)


def _iter_no_weight_decay_names(module: nn.Module) -> Iterable[str]:
    hook = getattr(module, "no_weight_decay", None)
    if hook is None or not callable(hook):
        return ()
    names = hook()
    if names is None:
        return ()
    if isinstance(names, str):
        return (names,)
    return names


def _module_is_norm(module: nn.Module) -> bool:
    if isinstance(module, _NORM_CLASSES):
        return True
    return "norm" in module.__class__.__name__.lower()


def _bias_norm_no_weight_decay(model: nn.Module):
    """Return a generic bias/norm no-decay predicate."""
    norm_param_ids: set[int] = set()
    explicit_param_names: set[str] = set()
    for module_name, module in model.named_modules():
        if _module_is_norm(module):
            for param in module.parameters(recurse=False):
                norm_param_ids.add(id(param))
        for name in _iter_no_weight_decay_names(module):
            name = str(name).strip()
            if not name:
                continue
            if module_name and not name.startswith(f"{module_name}."):
                name = f"{module_name}.{name}"
            explicit_param_names.add(name)

    def no_decay(name: str, param) -> bool:
        return (
            name == "bias"
            or name.endswith(".bias")
            or id(param) in norm_param_ids
            or name in explicit_param_names
        )

    logger.info(
        "Bias/norm weight-decay grouping enabled: "
        "norm_param_tensors=%d explicit_param_names=%d",
        len(norm_param_ids),
        len(explicit_param_names),
    )
    return no_decay


def _weight_decay_grouping_predicate(model: nn.Module, training_args):
    grouping = training_args.weight_decay_grouping
    if grouping in (None, "", "all"):
        return None
    if grouping == "bias_norm":
        return _bias_norm_no_weight_decay(model)
    raise ValueError(
        f"Unknown weight decay grouping '{grouping}'. Supported values: all, bias_norm."
    )


def _append_param_group(
    groups: List[Dict],
    named_params: list[tuple[str, nn.Parameter]],
    *,
    lr: float,
    name: str,
    no_decay,
    weight_decay: float,
) -> None:
    if not named_params:
        return
    if no_decay is None:
        groups.append(
            {"params": [param for _, param in named_params], "lr": lr, "name": name}
        )
        return

    decay_params = []
    no_decay_params = []
    for param_name, param in named_params:
        if no_decay(param_name, param):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    if decay_params:
        groups.append(
            {
                "params": decay_params,
                "lr": lr,
                "weight_decay": weight_decay,
                "name": f"{name}.decay",
            }
        )
    if no_decay_params:
        groups.append(
            {
                "params": no_decay_params,
                "lr": lr,
                "weight_decay": 0.0,
                "name": f"{name}.no_decay",
            }
        )


def _log_model_lr(model: nn.Module, max_depth: int = 3, groups: List[Dict] = None) -> None:
    """Log named submodules with trainable parameter counts, and optionally their LR assignment.

    When ``groups`` is provided, each module row also shows the lr value assigned to
    its parameters (aggregated from the first param found in that module).
    Only logs on rank 0 (or when distributed is not initialized).
    """

    if not is_rank_zero():
        return

    # Build param_id → lr mapping when groups are available
    param_to_lr: dict = {}
    if groups is not None:
        for group in groups:
            for p in group.get("params", []):
                param_to_lr[id(p)] = group["lr"]

    if groups is not None:
        title = "[LR Groups] Model modules with LR assignment:"
    else:
        title = (
            "[LR Groups] Model modules"
            " (use paths below with --lr-group to set per-module LR):"
        )
    lines = [title]
    for name, module in model.named_modules():
        if not name:
            continue
        depth = name.count(".")
        if depth >= max_depth:
            continue
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        if trainable == 0:
            continue
        indent = "  " + "  " * depth
        if trainable >= 1_000_000:
            param_str = f"{trainable / 1e6:.1f}M"
        elif trainable >= 1_000:
            param_str = f"{trainable / 1e3:.1f}K"
        else:
            param_str = str(trainable)

        if groups is not None:
            lrs = {param_to_lr[id(p)] for p in module.parameters() if p.requires_grad and id(p) in param_to_lr}
            if not lrs:
                lr_str = "  lr=frozen"
            elif len(lrs) == 1:
                lr_str = f"  lr={lrs.pop():.2e}"
            else:
                lr_str = "  lr=mixed(" + ", ".join(f"{v:.2e}" for v in sorted(lrs)) + ")"
        else:
            lr_str = ""

        lines.append(f"{indent}{name:<60s}  ({param_str} trainable params){lr_str}")
    logger.info("\n".join(lines))


def _parse_lr_group(lr_group_str: str) -> list[tuple[str, float]]:
    """Parse 'path1=lr1,path2=lr2' into an ordered [(path, lr)] list."""
    result = []
    for item in lr_group_str.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"Invalid --lr-group entry '{item}': expected 'module.path=lr'"
            )
        path, lr_str = item.rsplit("=", 1)
        result.append((path.strip(), float(lr_str.strip())))
    return result


def build_param_groups(model: nn.Module, training_args) -> List[Dict]:
    """Build optimizer param groups with per-module LR from CLI training_args.

    LR assignment priority (highest to lowest):
      1. ``--lr-group``  — comma-separated ``module.path=lr`` pairs.
         Entries are processed in order; earlier entries consume parameters
         first, so more specific (deeper) paths should be listed before
         broader ancestor paths.
         Example: ``model.paligemma_with_expert.gemma_expert=1e-4,
                   model.paligemma_with_expert=1e-5``
      2. ``--lr-base``  — fallback for all remaining trainable parameters.

    Parameters are never double-counted: once a parameter is assigned to a
    group it is excluded from all subsequent groups.
    """
    raw = unwrap_model(model)
    name_by_id = {id(param): name for name, param in raw.named_parameters()}
    frozen_ids = {id(p) for p in raw.parameters() if not p.requires_grad}
    used_ids = set()
    groups = []
    no_decay = _weight_decay_grouping_predicate(raw, training_args)

    base_lr = training_args.lr_base

    _log_model_lr(raw)

    lr_mappings: list[tuple[str, float]] = []
    lr_group_str = training_args.lr_group

    if lr_group_str:
        lr_mappings = _parse_lr_group(lr_group_str)

    for path, lr_val in lr_mappings:
        module = raw
        try:
            for attr in path.split("."):
                module = getattr(module, attr)
        except AttributeError:
            continue

        parameters = module.parameters() if isinstance(module, nn.Module) else [module]
        named_params = [
            (name_by_id[id(param)], param)
            for param in parameters
            if param.requires_grad
            and id(param) not in frozen_ids
            and id(param) not in used_ids
        ]
        if named_params:
            _append_param_group(
                groups,
                named_params,
                lr=lr_val,
                name=path,
                no_decay=no_decay,
                weight_decay=training_args.weight_decay,
            )
            used_ids.update(id(param) for _, param in named_params)
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    f"LR group '{path}': lr={lr_val}, params={len(named_params)}"
                )

    # Base group: everything else
    other = [
        (name_by_id.get(id(param), f"param_{index}"), param)
        for index, param in enumerate(raw.parameters())
        if param.requires_grad
        and id(param) not in used_ids
        and id(param) not in frozen_ids
    ]
    if other:
        _append_param_group(
            groups,
            other,
            lr=base_lr,
            name="base",
            no_decay=no_decay,
            weight_decay=training_args.weight_decay,
        )

    _log_model_lr(raw, 3, groups=groups)

    return groups


@runtime_checkable
class _HasWarmupStartFactor(Protocol):
    lr_warmup_start_factor: object


def validate_lr_warmup_start_factor(
    training_args: "TrainingArgs",
    *,
    scheduler_steps: int | None = None,
) -> float | None:
    """Validate ``lr_warmup_start_factor`` when set, without requiring step fields otherwise."""
    start_factor = (
        training_args.lr_warmup_start_factor
        if isinstance(training_args, _HasWarmupStartFactor)
        else None
    )
    if start_factor is None:
        return None
    if (
        training_args.lr_decay_style != "linear_warmup_cosine_annealing"
        or isinstance(start_factor, bool)
        or not isinstance(start_factor, numbers.Real)
        or not 0 < float(start_factor) <= 1
    ):
        raise ValueError("--lr-warmup-start-factor requires linear_warmup_cosine_annealing and a value in (0, 1]")
    raw_steps = (
        scheduler_steps if scheduler_steps is not None
        else (training_args.lr_decay_iters or training_args.train_iters)
    )
    total_steps = max(int(raw_steps), 1)
    warmup_steps = min(max(int(training_args.lr_warmup_iters), 0), total_steps - 1)
    if warmup_steps <= 0:
        raise ValueError(
            "--lr-warmup-start-factor requires positive effective warmup steps "
            f"(got lr_warmup_iters={training_args.lr_warmup_iters}, scheduler_steps={total_steps})"
        )
    return float(start_factor)


def build_scheduler(optimizer, training_args):
    """Build LR scheduler from CLI training_args."""
    style = training_args.lr_decay_style
    start_factor = validate_lr_warmup_start_factor(training_args)

    if style == "lambda_linear":

        _scheduler = LambdaLinearScheduler(
            warm_up_steps=[training_args.lr_warmup_iters],
            f_min=[training_args.lambda_f_min],
            f_max=[training_args.lambda_f_max],
            f_start=[training_args.lambda_f_start],
            cycle_lengths=[training_args.lambda_cycle_length]
        )

        logger.info(
            f"LambdaLinear scheduler: f_max={training_args.lambda_f_max}, "
            f"f_min={training_args.lambda_f_min}, warmup={training_args.lr_warmup_iters}, "
            f"cycle_len={training_args.lambda_cycle_length}"
        )

        return LambdaLR(optimizer, _scheduler.schedule)

    if style == "linear_warmup_cosine_annealing":
        # Keep identical to FastWAM's Trainer._build_scheduler for LR parity.
        total_steps = max(int(training_args.lr_decay_iters or training_args.train_iters), 1)
        warmup_steps = min(max(int(training_args.lr_warmup_iters), 0), total_steps - 1)
        main_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(total_steps - warmup_steps, 1),
            eta_min=training_args.min_lr,
        )
        if warmup_steps <= 0:
            return main_scheduler
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=1.0 / warmup_steps if start_factor is None else start_factor,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )

    if style == "cosine_decay_with_warmup":
        # Warmup starts at 1/(W+1), and cosine decay progress uses the
        # absolute step min(s, T)/T rather than (s - W)/(T - W).
        peak_lr = float(optimizer.defaults["lr"])
        alpha = float(training_args.min_lr) / peak_lr
        num_warmup_steps = int(training_args.lr_warmup_iters)
        num_decay_steps = max(int(training_args.lr_decay_iters or training_args.train_iters), 1)

        def cosine_decay_with_warmup_lr_lambda(current_step: int):
            if current_step < num_warmup_steps:
                if current_step <= 0:
                    return 1 / (num_warmup_steps + 1)
                frac = 1 - current_step / num_warmup_steps
                return (1 / (num_warmup_steps + 1) - 1) * frac + 1
            step = min(current_step, num_decay_steps)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * step / num_decay_steps))
            return (1 - alpha) * cosine_decay + alpha

        return LambdaLR(optimizer, cosine_decay_with_warmup_lr_lambda)

    if style == "giga_warmup_cosine":
        # Exact GigaBrain-0.7 WarmupCosineScheduler (ported from the vendored
        # giga_train.schedulers.WarmupCosineScheduler + BaseScheduler.get_value)
        # so the shared build_scheduler reproduces giga's LR curve bit-for-bit:
        #   s == 0          : 1 / (W + 1)
        #   1 <= s <= W     : s / W                                  (linear warmup)
        #   W <  s <= D     : f + alpha*(1 - f), f = 0.5(1 + cos(pi*(s-W)/(D-W)))
        #   s >  D          : alpha                                   (floor)
        # alpha = min_lr / peak_lr is giga's ``end_value`` multiplier.
        peak_lr = float(optimizer.defaults["lr"])
        alpha = float(training_args.min_lr) / peak_lr if peak_lr > 0 else 0.0
        num_warmup_steps = int(training_args.lr_warmup_iters)
        num_decay_steps = max(int(training_args.lr_decay_iters or training_args.train_iters), 1)

        def giga_warmup_cosine_lr_lambda(current_step: int):
            if current_step == 0:
                return 1.0 / (num_warmup_steps + 1)
            if current_step <= num_warmup_steps:
                return current_step / num_warmup_steps
            if current_step <= num_decay_steps:
                frac = (current_step - num_warmup_steps) / (num_decay_steps - num_warmup_steps)
                cos = 0.5 * (1.0 + math.cos(math.pi * frac))
                return cos + alpha * (1.0 - cos)
            return alpha

        return LambdaLR(optimizer, giga_warmup_cosine_lr_lambda)

    if style in {"cosine_with_min_lr", "cosine_warmup_with_min_lr"} and training_args.custom_lr_lambda:
        peak_lr = float(optimizer.defaults["lr"])
        end_lr = float(training_args.min_lr if training_args.min_lr is not None else peak_lr * 0.1)
        num_warmup_steps = int(training_args.lr_warmup_iters)
        num_training_steps = int(training_args.lr_decay_iters or training_args.train_iters)
        decay_start_step = max(num_warmup_steps, training_args.lr_decay_start_iters)

        def lr_lambda(current_step: int):
            if current_step < num_warmup_steps:
                init_lr = peak_lr / (num_warmup_steps + 1)
                current_lr = init_lr + (peak_lr - init_lr) * current_step / num_warmup_steps
                return current_lr / peak_lr

            if current_step < decay_start_step:
                return 1.0

            decay_steps = num_training_steps - decay_start_step
            progress = min(1.0, (current_step - decay_start_step) / max(1, decay_steps))
            cos = 0.5 * (1 + math.cos(math.pi * progress))
            current_lr = end_lr + (peak_lr - end_lr) * cos
            return current_lr / peak_lr

        return LambdaLR(optimizer, lr_lambda)
    else:
        kwargs = {}
        if style in {"cosine_with_min_lr", "cosine_warmup_with_min_lr"}:
            kwargs["min_lr"] = training_args.min_lr
        elif style == "polynomial":
            kwargs["lr_end"] = training_args.lr_end
            kwargs["power"] = training_args.polynomial_power
        elif style == "cosine_with_restarts":
            kwargs["num_cycles"] = training_args.num_cycles

        num_training_steps = int(
            training_args.lr_decay_iters or training_args.train_iters
        )
        return get_scheduler(
            name=style,
            optimizer=optimizer,
            num_warmup_steps=training_args.lr_warmup_iters,
            num_training_steps=num_training_steps,
            scheduler_specific_kwargs=kwargs,
        )
