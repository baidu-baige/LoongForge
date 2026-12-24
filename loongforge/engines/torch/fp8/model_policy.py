# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Framework-owned FP8 policy for embodied models.

Model source files stay precision-agnostic: FP8 target selection, primary
weight validation, and lifecycle overrides live here instead of on model
classes. A model without an entry still trains in FP8; it uses the model's own
``default_fp8_targets()`` when present, otherwise every standard ``nn.Linear``
that passes the alignment and ``--fp8-min-dim`` filters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FP8ModelPolicy:
    """Validated FP8 settings for one model family.

    Attributes:
        model_type: ``model_type`` of the family's model config.
        class_names: Model classes (or base classes) that receive this policy.
        module_patterns: Linear subtree roots to convert. ``None`` keeps the
            model's own ``default_fp8_targets()``.
        skip_modules: Patterns excluded from ``module_patterns``.
        fp8_weight_strategies: Strategies validated with ``--fp8-param``.
        supported: ``True`` overrides a model's ``fp8_unsupported_reason``.
    """

    model_type: str
    class_names: tuple[str, ...]
    module_patterns: tuple[str, ...] | None = None
    skip_modules: tuple[str, ...] = ()
    fp8_weight_strategies: frozenset[str] = frozenset()
    supported: bool = False


FP8_MODEL_POLICIES: tuple[FP8ModelPolicy, ...] = (
    FP8ModelPolicy(
        model_type="pi05",
        class_names=("PI05Policy",),
        fp8_weight_strategies=frozenset({"ddp", "fsdp"}),
    ),
    FP8ModelPolicy(
        model_type="fastwam",
        class_names=("FastWAMPolicy",),
        fp8_weight_strategies=frozenset({"ddp"}),
    ),
    FP8ModelPolicy(
        model_type="xvla",
        class_names=("XVLAPolicy",),
        fp8_weight_strategies=frozenset({"ddp"}),
    ),
    FP8ModelPolicy(
        model_type="Gr00tN1d7",
        class_names=("GrootN1d7Policy",),
        fp8_weight_strategies=frozenset({"ddp"}),
    ),
    # Attention projections stay in BF16: their quantization noise is
    # amplified by softmax and accumulates in the residual stream.
    FP8ModelPolicy(
        model_type="lingbot_va",
        class_names=("LingBotVAEmbodiedModel",),
        module_patterns=("model.blocks.*.ffn",),
        fp8_weight_strategies=frozenset({"fsdp"}),
    ),
    FP8ModelPolicy(
        model_type="dreamzero",
        class_names=("DreamZeroPolicy",),
        module_patterns=("action_head.model.blocks.*.ffn",),
        fp8_weight_strategies=frozenset({"fsdp"}),
    ),
    # Only the trainable generation-pathway MoE FFN is converted. Eager
    # initialization materializes weights before conversion, so the model's
    # post-wrap materialization restriction does not apply.
    FP8ModelPolicy(
        model_type="cosmos3",
        class_names=("Cosmos3",),
        module_patterns=("net.language_model.model.layers.*.mlp_moe_gen",),
        fp8_weight_strategies=frozenset({"fsdp"}),
        supported=True,
    ),
)


def policy_for_model(model: nn.Module) -> FP8ModelPolicy | None:
    """Return the policy whose class name appears in the model's MRO."""
    names = {cls.__name__ for cls in type(model).__mro__}
    return next((p for p in FP8_MODEL_POLICIES if names.intersection(p.class_names)), None)


def policy_for_model_type(model_type: str | None) -> FP8ModelPolicy | None:
    """Return the policy registered for a model config's ``model_type``."""
    return next((p for p in FP8_MODEL_POLICIES if p.model_type == model_type), None)


def warn_if_fp8_weight_unvalidated(policy: FP8ModelPolicy | None, name: str, strategy: str | None) -> None:
    """Log once when primary FP8 storage runs on an unvalidated combination."""
    if policy is not None and strategy in policy.fp8_weight_strategies:
        return
    logger.warning(
        "--fp8-param has not been validated for %s with --distributed-strategy %s. "
        "Primary FP8 storage requires the model to keep converted weights in place "
        "and to access them only through Linear.forward; verify loss and checkpoint "
        "round-trips before relying on this run.",
        name,
        strategy,
    )


def auto_fp8_module_patterns(model: nn.Module) -> list[str]:
    """Select every top-level child subtree that contains a standard Linear."""
    return [
        name
        for name, child in model.named_children()
        if any(type(module) is nn.Linear for module in child.modules())
    ]
