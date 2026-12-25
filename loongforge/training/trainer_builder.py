# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Trainer registration and lookup for every engine."""

import logging
from collections.abc import Callable

from loongforge.models.catalog import DiffusionModelFamilies, LanguageModelFamilies, TrainingEngine, VisionLanguageModelFamilies
from loongforge.training import TrainingPhase

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def _megatron():
    """Parse Megatron arguments and load the built-in Megatron recipes."""
    logging.basicConfig(level=logging.WARNING)
    from loongforge.engines.megatron.parser import parse_train_args
    args = parse_train_args()
    family, phase = args.model_family, args.training_phase
    if family in LanguageModelFamilies.names():
        from loongforge.training import llm  # noqa: F401 - registers the LLM pretrain recipe

        if phase == TrainingPhase.SFT:
            from loongforge.training.llm import sft_llm  # noqa: F401
    elif family in VisionLanguageModelFamilies.names():
        if family == VisionLanguageModelFamilies.DEEPSEEK_V41:
            from loongforge.training.vlm import pretrain_deepseek_v41  # noqa: F401
        elif phase == TrainingPhase.PRETRAIN:
            from loongforge.training.vlm import pretrain_vlm  # noqa: F401
        else:
            from loongforge.training.vlm import sft_vlm  # noqa: F401 - load the default first

            if family == VisionLanguageModelFamilies.INTERN_VL:
                from loongforge.training.vlm import sft_internvl  # noqa: F401
            elif family == VisionLanguageModelFamilies.ERNIE4_5_VL:
                from loongforge.training.vlm import sft_ernie  # noqa: F401
    elif family == DiffusionModelFamilies.QWEN_IMAGE:
        from loongforge.training.diffusion import pretrain_qwen_image  # noqa: F401
    elif family in DiffusionModelFamilies.names():
        from loongforge.training.diffusion import pretrain_wan  # noqa: F401
    return family, phase, (args,)


def _torch():
    """Parse Torch arguments, then load the built-in trainers."""
    from loongforge.training.torch_args import parse_train_args

    training_args, model_cfg, data_cfg = parse_train_args()

    # Shared trainer first: model-specific trainers override it for their family.
    from loongforge.training.embodied import sft  # noqa: F401
    from loongforge.training.embodied.custom import (  # noqa: F401
        gr00t_n1_6,
        gr00t_n1_7,
        lingbot_va,
        lingbot_vla_v2,
        vlda,
    )

    return model_cfg.model_type, training_args.training_phase, (training_args, model_cfg, data_cfg)


# Each engine parses its own arguments, loads its recipes, and returns the lookup key.
ENGINES = {TrainingEngine.MEGATRON: _megatron, TrainingEngine.TORCH: _torch}
# Trainers selected by engine, model family, and training phase.
TRAINERS_BY_ENGINE = {engine: {} for engine in ENGINES}


def register_model_trainer(
    model_family: str | list[str],
    training_phase: str,
    training_func: Callable | None = None,
    override: bool = False,
    *,
    engine: str,
) -> Callable[[Callable], Callable] | None:
    """Register a model recipe or Trainer for the given engine and phase.

    Args:
        model_family: one or more case-insensitive YAML model_type families.
        training_phase: one of ``pretrain`` or ``sft``, as accepted by both engines' ``--training-phase``.
        training_func: recipe or Trainer to register. Omit to use as a decorator.
        override: Whether to overwrite existing training functions for the same model/phase.
                  Default: False (no overwrite).
        engine: key of ``ENGINES``.
    """
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine '{engine}'. Available: {sorted(ENGINES)}")
    families = model_family if isinstance(model_family, list) else [model_family]
    if not families or any(not family.strip() for family in families):
        raise ValueError("model_family must contain one or more non-empty families.")

    def _register_function(recipe: Callable) -> Callable:
        engine_trainers = TRAINERS_BY_ENGINE[engine]
        for family in families:
            family = family.lower()
            family_trainers = engine_trainers.setdefault(family, {})
            if training_phase in family_trainers:
                if not override:
                    continue
                logger.info(
                    f"Overriding existing trainer ({engine}, {family} family, {training_phase} phase)"
                )
            family_trainers[training_phase] = recipe
        return recipe

    if training_func is not None:
        _register_function(training_func)
        return None
    return _register_function


def build_model_trainer(engine):
    """Build the trainer registered for this run's engine, family, and phase."""
    raw_family, phase, configs = ENGINES[engine]()
    family = raw_family.lower()
    trainers = TRAINERS_BY_ENGINE[engine]
    if family not in trainers:
        raise ValueError(f"Not found trainer for family: {raw_family}")
    if phase not in trainers[family]:
        raise ValueError(f"Loongforge not support {phase} phase for family {raw_family}")
    return trainers[family][phase](*configs)
