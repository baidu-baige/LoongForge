# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Language model training recipes."""

from loongforge.models import catalog
from loongforge.training import TrainingPhase
from loongforge.training.trainer_builder import register_model_trainer


@register_model_trainer(
    model_family=catalog.LanguageModelFamilies.names(),
    training_phase=TrainingPhase.PRETRAIN,
    engine=catalog.TrainingEngine.MEGATRON,
)
def pretrain_llm_trainer(train_args):
    """Select the recipe after validation of the model YAML and CLI options."""
    from loongforge.engines.megatron.utils.global_vars import get_hydra_config
    from loongforge.engines.megatron.utils.model_config import uses_core_gpt_pretrain

    if uses_core_gpt_pretrain(train_args, get_hydra_config()):
        from .core_pretrain import CoreGPTPretrainer

        return CoreGPTPretrainer(train_args)

    from .pretrain_llm import pretrain_llm_trainer as build_native_trainer

    return build_native_trainer(train_args)
