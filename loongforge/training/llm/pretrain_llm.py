# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified from Megatron-LM under the BSD 3-Clause License.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""default pretrain for generative models like GPTS"""

import torch

from functools import partial

from megatron.training import get_timers
from typing import List
from megatron.core.enums import ModelType
from megatron.core.utils import StragglerDetector

from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.transformer.multi_token_prediction import get_mtp_ranks
from megatron.core.utils import get_attr_wrapped_model
from megatron.training.argument_utils import gpt_data_config_from_args
from megatron.training.datasets.providers import build_gpt_datasets
from pretrain_gpt import BATCH_KEYS, forward_step as core_forward_step, get_batch as get_core_batch

from loongforge.engines.megatron import get_args

from loongforge.engines.megatron.runner import MegatronTrainer
from loongforge.models.catalog import LanguageModelFamilies
from loongforge.models.foundation.llm_model_provider import llm_model_provider

from loongforge.engines.megatron.utils.global_vars import get_model_config


stimer = StragglerDetector()


# define spiky loss as a loss that's 10x the max loss observed
SPIKY_LOSS_FACTOR = 10


def loss_func(loss_mask: torch.Tensor, output_tensor: torch.Tensor, *, model=None):
    """Loss function.

    Args:
        loss_mask (torch.Tensor): Used to mask out some portions of the loss
        output_tensor (torch.Tensor): The tensor with the losses

    Returns:
        the loss scalar for this micro-batch
        the number of non-padded tokens in this microbatch
        a dict containing reporting metrics on the loss and number of tokens across
            the data parallel ranks
    """
    args = get_args()

    losses = output_tensor.view(-1).float()
    loss_mask = loss_mask.view(-1).float()
    loss = torch.sum(losses * loss_mask)

    # Check individual rank losses are not NaN prior to DP all-reduce.
    rerun_state_machine = get_rerun_state_machine()
    if args.check_for_nan_in_loss_and_grad:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isnan,
            message="found NaN in local forward loss calculation",
            tolerance=0.0,  # forward pass calculations are determinisic
            fatal=True,
        )
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isinf,
            message="found Inf in local forward loss calculation",
            tolerance=0.0,  # forward pass calculations are determinisic
            fatal=True,
        )
    # Check for spiky loss
    if args.check_for_spiky_loss:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=partial(
                rerun_state_machine.is_unexpectedly_large,
                threshold=SPIKY_LOSS_FACTOR,
                context="loss",
            ),
            message="Spiky loss",
            tolerance=0.0,  # forward pass calculations are determinisic
            fatal=False,
        )

    num_tokens = loss_mask.sum().clone().detach().to(torch.int)
    reporting_loss = torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])

    return (loss, num_tokens, {'lm loss': reporting_loss})


def forward_step(data_iterator, model, return_schedule_plan: bool = False):
    """Forward training step.

    Args:
        data_iterator : Input data iterator
        model: Megatron Model
    """
    args = get_args()
    if getattr(args, "enable_chunkpipe", False):
        return core_forward_step(data_iterator, model, return_schedule_plan, loss_func=loss_func)
    timers = get_timers()

    # Get the batch.
    timers("batch-generator", log_level=2).start()

    global stimer
    with stimer(bdata=True):
        vp_stage = get_attr_wrapped_model(model, "vp_stage")
        batch = dict(zip(BATCH_KEYS, get_core_batch(
            data_iterator,
            vp_stage,
            pg_collection=get_attr_wrapped_model(model, "pg_collection"),
        )))
        tokens = batch['tokens']
        labels = batch['labels']
        loss_mask = batch['loss_mask']
        attention_mask = batch['attention_mask']
        position_ids = batch['position_ids']

    timers("batch-generator").stop()

    with stimer:
        if return_schedule_plan:
            assert args.overlap_moe_expert_parallel_comm, \
                "overlap_moe_expert_parallel_comm must be enabled to return the schedule plan"
            schedule_plan = model.build_schedule_plan(
                tokens, position_ids, attention_mask, labels=labels, loss_mask=loss_mask
            )
            return schedule_plan, partial(loss_func, loss_mask)
        else:
            output_tensor = model(
                tokens, position_ids, attention_mask, labels=labels, loss_mask=loss_mask,
            )
            if hasattr(output_tensor, "loss") and output_tensor.loss is not None:
                output_tensor = output_tensor.loss

    return output_tensor, partial(loss_func, loss_mask)


def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """Build the GPT datasets from the run's data configuration."""
    return build_gpt_datasets(train_val_test_num_samples, vp_stage)


train_valid_test_datasets_provider.build_data_config = gpt_data_config_from_args


def get_embedding_ranks(pp_ranks: List[int]):
    """Get the embedding ranks."""
    embedding_ranks = [pp_ranks[0]]
    if len(pp_ranks) > 1:
        args = get_args()
        if not args.untie_embeddings_and_output_weights:
            embedding_ranks.append(pp_ranks[-1])
        mtp_ranks = get_mtp_ranks(pp_ranks, config=get_model_config())
        embedding_ranks.extend(mtp_ranks)
    embedding_ranks = list(set(embedding_ranks))
    embedding_ranks = sorted(embedding_ranks)
    return embedding_ranks

def pretrain_llm_trainer(train_args):
    """build trainer"""
    if getattr(train_args, "enable_chunkpipe", False):
        if train_args.model_family not in (LanguageModelFamilies.DEEPSEEK, LanguageModelFamilies.KIMI_K3_LLM):
            raise ValueError("ChunkPipe pretraining requires dense Qwen3, DeepSeek, or Kimi K3.")
        if train_args.use_dsa_fused and (
            train_args.context_parallel_size != 1
            or train_args.micro_batch_size != 1
            or getattr(train_args, "reset_attention_mask", False)
            or getattr(train_args, "reset_position_ids", False)
            or getattr(train_args, "dataloader_inter_document_masking", False)
        ):
            raise ValueError("Fused DSA ChunkPipe pretraining requires unpacked causal data with MBS1 and CP1.")
    trainer = MegatronTrainer(
        train_args=train_args,
        train_valid_test_dataset_provider=train_valid_test_datasets_provider,
        model_provider=llm_model_provider,
        model_type=ModelType.encoder_or_decoder,
        forward_step_func=forward_step,
        get_embedding_ranks=get_embedding_ranks,
    )

    return trainer
