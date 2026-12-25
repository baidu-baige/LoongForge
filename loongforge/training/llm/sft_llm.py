# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified from Megatron-LM under the BSD 3-Clause License.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""default sft trainer for generative models like GPTS"""

import torch

from functools import partial

from typing import List
from megatron.core.transformer.multi_token_prediction import get_mtp_ranks

from megatron.core import mpu
from megatron.core.enums import ModelType
from megatron.core.utils import StragglerDetector
from megatron.core.datasets.utils import get_blend_from_list
from megatron.core.rerun_state_machine import get_rerun_state_machine

from megatron.training import get_timers

from loongforge.models import catalog as constants
from loongforge.data import constants as data_constants

from loongforge.engines.megatron import (
    get_args,
    get_tokenizer,
    get_chat_template,
    print_rank_0,
)

from loongforge.data.llm.sft_dataset import SFTDataset, SFTDatasetConfig
from loongforge.data.llm.blended_hf_dataset_builder import BlendedHuggingFaceDatasetBuilder
from loongforge.data.llm.sft_data_collator import DataCollatorForSupervisedDataset

from loongforge.engines.megatron import get_model_config

from loongforge.engines.megatron.runner import MegatronTrainer
from loongforge.training import TrainingPhase
from loongforge.training.trainer_builder import register_model_trainer

from loongforge.data.utils import (
    get_batch_on_this_tp_rank,
    get_batch_on_this_cp_rank,
    get_dataset_blend_from_list,
    build_sft_cyclic_iterators,
    build_sft_data_collator,
)
from loongforge.models.foundation.llm_model_provider import llm_model_provider


stimer = StragglerDetector()


def get_batch(data_iterator):
    """Generate a batch"""
    batch = get_batch_on_this_tp_rank(
        data_iterator,
        allow_implicit_causal_mask=getattr(get_model_config(), "sft_uses_implicit_causal_mask", False),
    )

    # slice batch along sequence dimension for context parallelism
    batch = get_batch_on_this_cp_rank(batch)

    output = (
        batch["tokens"],
        batch["labels"],
        batch["loss_mask"],
        batch["position_ids"],
        batch["attention_mask"],
        batch["packed_seq_params"],
    )

    return output


# define spiky loss as a loss that's 10x the max loss observed
SPIKY_LOSS_FACTOR = 10


def _chunkpipe_uses_lf_model(train_args, is_kimi):
    lf_model_families = {
        constants.LanguageModelFamilies.QWEN3,
        constants.LanguageModelFamilies.DEEPSEEK,
        constants.LanguageModelFamilies.DEEPSEEK_V4,
    }
    return (
        is_kimi
        or train_args.use_dsa_fused
        or train_args.model_family in lf_model_families
    )


def loss_func(
    loss_mask: torch.Tensor, output_tensor: torch.Tensor, *,
    source_mean_weight=None, source_loss_weight=None, source_count=None,
):
    """Loss function.

    Args:
        loss_mask (torch.Tensor): Used to mask out some portions of the loss
        output_tensor (torch.Tensor): The tensor with the losses
        num_input_tokens (int): The number of tokens in the batch

    Returns:
        the loss scalar for this micro-batch
        the number of non-padded tokens in this microbatch
        a dict containing reporting metrics on the loss and number of tokens across the data parallel ranks
    """
    args = get_args()

    losses = output_tensor.view(-1).float()
    loss_mask = loss_mask.view(-1).float()

    # Explicitly zero masked-out positions before summing. ``sum(losses * mask)``
    # turns a non-finite masked loss into NaN via ``inf * 0``; masked tokens must
    # contribute exactly 0. This keeps the loss (and its backward gradients)
    # finite on CP ranks whose shard contains only/mostly masked tokens.
    masked_losses = torch.where(loss_mask > 0, losses, torch.zeros_like(losses)) * loss_mask
    loss = masked_losses.sum()

    # Check individual rank losses are not NaN prior to DP all-reduce.
    rerun_state_machine = get_rerun_state_machine()
    if args.check_for_nan_in_loss_and_grad:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isnan,
            message="found NaN in local forward loss calculation",
            tolerance=0.0,        # forward pass calculations are determinisic
            fatal=True,
        )
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isinf,
            message="found Inf in local forward loss calculation",
            tolerance=0.0,        # forward pass calculations are determinisic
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
            tolerance=0.0,        # forward pass calculations are determinisic
            fatal=False,
        )

    num_tokens = loss_mask.sum().clone().detach().to(torch.int)
    if source_mean_weight is not None:
        reporting = torch.stack(((masked_losses * source_mean_weight.view(-1)).sum().detach(), source_count[0]))
        weighted_loss = (masked_losses * source_loss_weight.view(-1)).sum() if source_loss_weight is not None else loss
        return weighted_loss, {"lm loss": reporting}

    reporting_loss = torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])

    # With context parallelism each CP rank only sees a shard of every sample,
    # and a contiguous-CP shard can contain zero valid tokens (all supervised
    # tokens live on the other rank). Reporting the local [S, n] pair would
    # then make engines/megatron/runner.py compute S/n = 0/0 = NaN and silently drop
    # 'lm loss' from the log line. Aggregate the reporting pair across the CP
    # group first (same as Megatron-LM's loss_func) so downstream reporting
    # always divides whole-sample sums. The backward `loss` and the returned
    # `num_tokens` stay local and are NOT touched.
    if args.context_parallel_size > 1:
        torch.distributed.all_reduce(
            reporting_loss, group=mpu.get_context_parallel_group()
        )

    loss_reduced_dict = {'lm loss': reporting_loss if not args.legacy_reporting_loss_reduction
                         else reporting_loss[0] / reporting_loss[1].clamp(min=1)}

    # calculate the number of tokens for this micro-batch
    if args.variable_seq_lengths:
        # for variable seq length, we need to calculate the number of tokens on fly
        # model output tensor shape is [B, S, H]
        num_input_tokens = output_tensor.shape[0] * output_tensor.shape[1]
        input_tokens = torch.tensor(num_input_tokens, dtype=torch.int, device=output_tensor.device)
        # sum across all dp ranks
        torch.distributed.all_reduce(input_tokens, group=mpu.get_data_parallel_group())
        loss_reduced_dict["total_inputs"] = input_tokens * args.context_parallel_size

    return loss, num_tokens, loss_reduced_dict


def forward_step(data_iterator, model, return_schedule_plan: bool = False):
    """Forward training step.

    Args:
        data_iterator : Input data iterator
        model: Megatron Model

    Returns:
        output_tensor: Output tensor
        loss_func: Loss function
        num_tokens: Number of tokens
    """
    args = get_args()
    timers = get_timers()
    if getattr(args, "enable_chunkpipe", False):
        from . import chunkpipe_sft

        if return_schedule_plan:
            raise ValueError("Packed ChunkPipe SFT does not support overlapped MoE scheduling.")
        return chunkpipe_sft.forward_step(
            data_iterator, model, loss_func=loss_func, source_weighted=not args.calculate_per_token_loss,
        )

    # Get the batch.
    timers("batch-generator", log_level=2).start()

    global stimer
    with stimer(bdata=True):
        (
            tokens,
            labels,
            loss_mask,
            position_ids,
            attention_mask,
            packed_seq_params,
        ) = get_batch(data_iterator)

    timers("batch-generator").stop()

    with stimer:
        if return_schedule_plan:
            assert args.overlap_moe_expert_parallel_comm, \
                "overlap_moe_expert_parallel_comm must be enabled to return the schedule plan"
            schedule_plan = model.build_schedule_plan(
                input_ids=tokens,
                position_ids=position_ids,
                attention_mask=attention_mask, 
                labels=labels,
                packed_seq_params=packed_seq_params,
                loss_mask=loss_mask,
            )
            return schedule_plan, partial(loss_func, loss_mask)
        else:
            output_tensor = model(
                input_ids=tokens,
                position_ids=position_ids,
                attention_mask=attention_mask,
                labels=labels,
                packed_seq_params=packed_seq_params,
                loss_mask=loss_mask,
            )
            if hasattr(output_tensor, "loss") and output_tensor.loss is not None:
                output_tensor = output_tensor.loss

    return output_tensor, partial(loss_func, loss_mask)


def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """
    Build the train test and validation datasets.

    Args:
        train_val_test_num_samples: List[int]

    Returns:
        train_iter: Iterator
        valid_iter: Iterator
        test_iter: Iterator
    """
    args = get_args()

    config = SFTDatasetConfig(
        random_seed=args.seed,
        sequence_length=args.seq_length,  # max sequence length
        enable_discard_sample=args.enable_discard_sample,
        blend=get_blend_from_list(args.data_path),
        blend_per_split=[
            get_blend_from_list(args.train_data_path),
            get_blend_from_list(args.valid_data_path),
            get_blend_from_list(args.test_data_path),
        ],
        split=args.split,
        path_to_cache=args.data_cache_path,
        tokenizer=get_tokenizer(),
        dataset=get_dataset_blend_from_list(args.sft_dataset),
        dataset_per_split=[
            get_dataset_blend_from_list(args.sft_train_dataset),
            get_dataset_blend_from_list(args.sft_valid_dataset),
            get_dataset_blend_from_list(args.sft_test_dataset),
        ],
        dataset_config_file=args.sft_dataset_config,
        streaming=args.sft_data_streaming,
        streaming_buffer_size=args.streaming_buffer_size,
        mix_strategy=args.sft_data_mix_strategy,
        chat_template=get_chat_template(),
        num_preprocess_workers=args.sft_num_preprocess_workers,
        train_on_prompt=args.train_on_prompt,
        ignore_index=data_constants.IGNORE_INDEX,
        eod_mask_loss=args.eod_mask_loss,
        history_mask_loss=args.history_mask_loss,
        is_tokenized=args.is_tokenized_data,
        packing=args.packing_sft_data,
        sort_batch=args.sft_sort_batch,
        packing_buffer_size=args.packing_buffer_size,
        context_parallel_size=args.context_parallel_size,
        enable_chunkpipe=args.enable_chunkpipe and getattr(args, "sft_chunkpipe_mode", False),
        chunksize=getattr(args, "chunksize", None),
        mtp_num_layers=args.mtp_num_layers or 0,
    )

    print_rank_0(
        f"> building sft train, validation, and test datasets for {args.model_name} ..."
    )

    train_ds, valid_ds, test_ds = BlendedHuggingFaceDatasetBuilder(
        cls=SFTDataset,
        sizes=train_val_test_num_samples,  # NOTE: not use now!
        # Every ChunkPipe PP stage needs packed boundaries for its own attention.
        # TP peers get the same metadata from their owning stage's data rank.
        is_built_on_rank=lambda: mpu.get_tensor_model_parallel_rank() == 0,
        config=config,
    ).build()

    # will use external dataloader type for sft
    data_collator = build_sft_data_collator(DataCollatorForSupervisedDataset)
    train_iter, valid_iter, test_iter = build_sft_cyclic_iterators(
        train_ds, valid_ds, test_ds, data_collator
    )
    if getattr(args, "enable_chunkpipe", False):
        from .chunkpipe_sft import prepare_sft_iterator

        train_iter = prepare_sft_iterator(train_iter, args=args, train=True)
        valid_iter = prepare_sft_iterator(valid_iter, args=args, train=False)
        test_iter = prepare_sft_iterator(test_iter, args=args, train=False)
    print_rank_0(f"> finished creating {args.model_name} sft datasets ...")

    return train_iter, valid_iter, test_iter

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

@register_model_trainer(
    model_family=constants.LanguageModelFamilies.names(),
    training_phase=TrainingPhase.SFT,
    engine=constants.TrainingEngine.MEGATRON,
)
def sft_llm_trainer(train_args):
    """build trainer"""
    model_provider = llm_model_provider
    if getattr(train_args, "enable_chunkpipe", False):
        from .chunkpipe_sft import model_provider as chunkpipe_model_provider

        is_kimi = train_args.model_family == constants.LanguageModelFamilies.KIMI_K3_LLM
        if (
            train_args.micro_batch_size != 1
            or train_args.context_parallel_size != 1
            or getattr(train_args, "eval_micro_batch_size", None) not in (None, 1)
        ):
            raise ValueError("ChunkPipe SFT requires MBS1 and CP1 for training and evaluation.")
        if train_args.overlap_moe_expert_parallel_comm:
            raise ValueError("ChunkPipe SFT does not support overlapped MoE scheduling.")
        if getattr(train_args, "chunkpipe_enable_synthesis", False) and train_args.virtual_pipeline_model_parallel_size:
            raise ValueError("ChunkPipe SFT with different attention and expert DP sizes requires non-interleaved PP.")
        if train_args.legacy_reporting_loss_reduction or train_args.dataloader_save is not None:
            raise ValueError("Packed ChunkPipe SFT requires current loss reporting and iteration-level data resume.")
        if train_args.sft_chunkpipe_mode:
            if (
                train_args.chunksize is None or train_args.sft_data_streaming
                or getattr(train_args, "rampup_batch_size", None)
                or getattr(train_args, "step_batch_size_schedule", None)
            ):
                raise ValueError("Pre-split SFT requires --chunksize and a fixed global batch over mappable data.")
        # LF model classes own their layer specs and checkpoint key compatibility.
        # Generic families can use the MCore builder without losing custom behavior.
        if not _chunkpipe_uses_lf_model(train_args, is_kimi):
            model_provider = chunkpipe_model_provider
    trainer = MegatronTrainer(
        train_args=train_args,
        train_valid_test_dataset_provider=train_valid_test_datasets_provider,
        model_provider=model_provider,
        model_type=ModelType.encoder_or_decoder,
        forward_step_func=forward_step,
        get_embedding_ranks=get_embedding_ranks,
    )

    return trainer
