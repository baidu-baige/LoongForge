# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified from Megatron-LM under the BSD 3-Clause License.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""default pretrain for generative models like GPTS"""

import torch

from functools import partial

from megatron.training import get_timers
from typing import List, Optional
from megatron.core.enums import ModelType

from megatron.core.datasets.blended_megatron_dataset_builder import (
    BlendedMegatronDatasetBuilder,
)
from megatron.core.datasets.utils import get_blend_from_list
from megatron.core.datasets.gpt_dataset import (
    GPTDatasetConfig,
    MockGPTDataset,
    GPTDataset,
)
from megatron.core.rerun_state_machine import ChunkDataIterator, get_rerun_state_machine

from megatron.training.utils import (
    is_first_or_last_pipeline_stage,
)
from megatron.core.utils import (
    StragglerDetector,
    apply_chunkpipe_runtime_metadata,
    flatten_batch_for_packed_sequences,
    get_attr_wrapped_model,
    get_batch_on_this_cp_rank,
    get_batch_on_this_tp_rank,
)
from megatron.core import mpu, parallel_state
from megatron.core.transformer.multi_token_prediction import get_mtp_ranks, mtp_on_this_rank

from loongforge.models import catalog as constants
from loongforge.engines.megatron import get_args, get_tokenizer, print_rank_0
from loongforge.training import TrainingPhase


from loongforge.engines.megatron.runner import MegatronTrainer
from loongforge.engines.megatron.mcore_runtime import pretrain_with_mcore
from loongforge.training.trainer_builder import register_model_trainer
from loongforge.models.foundation.llm_model_provider import llm_model_provider
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.training.training import update_seqlen_stats_from_cu_seqlens

from loongforge.engines.megatron.utils.global_vars import get_model_config

stimer = StragglerDetector()

_MTP_KEYS = ("tokens", "labels", "loss_mask", "position_ids")
_BATCH_KEYS = _MTP_KEYS + (
    "attention_mask", "cu_seqlens", "cu_seqlens_padded", "max_seqlen",
    "local_cp_size", "hybrid_cp_group",
)


def _broadcast_batch(batch, args, mtp, *, vp_stage=None, lookahead=False):
    """Only current batches carry packed metadata. MTP lookahead always sends four fields."""
    variable = args.enable_chunkpipe and getattr(args, "chunkpipe_variable_chunk", False)
    fixed_chunk = args.enable_chunkpipe and not variable
    stage = dict(ignore_virtual=vp_stage is None, vp_stage=vp_stage)
    return get_batch_on_this_tp_rank(
        batch,
        has_cu_seqlens=not lookahead and args.dataloader_inter_document_masking,
        is_hybrid_cp=not lookahead and args.hybrid_context_parallel,
        create_attention_mask_in_dataloader=not lookahead and args.create_attention_mask_in_dataloader,
        broadcast_src_rank=mpu.get_tensor_model_parallel_src_rank(),
        broadcast_group=mpu.get_tensor_model_parallel_group(),
        cp_size=args.context_parallel_size,
        tp_rank=mpu.get_tensor_model_parallel_rank(),
        micro_batch_size=args.micro_batch_size,
        seq_length=args.chunksize if fixed_chunk else args.seq_length,
        mtp_on_this_rank=mtp,
        pipeline_model_parallel_size=args.pipeline_model_parallel_size,
        is_pipeline_first_stage=mpu.is_pipeline_first_stage(**stage),
        is_pipeline_last_stage=mpu.is_pipeline_last_stage(**stage),
        chunkpipe_variable_seq_lengths=variable,
        chunkpipe_runtime_metadata=(
            not lookahead and args.enable_chunkpipe and getattr(args, "sft_chunkpipe_mode", False)
        ),
    )


def get_next_batch_on_this_tp_rank(data_iterator):
    """Look ahead on TP0 only, including a synchronized end-of-group sentinel."""
    data = None
    if mpu.get_tensor_model_parallel_rank() == 0 and isinstance(data_iterator, ChunkDataIterator):
        data = data_iterator.get_next_chunk()
    present = torch.tensor(int(data is not None), dtype=torch.int32, device="cuda")
    torch.distributed.broadcast(
        present, mpu.get_tensor_model_parallel_src_rank(), group=mpu.get_tensor_model_parallel_group()
    )
    if not present.item():
        return None

    batch = {} if data is None else {k: data[k].cuda(non_blocking=True) for k in _MTP_KEYS}
    batch = _broadcast_batch(batch, get_args(), mtp=True, lookahead=True)
    result = {k: batch[k] for k in _MTP_KEYS}
    result["attention_mask"] = torch.tensor(1, dtype=torch.int32, device="cuda")
    return result


def _mtp_on_this_rank(config, vp_stage=None):
    """Return whether MTP is built on this rank using the 0.20 explicit config API."""
    return mtp_on_this_rank(
        layout=config.pipeline_model_parallel_layout,
        mtp_num_layers=config.mtp_num_layers,
        ignore_virtual=False,
        vp_stage=vp_stage,
    )


def get_batch(data_iterator, vp_stage: Optional[int] = None):
    """Generate a batch."""
    args = get_args()
    config = get_model_config()
    has_cu_seqlens = getattr(args, "dataloader_inter_document_masking", False)
    mtp_on_rank = _mtp_on_this_rank(config, vp_stage)

    middle = not is_first_or_last_pipeline_stage(vp_stage) and not mtp_on_rank
    if middle and not has_cu_seqlens:
        return [None] * len(_BATCH_KEYS)

    batch = {}
    if mpu.get_tensor_model_parallel_rank() == 0:
        batch = next(data_iterator)
        for key in _BATCH_KEYS:
            value = batch.get(key)
            batch[key] = value.cuda(non_blocking=True) if value is not None else None

    # Broadcast before flattening. Every TP rank needs the original per-sample offsets.
    batch = _broadcast_batch(batch, args, mtp_on_rank, vp_stage=vp_stage)
    apply_chunkpipe_runtime_metadata(config, batch)
    batch = flatten_batch_for_packed_sequences(batch)
    if middle:
        keep = ("cu_seqlens", "cu_seqlens_padded", "max_seqlen")
        return [batch.get(key) if key in keep else None for key in _BATCH_KEYS]

    if args.context_parallel_size > 1:
        batch = get_batch_on_this_cp_rank(
            batch,
            is_hybrid_cp=args.hybrid_context_parallel,
            cp_group=parallel_state.get_context_parallel_group(),
            hybrid_cp_group_func=parallel_state.get_hybrid_data_context_parallel_groups,
            use_per_sequence_balancing=has_cu_seqlens and args.training_phase != "sft",
        )

    return [batch[key] for key in _BATCH_KEYS]


# define spiky loss as a loss that's 10x the max loss observed
SPIKY_LOSS_FACTOR = 10


def loss_func(loss_mask: torch.Tensor, output_tensor: torch.Tensor):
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
    timers = get_timers()

    # Get the batch.
    timers("batch-generator", log_level=2).start()

    global stimer
    with stimer(bdata=True):
        vp_stage = get_attr_wrapped_model(model, "vp_stage")
        (
            tokens,
            labels,
            loss_mask,
            position_ids,
            attention_mask,
            cu_seqlens,
            cu_seqlens_padded,
            max_seqlen,
            local_cp_size,
            hybrid_cp_group,
        ) = get_batch(data_iterator, vp_stage)

    packed_seq_params = None
    if cu_seqlens is not None:
        cu_seqlens = cu_seqlens.squeeze(0)
        if cu_seqlens_padded is not None:
            cu_seqlens_padded = cu_seqlens_padded.squeeze(0)
        update_seqlen_stats_from_cu_seqlens(cu_seqlens)
        cu_seqlens_for_params = (
            cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens
        )
        packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens_for_params,
            cu_seqlens_kv=cu_seqlens_for_params,
            cu_seqlens_q_padded=cu_seqlens_padded,
            cu_seqlens_kv_padded=cu_seqlens_padded,
            max_seqlen_q=int(max_seqlen.item()),
            max_seqlen_kv=int(max_seqlen.item()),
            local_cp_size=(
                int(local_cp_size.item()) if local_cp_size is not None else None
            ),
            cp_group=hybrid_cp_group,
            tokens_per_sample=args.seq_length,
        )

    timers("batch-generator").stop()

    next_batch = None
    if args.enable_chunkpipe and args.mtp_num_layers and _mtp_on_this_rank(get_model_config(), vp_stage):
        next_batch = get_next_batch_on_this_tp_rank(data_iterator)

    extra_block_kwargs = None
    if next_batch is not None:
        extra_block_kwargs = {'next_batch': next_batch}

    with stimer:
        if return_schedule_plan:
            assert args.overlap_moe_expert_parallel_comm, \
                "overlap_moe_expert_parallel_comm must be enabled to return the schedule plan"
            schedule_plan = model.build_schedule_plan(
                tokens,
                position_ids,
                attention_mask,
                labels=labels,
                loss_mask=loss_mask,
                packed_seq_params=packed_seq_params,
            )
            return schedule_plan, partial(loss_func, loss_mask)
        else:
            output_tensor = model(
                tokens, position_ids, attention_mask, labels=labels, loss_mask=loss_mask,
                extra_block_kwargs=extra_block_kwargs,
                packed_seq_params=packed_seq_params,
            )
            if hasattr(output_tensor, "loss") and output_tensor.loss is not None:
                output_tensor = output_tensor.loss

    return output_tensor, partial(loss_func, loss_mask)


def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """Build the train test and validation datasets.

    For GPT-like models, if there are no special requirements, we should directly reuse the Megatron GPTDataset.
    """
    args = get_args()
    tokenizer = get_tokenizer()

    def _is_dataset_built_on_rank(vp_stage=None):
        return (
            is_first_or_last_pipeline_stage(vp_stage)
            or args.dataloader_inter_document_masking
            or _mtp_on_this_rank(get_model_config(), vp_stage)
        ) and parallel_state.get_tensor_model_parallel_rank() == 0

    config = GPTDatasetConfig(
        random_seed=args.seed,
        sequence_length=args.seq_length,
        blend=get_blend_from_list(args.data_path),
        blend_per_split=[
            get_blend_from_list(args.train_data_path),
            get_blend_from_list(args.valid_data_path),
            get_blend_from_list(args.test_data_path),
        ],
        split=args.split,
        num_dataset_builder_threads=args.num_dataset_builder_threads,
        path_to_cache=args.data_cache_path,
        mmap_bin_files=args.mmap_bin_files,
        tokenizer=tokenizer,
        reset_position_ids=args.reset_position_ids,
        reset_attention_mask=args.reset_attention_mask,
        eod_mask_loss=args.eod_mask_loss,
        create_attention_mask=args.create_attention_mask_in_dataloader,
        context_parallel_size=args.context_parallel_size,
        data_parallel_size=args.data_parallel_size,
        sequence_parallel_size=args.tensor_model_parallel_size * args.sequence_parallel,
        hybrid_context_parallel=args.hybrid_context_parallel,
        inter_document_masking=args.dataloader_inter_document_masking,
    )

    print_rank_0(
        f"> building train, validation, and test datasets for {args.model_name} ..."
    )
    
    train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
        GPTDataset if not args.mock_data else MockGPTDataset,
        train_val_test_num_samples,
        partial(_is_dataset_built_on_rank, vp_stage=vp_stage),
        config,
    ).build()

    print_rank_0(f"> finished creating {args.model_name} datasets ...")

    return train_ds, valid_ds, test_ds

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
    training_phase=TrainingPhase.PRETRAIN,
    engine=constants.TrainingEngine.MEGATRON,
)
def pretrain_llm_trainer(train_args):
    """build trainer"""
    trainer = MegatronTrainer(
        train_args=train_args,
        train_valid_test_dataset_provider=train_valid_test_datasets_provider,
        model_provider=llm_model_provider,
        model_type=ModelType.encoder_or_decoder,
        forward_step_func=forward_step,
        get_embedding_ranks=get_embedding_ranks,
        pretrain_func=partial(pretrain_with_mcore, allow_chunkpipe=True),
    )

    return trainer
