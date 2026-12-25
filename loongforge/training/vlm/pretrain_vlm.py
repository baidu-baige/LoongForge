# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified from Megatron-LM under the BSD 3-Clause License.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""Pretrain traniner for omni models"""

import os
import torch
from functools import partial
import copy

from megatron.training.global_vars import get_train_state
from megatron.training import get_timers

from typing import List
from megatron.core.transformer.multi_token_prediction import get_mtp_ranks

from megatron.core import mpu, tensor_parallel
from megatron.core.enums import ModelType
from megatron.core.optimizer.clip_grads import set_legacy_scalar_grad_norm
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import StragglerDetector, get_attr_wrapped_model
from megatron.core import parallel_state


from transformers import DataCollatorForSeq2Seq

from loongforge.models import catalog as constants
from loongforge.engines.megatron import get_args, get_model_config

from loongforge.engines.megatron.runner import MegatronTrainer, dump_model_input_example_once
from loongforge.training import TrainingPhase
from loongforge.training.trainer_builder import register_model_trainer
from loongforge.data.utils import (
    build_sft_data_collator,
    build_sft_cyclic_iterators,
)
from loongforge.data.vlm.dataloader_provider import (
    get_train_dataset,
    get_val_dataset,
    get_train_loader,
    VLMPretrainCollator,
)
from loongforge.data.vlm import build_task_encoder
from datasets import load_from_disk


from loongforge.models.omni_models.omni_model_provider import (
    omni_model_provider,
)
from loongforge.models.omni_models.utils import get_batch_on_this_cp_rank
from loongforge.engines.megatron.get_loss_func import default_loss_func
from loongforge.training.vlm.packed_loss import PackedDocumentLossIterator, packed_document_loss
from loongforge.engines.megatron.initialize import (
    change_parallel_state,
    get_encoder_dp_size,
    is_mock_microbatch,
)

stimer = StragglerDetector()


def _batch_has_non_dummy_value(data, key):
    """True iff `data[key]` carries non-dummy content."""
    v = data.get(key) if data is not None else None
    if torch.is_tensor(v):
        return v.numel() > 1
    if isinstance(v, (list, tuple)):
        return bool(v)
    return v is not None


def get_batch_on_this_tp_rank(data_iterator, tp_group: torch.distributed.ProcessGroup):
    """Get the current micro-batch on this rank."""
    if data_iterator is not None and tp_group.rank() == 0:
        data = next(data_iterator)
        # Check if iterator is exhausted (data is None)
        if data is None:
            raise StopIteration("Data iterator exhausted. Check if eval_iters exceeds validation dataset size.")
    else:
        data = None

    broadcast_data = partial(tensor_parallel.broadcast_data, tp_group=tp_group)
    tokens = broadcast_data(["tokens"], data, torch.int64)["tokens"]
    labels = broadcast_data(["labels"], data, torch.int64)["labels"]
    cu_lengths = broadcast_data(["cu_lengths"], data, torch.int32)["cu_lengths"]
    max_lengths = broadcast_data(["max_lengths"], data, torch.int32)["max_lengths"]
    position_ids = broadcast_data(["position_ids"], data, torch.int64)["position_ids"]
    loss_mask = broadcast_data(["loss_mask"], data, torch.int64)["loss_mask"]
    attn_mask = broadcast_data(["attn_mask"], data, torch.bool)["attn_mask"]

    # Rank 0 advertises optional payloads before the corresponding broadcasts.
    tp_src = torch.distributed.get_global_rank(tp_group, 0)
    if tp_group.rank() == 0:
        modality_flag = torch.tensor(
            [int(_batch_has_non_dummy_value(data, "imgs")),
             int(_batch_has_non_dummy_value(data, "pixel_values_videos")),
             int(data is not None and "step_document_count" in data)],
            dtype=torch.int32, device="cuda",
        )
    else:
        modality_flag = torch.zeros(3, dtype=torch.int32, device="cuda")
    torch.distributed.broadcast(modality_flag, src=tp_src, group=tp_group)
    has_image, has_video, has_step_document_count = modality_flag.tolist()

    images = None
    image_grid_thw = None
    pixel_values_videos = None
    video_grid_thw = None
    if has_image:
        images = broadcast_data(["imgs"], data, torch.float32)["imgs"]
        image_grid_thw = broadcast_data(
            ["image_grid_thw"], data, torch.int32
        )["image_grid_thw"]
    if has_video:
        pixel_values_videos = broadcast_data(
            ["pixel_values_videos"], data, torch.float32
        )["pixel_values_videos"]
        video_grid_thw = broadcast_data(
            ["video_grid_thw"], data, torch.int32
        )["video_grid_thw"]
    tokens = tokens.cuda(non_blocking=True)
    labels = labels.cuda(non_blocking=True)
    cu_lengths = cu_lengths.cuda(non_blocking=True)
    max_lengths = max_lengths.cuda(non_blocking=True)
    position_ids = position_ids.cuda(non_blocking=True)
    loss_mask = loss_mask.cuda(non_blocking=True)
    attn_mask = attn_mask.cuda(non_blocking=True)

    packed_seq_params = None
    if cu_lengths.shape != torch.Size([1, 1]):
        assert cu_lengths.shape[0] == 1, "micro-batch-size must be 1 for packing"
        cu_lengths_cpu = cu_lengths[0].cpu() if get_args().model_family == constants.VisionLanguageModelFamilies.QWEN3_5 else None
        max_lengths = cu_lengths.diff(dim=-1).amax(dim=-1)
        max_seqlen = max_lengths[0].item()
        packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_lengths[0],
            cu_seqlens_kv=cu_lengths[0],
            cu_seqlens_cpu=cu_lengths_cpu,
            max_seqlen_q=max_seqlen,
            max_seqlen_kv=max_seqlen,
        )

    batch = {
        "images": images.cuda(non_blocking=True) if images is not None else None,
        "image_grid_thw": (
            image_grid_thw.cuda(non_blocking=True)
            if image_grid_thw is not None
            else None
        ),
        "pixel_values_videos": (
            pixel_values_videos.cuda(non_blocking=True)
            if pixel_values_videos is not None
            else None
        ),
        "video_grid_thw": (
            video_grid_thw.cuda(non_blocking=True)
            if video_grid_thw is not None
            else None
        ),
        "tokens": tokens,
        "attn_mask": attn_mask,
        "labels": labels,
        "cu_lengths": cu_lengths,
        "max_lengths": max_lengths,
        "position_ids": position_ids,
        "loss_mask": loss_mask,
        "packed_seq_params": packed_seq_params,
    }

    if has_step_document_count:
        batch["step_document_count"] = broadcast_data(
            ["step_document_count"], data, torch.int64
        )["step_document_count"]

    return batch


def get_batch(data_iterator, pg_collection: ProcessGroupCollection):
    """Generate a batch"""

    batch = get_batch_on_this_tp_rank(data_iterator, pg_collection.tp)

    batch = get_batch_on_this_cp_rank(batch, pg_collection.cp)

    return batch


def _create_mock_batch(reference_batch):
    """Create a mock batch based on a reference batch with loss_mask zeroed out.

    The mock batch has the same tensor shapes as the reference but will not
    contribute to gradients because loss_mask is all zeros.
    """
    mock_batch = copy.deepcopy(reference_batch)
    mock_batch["loss_mask"] = torch.zeros_like(mock_batch["loss_mask"])
    mock_batch["images"] = None
    mock_batch["image_grid_thw"] = None
    mock_batch["pixel_values_videos"] = None
    mock_batch["video_grid_thw"] = None
    return mock_batch


# define spiky loss as a loss that's 10x the max loss observed
SPIKY_LOSS_FACTOR = 10

batch_list = []
forward_step_calling_count = 0
_vpp0_batch_cache = []   # cached batch_list per forward_group_id from vp_stage=0
_vpp_counters = {}       # counter for higher vpp chunks
embedding_list = []
grad_list = {}
visual_pos_masks_list = []
deepstack_visual_embeds_list = []
deepstack_grad_list = []

_encoder_data_iterator = None


def get_encoder_data_iterator():
    """Return the encoder data iterator for full_hetero_dp mode."""
    return _encoder_data_iterator

def set_encoder_data_iterator(iterator):
    """Set the encoder data iterator for full_hetero_dp mode."""
    global _encoder_data_iterator
    _encoder_data_iterator = iterator

def get_embedding_list():
    """Return the global embedding list."""
    return embedding_list

def clear_embedding_list():
    """Clear the global embedding list."""
    embedding_list.clear()

def get_grad_list():
    """Return decoder embedding gradients keyed by forward slot."""
    return grad_list

def clear_grad_list():
    """Clear the global gradient list."""
    grad_list.clear()

def get_visual_pos_masks_list():
    """Return the global visual position masks list."""
    return visual_pos_masks_list

def clear_visual_pos_masks_list():
    """Clear the global visual position masks list."""
    visual_pos_masks_list.clear()

def get_deepstack_visual_embeds_list():
    """Return the global deepstack visual embeddings list."""
    return deepstack_visual_embeds_list

def clear_deepstack_visual_embeds_list():
    """Clear the global deepstack visual embeddings list."""
    deepstack_visual_embeds_list.clear()

def get_deepstack_grad_list():
    """Return the global deepstack gradient list."""
    return deepstack_grad_list

def clear_deepstack_grad_list():
    """Clear the global deepstack gradient list."""
    deepstack_grad_list.clear()

def get_count_and_gbs():
    """Return the forward step calling count and global batch size."""
    return forward_step_calling_count, get_args().global_batch_size

def clear_vpp0_batch_cache():
    """Clear the global VPP batch cache."""
    _vpp0_batch_cache.clear()

def clear_vpp_counters():
    """Clear the global VPP counters."""
    _vpp_counters.clear()

def set_count(count=0):
    """Reset the forward step calling count."""
    global forward_step_calling_count
    forward_step_calling_count = count

def clear_full_hetero_info(count=0):
    """Clear full hetero info."""
    from loongforge.engines.megatron.full_hetero_cpu_offload import get_cpu_offload_manager

    set_count(count)
    clear_embedding_list()
    clear_grad_list()
    clear_visual_pos_masks_list()
    clear_deepstack_visual_embeds_list()
    clear_deepstack_grad_list()
    clear_vpp0_batch_cache()
    clear_vpp_counters()
    manager = get_cpu_offload_manager()
    if manager.enabled:
        manager.clear()

def forward_step(data_iterator, model, return_schedule_plan: bool = False):
    """Forward training step.

    Args:
        data_iterator : Input data iterator
        model: Megatron Model
    """
    args = get_args()
    timers = get_timers()
    model_config = get_model_config()
    # Get the batch.
    timers("batch-generator", log_level=2).start()
    change_parallel_state('text_decoder')

    global stimer
    global forward_step_calling_count
    global batch_list

    _ImageEncoderDataParallelSize = get_encoder_dp_size('image_encoder')

    pg_collection = get_attr_wrapped_model(model, "pg_collection")
    model_add_encoder = get_attr_wrapped_model(model, 'add_encoder')
    is_higher_vpp_chunk = args.enable_full_hetero_dp and (not model_add_encoder) and mpu.is_pipeline_first_stage()

    if is_higher_vpp_chunk:
        vpp_counter = _vpp_counters.get('higher', 0)
        forward_group_id = vpp_counter // _ImageEncoderDataParallelSize
        inner_group_id = vpp_counter % _ImageEncoderDataParallelSize
        if inner_group_id == 0:
            batch_list.clear()
            batch_list.extend(_vpp0_batch_cache[forward_group_id])
        _vpp_counters['higher'] = vpp_counter + 1
    else:
        forward_group_id = forward_step_calling_count // _ImageEncoderDataParallelSize
        inner_group_id = forward_step_calling_count % _ImageEncoderDataParallelSize
        if inner_group_id == 0:
            batch_list.clear()
            with stimer(bdata=True):
                for i in range(_ImageEncoderDataParallelSize):
                    mb_index = forward_step_calling_count + i
                    if args.enable_full_hetero_dp and is_mock_microbatch(mb_index) and mpu.is_pipeline_first_stage():
                        mock_ref = batch_list[-1] if batch_list else get_batch(data_iterator, pg_collection)
                        if not batch_list:
                            batch_list.append(copy.deepcopy(mock_ref))
                        batch_list.append(_create_mock_batch(mock_ref))
                    else:
                        local_batch = copy.deepcopy(get_batch(data_iterator, pg_collection))
                        batch_list.append(local_batch)
            if args.enable_full_hetero_dp and mpu.is_pipeline_first_stage():
                _vpp0_batch_cache.append(list(batch_list))

    timers("batch-generator").stop()

    with stimer:
        batch = batch_list[inner_group_id]
        step_document_count = batch.get("step_document_count")
        (
            images,
            image_grid_thw,
            pixel_values_videos,
            video_grid_thw,
            tokens,
            attn_mask,
            labels,
            cu_lengths,
            max_lengths,
            position_ids,
            loss_mask,
            packed_seq_params,
        ) = (
            batch[key] for key in (
                "images", "image_grid_thw", "pixel_values_videos", "video_grid_thw", "tokens",
                "attn_mask", "labels", "cu_lengths", "max_lengths", "position_ids", "loss_mask",
                "packed_seq_params",
            )
        )

        if args.training_phase == TrainingPhase.SFT and getattr(model_config, "image_encoder", None) is not None:
            set_legacy_scalar_grad_norm(packed_seq_params is None)

        dump_model_input_example_once(
            tokens, labels, attn_mask, cu_lengths, packed_seq_params,
        )

        loss_func = getattr(model_config, "loss_func", default_loss_func)
        if step_document_count is not None:
            loss_func = partial(
                packed_document_loss,
                cu_lengths=cu_lengths,
                step_document_count=step_document_count,
                dp_size=pg_collection.dp.size(),
            )

        if not is_higher_vpp_chunk:
            forward_step_calling_count += 1

        if return_schedule_plan:
            assert args.overlap_moe_expert_parallel_comm, \
                "overlap_moe_expert_parallel_comm must be enabled to return the schedule plan"
            schedule_plan = model.build_schedule_plan(
                dict(
                images=images,
                image_grid_thw=image_grid_thw,
                ) if images is not None else None,
                dict(
                    pixel_values_videos=pixel_values_videos,
                    video_grid_thw=video_grid_thw,
                ) if pixel_values_videos is not None else None,
                None,
                input_ids=tokens,
                position_ids=position_ids,
                attention_mask=attn_mask,
                labels=labels,
                packed_seq_params=packed_seq_params,
                loss_mask=loss_mask,
                enable_encoder_hetero_dp=args.enable_encoder_hetero_dp,
                batch_list=batch_list,
                forward_group_id=forward_group_id,
                inner_group_id=inner_group_id,
                enable_full_hetero_dp=args.enable_full_hetero_dp,
            )
            return schedule_plan, partial(loss_func, loss_mask)
        else:
            output_tensor = model(
                dict(
                    images=images,
                    image_grid_thw=image_grid_thw,
                ) if images is not None else None,
                dict(
                    pixel_values_videos=pixel_values_videos,
                    video_grid_thw=video_grid_thw,
                ) if pixel_values_videos is not None else None,
                None,
                input_ids=tokens,
                position_ids=position_ids,
                attention_mask=attn_mask,
                labels=labels,
                loss_mask=loss_mask,
                packed_seq_params=packed_seq_params,
                enable_encoder_hetero_dp=args.enable_encoder_hetero_dp,
                batch_list=batch_list,
                forward_group_id=forward_group_id,
                inner_group_id=inner_group_id,
                enable_full_hetero_dp=args.enable_full_hetero_dp,
            )
            if hasattr(output_tensor, "loss") and output_tensor.loss is not None:
                output_tensor = output_tensor.loss

    return output_tensor, partial(loss_func, loss_mask)  # TODO: add loss_weights data


GLOBAL_TRAIN_DATASET_SIZE = None


def train_valid_test_dataset_provider(train_val_test_num_samples, vp_stage=None):
    """Provides the datasets used by the trainer"""
    import loongforge.data.dp_balance.patches
    global GLOBAL_TRAIN_DATASET_SIZE
    args = get_args()

    if args.is_tokenized_data:
        rank = parallel_state.get_data_parallel_rank()
        save_path = os.path.join(args.data_path[0], "preprocess", str(rank))
        print(f"[rank{rank}] loading preprocessed dataset from {save_path}")
        train_ds = load_from_disk(save_path)
        collator = build_sft_data_collator(DataCollatorForSeq2Seq)
        train_data_iterator, valid_data_iterator, test_data_iterator = (
            build_sft_cyclic_iterators(train_ds, None, None, collator)
        )

        # Build encoder-specific iterator for full_hetero_dp
        if getattr(args, 'enable_full_hetero_dp', False):
            from loongforge.data.utils import (
                build_full_hetero_encoder_data_iterator,
            )
            from loongforge.engines.megatron.initialize import (
                get_model_size, get_num_real_micro_batches_per_decoder_dp,
            )
            pp_rank = mpu.get_pipeline_model_parallel_rank()
            tp_size = mpu.get_tensor_model_parallel_world_size()
            model_size = get_model_size()
            num_real_microbatch = get_num_real_micro_batches_per_decoder_dp()
            encoder_iter = build_full_hetero_encoder_data_iterator(
                train_ds, get_train_state().consumed_train_samples, collator,
                pp_rank=pp_rank, tp_size=tp_size, model_size=model_size,
                num_real_microbatch=num_real_microbatch,
            )
            set_encoder_data_iterator(encoder_iter)

        return train_data_iterator, None, None

    else:
        task_encoder = build_task_encoder(args)
        train_dataset = get_train_dataset(task_encoder)

        try:
            GLOBAL_TRAIN_DATASET_SIZE = len(train_dataset)
        except TypeError:
            GLOBAL_TRAIN_DATASET_SIZE = getattr(train_dataset, "num_rows", None)

        collator = build_sft_data_collator(VLMPretrainCollator)
        train_dataloader = get_train_loader(train_dataset, collator)
        if (
            (args.packing_pretrain_data or args.packing_sft_data)
            and args.micro_batch_size == 1
            and args.context_parallel_size == 1
            and not args.calculate_per_token_loss
            and not args.mtp_num_layers
            and not args.enable_full_hetero_dp
            and not args.enable_encoder_hetero_dp
            and getattr(get_model_config(), "loss_func", default_loss_func) is default_loss_func
        ):
            # All stages consume the same packs. Only the loss stage counts documents.
            is_loss_stage = mpu.is_pipeline_last_stage(ignore_virtual=False, vp_stage=vp_stage)
            train_dataloader = PackedDocumentLossIterator(
                train_dataloader,
                mpu.get_data_parallel_group() if is_loss_stage else None,
                num_workers=0 if args.use_vlm_dp_balance else args.num_workers,
                packing_buffer_size=args.packing_buffer_size,
                max_packed_tokens=task_encoder.max_packed_tokens,
                num_images_expected=task_encoder.num_images_expected,
            )
        valid_dataloader = None
        if args.eval_interval and args.eval_iters > 0:
            valid_dataset = get_val_dataset(task_encoder)
            if valid_dataset is not None:
                valid_dataloader = get_train_loader(
                    valid_dataset, collator, restore_state=False
                )

        # Build encoder-specific iterator for full_hetero_dp (Energon path)
        if getattr(args, 'enable_full_hetero_dp', False):
            from loongforge.data.vlm.dataloader_provider import (
                build_full_hetero_encoder_energon_iterator,
            )
            from loongforge.engines.megatron.initialize import (
                get_model_size, get_num_real_micro_batches_per_decoder_dp,
            )
            pp_rank = mpu.get_pipeline_model_parallel_rank()
            tp_size = mpu.get_tensor_model_parallel_world_size()
            model_size = get_model_size()
            num_real_microbatch = get_num_real_micro_batches_per_decoder_dp()
            encoder_iter = build_full_hetero_encoder_energon_iterator(
                task_encoder, collator,
                pp_rank=pp_rank, tp_size=tp_size,
                model_size=model_size, num_real_microbatch=num_real_microbatch,
            )
            set_encoder_data_iterator(encoder_iter)

        return train_dataloader, valid_dataloader, None


def get_embedding_ranks(pp_ranks: List[int]):
    """Get the embedding ranks."""
    embedding_ranks = [pp_ranks[0]]
    if len(pp_ranks) > 1:
        args = get_args()
        if not args.untie_embeddings_and_output_weights:
            embedding_ranks.append(pp_ranks[-1])
        mtp_ranks = get_mtp_ranks(pp_ranks, config=get_model_config().foundation)
        embedding_ranks.extend(mtp_ranks)
    embedding_ranks = list(set(embedding_ranks))
    embedding_ranks = sorted(embedding_ranks)
    return embedding_ranks

@register_model_trainer(
    model_family=constants.VisionLanguageModelFamilies.names(),
    training_phase=TrainingPhase.PRETRAIN,
    engine=constants.TrainingEngine.MEGATRON,
)
def pretrain_vlm_trainer(train_args):
    """build trainer"""
    trainer = MegatronTrainer(
        train_args=train_args,
        train_valid_test_dataset_provider=train_valid_test_dataset_provider,
        model_provider=omni_model_provider,
        model_type=ModelType.encoder_or_decoder,  # TODO: Heterogeneous TP/PP not supported yet
        forward_step_func=forward_step,
        get_embedding_ranks=get_embedding_ranks,
    )

    return trainer
