# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""
Omni Model Provider.Provides model construction interfaces compatible with existing training frameworks.
"""

from __future__ import annotations

from typing import Optional

from .omni_combination_model import OmniCombinationModel
from loongforge.engines.megatron import get_args
from megatron.core import mpu
import torch
from loongforge.engines.megatron import get_model_config
from loongforge.models.common import BaseModelConfig


def check_model_config(model_config: BaseModelConfig):
    """Validate model configuration including hidden size and number of attention heads."""
    for config in model_config:  # TODO: Implement actual validation logic
        # Check hidden_size and num_attention_heads
        print(config)
    return model_config


def _configure_hetero_dp(model, args):
    if args.enable_full_hetero_dp and args.enable_encoder_hetero_dp:
        raise ValueError("Choose either encoder or full heterogeneous DP")
    if args.enable_full_hetero_dp:
        from loongforge.training.vlm.pretrain_vlm import finalize_full_hetero_grads

        if args.pipeline_model_parallel_size != 1 or args.context_parallel_size != 1:
            raise NotImplementedError("MCore full heterogeneous DP requires PP=CP=1")
        if args.micro_batch_size != 1 or args.full_hetero_dp_cpu_offload or args.overlap_grad_reduce:
            raise NotImplementedError(
                "MCore full heterogeneous DP requires micro-batch-size=1 without "
                "CPU offload or overlapping gradient reduction"
            )
        model.config.finalize_model_grads_func = finalize_full_hetero_grads

    if model.encoder_model is not None:
        # Each replica handles different samples in the decoder TP group.
        # Text embeddings are already sharded within that group.
        for name, param in model.encoder_model.named_parameters():
            if not name.startswith("text_encoder."):
                param.average_gradients_across_tp_domain = False
                param.allreduce_gradients_across_tp_domain = True


def omni_model_provider(
    pre_process: bool = True,
    post_process: bool = True,
    parallel_output: bool = True,
    vp_stage: Optional[int] = None,
    config=None,
    pg_collection=None,
    **kwargs,
) -> OmniCombinationModel:
    """
    Construct and return an Omni combination model instance.
    
    This function builds a multimodal combination model based on provided parameters 
    and global args configuration. Model configuration is obtained from args.model_name,
    with support for parallel processing and pre/post-processing options.

    Args:
        pre_process: Whether to perform pre-processing (default: True)
        post_process: Whether to perform post-processing (default: True)
        parallel_output: Whether to enable parallel output (default: True)

    Returns:
        OmniCombinationModel: Constructed combination model instance

    Notes:
        - Model configuration is obtained from args.model_name
        - Supports encoder pipeline parallel processing
        - Includes language model related parameter configuration
    """
    # MCore's provider fallback passes its resolved config and process groups.
    # LoongForge still owns the concrete model config and reads it globally.
    args = get_args()
    model_config = get_model_config()
    if getattr(model_config, "model_backend", None) == "mimo":
        raise NotImplementedError("The MiMo VLM provider requires the separate MiMo integration.")
    # check_model_config(model_config)
    # build_transformer_config(args)
    # FIXME: Need to handle when model_type is encoder_and_decoder
    if args.enable_full_hetero_dp:
        # encoder only resides in the first VPP chunk (model[0]); when VPP is
        # disabled vp_stage is None, which also satisfies the condition.
        add_encoder = (vp_stage is None or vp_stage == 0)
    else:
        add_encoder = mpu.is_pipeline_first_stage(ignore_virtual=False, vp_stage=vp_stage)

    # temporary fix for omni model config
    for name in ["image_encoder", "image_projector"]:
        component_config = getattr(model_config, name)
        component_config.pipeline_model_parallel_size = 1
        if name == "image_projector":
            component_config.tensor_model_parallel_size = 1
        component_config.sequence_parallel = False
        component_config.tp_comm_overlap = False
        component_config.context_parallel_size = 1
        component_config.context_parallel_ulysses_degree = 1
        component_config.pipeline_model_parallel_layout = None
        component_config.mtp_num_layers = None
        # Qwen2.5-VL's replicated vision parameters require explicit accumulation
        # before the TP reduction. Keep the sharded decoder's fusion policy.
        if (
            getattr(model_config, "model_type", None) == "qwen2_5_vl"
            and args.bf16
            and args.tensor_model_parallel_size == 2
            and args.pipeline_model_parallel_size == args.context_parallel_size == 1
            and component_config.tensor_model_parallel_size == 1
        ):
            component_config.gradient_accumulation_fusion = False

    # TODO: fp8 support
    model = OmniCombinationModel(
        model_config,
        parallel_output=parallel_output,
        pre_process=pre_process,
        post_process=post_process,
        add_encoder=add_encoder,
        language_vocab_size=args.padded_vocab_size,
        language_max_sequence_length=args.max_position_embeddings,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        language_position_embedding_type=args.position_embedding_type,
        language_rotary_percent=args.rotary_percent,
        language_rotary_base=args.rotary_base,
        language_rotary_dtype=torch.float32,  # if args.rope_in_fp32 else args.params_dtype,
        seq_len_interpolation_factor=args.rotary_seq_len_interpolation_factor,
        allow_missing_adapter_checkpoint=args.allow_missing_adapter_checkpoint,
        vp_stage=vp_stage,
    )

    if args.enable_encoder_hetero_dp or args.enable_full_hetero_dp:
        _configure_hetero_dp(model, args)
    return model
