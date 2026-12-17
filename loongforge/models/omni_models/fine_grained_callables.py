# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified from Megatron-LM under the BSD 3-Clause License.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""Fine-grained callables."""

import weakref
from contextlib import nullcontext
from functools import partial
from typing import Callable

import torch

from megatron.core import tensor_parallel
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    fine_grained_offloading_group_commit,
    fine_grained_offloading_group_start,
    get_fine_grained_offloading_context,
    set_offload_tag,
)
from megatron.core.pipeline_parallel.utils import ScheduleNode, make_viewless
from megatron.core.transformer.module import float16_to_fp32
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.multi_token_prediction import (
    MultiTokenPredictionLayer,
    get_mtp_layer_offset,
)
from megatron.core.transformer.transformer_layer import TransformerLayer, make_viewless_tensor
from loongforge.models.omni_models.utils import get_inputs_on_this_cp_rank
from loongforge.engines.megatron.initialize import mpu

def maybe_set_offload_tag(tensor_name: str, tensor: torch.Tensor, config):
    """
    Set offload tag to tensor if its name matches the selector.
    
    Args:
        tensor_name: str, the type/name of the tensor (e.g., 'dispatched_input')
        tensor: torch.Tensor, the actual tensor
        config: configuration object containing tensor_offload_selector
    """
    if config.fine_grained_activation_offloading and tensor_name in config.offload_tensors:
        set_offload_tag(tensor)


def weak_method(method):
    """Creates a weak reference to a method to prevent circular references.

    This function creates a weak reference to a method and returns a wrapper function
    that calls the method when invoked. This helps prevent memory leaks from circular
    references.
    """
    method_ref = weakref.WeakMethod(method)
    del method

    def wrapped_func(*args, **kwarg):
        # nonlocal object_ref
        return method_ref()(*args, **kwarg)

    return wrapped_func


def should_free_input(name, is_moe, enable_deepep, enable_hybridep):
    """Determine if the node should free its input memory.

    Args:
        name: Node name
        is_moe: Whether it's a MoE model
        enable_deepep: Whether to use DeepEP dispatcher
        enable_hybridep: Whether to use HybridEP dispatcher
    
    Returns:
        bool: Whether to free input memory
    """
    # For dense layers [attn, fake, mlp, fake], the input is needed during backward pass
    if not is_moe:
        return False
    # Define which nodes should free input memory
    # Since we split the computing graph into multiple nodes, we can manually control
    # when and how to free the input memory.
    # The input and output of A2A are not needed anymore after the forward pass,
    # so we can free the input memory after the forward pass.
    free_input_nodes = {
        "mlp": not enable_hybridep,
        "moe_combine": True,
        "post_combine": enable_deepep or enable_hybridep,
        # For non-deepep mode, the input is the un-dispatched tokens and probs before dispatch A2A
        # and it's not needed anymore after the forward pass
        # For deepep mode, they are both needed in backward pass, so they cannot be freed.
        "moe_dispatch": not (enable_deepep or enable_hybridep),
    }

    return free_input_nodes.get(name, False)


class TransformerLayerState:
    """State shared within a transformer layer.

    This class holds state that is shared between different nodes
    within a transformer layer.
    """

    pass

class PreProcessNode(ScheduleNode):
    """Node responsible for preprocessing operations in the model.

    This node handles embedding and rotary positional embedding computations
    before the main transformer layers.
    """

    def __init__(self, gpt_model, chunk_state, event, stream,
                 enable_encoder_hetero_dp=False, batch_list=None,
                 forward_group_id=None, inner_group_id=None,
                 enable_full_hetero_dp=False):
        """Initializes a preprocessing node.

        Args:
            gpt_model: The GPT model instance.
            chunk_state (TransformerChunkState): State shared within a chunk
            event: CUDA event for synchronization.
            stream: CUDA stream for execution.
            enable_encoder_hetero_dp: Whether encoder heterogeneous DP is enabled.
            batch_list: List of batches for hetero DP encoder forward.
            forward_group_id: The forward group ID for hetero DP.
            inner_group_id: The inner group ID within one hetero DP group.
            enable_full_hetero_dp: Whether full heterogeneous DP is enabled.
        """
        super().__init__(weak_method(self.forward_impl), stream, event, name="pre_process")
        self.gpt_model = gpt_model
        self.chunk_state = chunk_state
        self.enable_encoder_hetero_dp = enable_encoder_hetero_dp
        self.batch_list = batch_list
        self.forward_group_id = forward_group_id
        self.inner_group_id = inner_group_id
        self.enable_full_hetero_dp = enable_full_hetero_dp
        # Cache the model chunk state reference for backward
        self.model_chunk_state = chunk_state

    def forward_impl(self):
        """forward pass for pre-processing.

        This method handles:
        1. Decoder embedding computation
        2. Rotary positional embedding computation
        3. Sequence length offset computation for flash decoding

        Returns:
            The processed decoder input tensor.
        """
        model = self.gpt_model
        input_ids = self.chunk_state.input_ids
        position_ids = self.chunk_state.position_ids
        packed_seq_params = self.chunk_state.packed_seq_params
        image_inputs = self.chunk_state.image_inputs
        video_inputs = self.chunk_state.video_inputs
        audio_inputs = self.chunk_state.audio_inputs
        decoder_input = self.chunk_state.decoder_input
        
        has_encoder_model = hasattr(model, "encoder_model")
        combined_embeddings = None
        visual_pos_masks = None
        deepstack_visual_embeds = None
        # if the model chunk has encoder model, we should first preprocess the encoder info

        # TODO: remove inference_params?
        inference_params = None
        if has_encoder_model:
            use_inference_kv_cache = (
                inference_params is not None
                and "image_tokens_count" in inference_params.key_value_memory_dict
            )
            if use_inference_kv_cache:
                vision_embeddings = None

            if model.add_encoder and mpu.is_pipeline_first_stage()  and self.enable_encoder_hetero_dp:
                from loongforge.engines.megatron.initialize import (
                    get_encoder_dp_size,
                )
                _ImageEncoderDataParallelSize = get_encoder_dp_size('image_encoder')
                inner_group_id = self.inner_group_id
                forward_group_id = self.forward_group_id
                batch_list = self.batch_list

                if inner_group_id == 0:
                    batch_id = mpu.get_tensor_model_parallel_rank()

                    input_embeds_list = []
                    for i in range(_ImageEncoderDataParallelSize):
                        input_embeds = model.encoder_model.text_forward(
                            batch_list[i]["tokens"],
                            batch_list[i]["position_ids"]
                        )
                        input_embeds_list.append(input_embeds)

                    (
                        local_images,
                        local_image_grid_thw,
                        local_pixel_values_videos,
                        local_video_grid_thw,
                        local_input_ids,
                        local_attn_mask,
                        local_labels,
                        local_cu_lengths,
                        local_max_lengths,
                        local_position_ids,
                        local_loss_mask,
                        local_packed_seq_params,
                    ) = batch_list[batch_id].values()

                    combined_embeddings, decode_input, visual_pos_masks, deepstack_visual_embeds = model.encoder_model(
                        input_ids=local_input_ids,
                        position_ids=local_position_ids,
                        image_inputs=dict(
                            images=local_images,
                            image_grid_thw=local_image_grid_thw,
                        ) if local_images is not None else None,
                        video_inputs=dict(
                            pixel_values_videos=local_pixel_values_videos,
                            video_grid_thw=local_video_grid_thw,
                        ) if local_pixel_values_videos is not None else None,
                        inference_params=inference_params,
                        inputs_embeds=input_embeds_list[batch_id],
                        enable_encoder_hetero_dp=True,
                    )

                    model.vit_contexts.setdefault(forward_group_id, {
                        "local_embedding": combined_embeddings,
                        "grads": None,
                        "local_visual_pos_masks": visual_pos_masks,
                        "local_deepstack_visual_embeds": deepstack_visual_embeds,
                        "local_deepstack_visual_embeds_grads": (
                            [None for _ in deepstack_visual_embeds]
                            if deepstack_visual_embeds is not None
                            else None
                        ),
                    })

                if not model.pre_process:
                    combined_embeddings = None

                if model.add_encoder and mpu.is_pipeline_first_stage():
                    group = mpu.get_tensor_model_parallel_group()
                    src = torch.distributed.get_global_rank(group, inner_group_id)
                    local_rank = torch.distributed.get_rank()

                    # combined_embeddings communication
                    shape = model.hetero_dp_get_tensor_shape(
                        group, src, local_rank, forward_group_id, "local_embedding"
                    )
                    combined_embeddings = model.hetero_dp_get_tensor(
                        group, src, local_rank, forward_group_id,
                        "local_embedding", shape
                    )

                    def vit_grad_hook_factory(forward_group_id, inner_group_id, vit_contexts):
                        def hook(grad):
                            ctx = vit_contexts[forward_group_id]
                            tp_id = mpu.get_tensor_model_parallel_rank()
                            if tp_id == inner_group_id:
                                ctx["grads"] = grad.clone()

                            if inner_group_id == _ImageEncoderDataParallelSize - 1:
                                bwd_tensors = [ctx["local_embedding"]]
                                bwd_grads = [ctx["grads"]]
                                if ctx["local_deepstack_visual_embeds"] is not None:
                                    for t, g in zip(
                                        ctx["local_deepstack_visual_embeds"],
                                        ctx["local_deepstack_visual_embeds_grads"]
                                    ):
                                        if t.requires_grad and t.grad_fn is not None and g is not None:
                                            bwd_tensors.append(t)
                                            bwd_grads.append(g)
                                torch.autograd.backward(
                                    tensors=bwd_tensors,
                                    grad_tensors=bwd_grads,
                                    retain_graph=False
                                )
                                del vit_contexts[forward_group_id]

                        return hook

                    combined_embeddings.register_hook(
                        vit_grad_hook_factory(forward_group_id, inner_group_id, model.vit_contexts)
                    )

                    if model.config.context_parallel_size > 1:
                        combined_embeddings = get_inputs_on_this_cp_rank(combined_embeddings, packed_seq_params)

                    if model.config.sequence_parallel:
                        combined_embeddings = tensor_parallel.scatter_to_sequence_parallel_region(combined_embeddings)

                    # visual positional encoding communication
                    if model.vit_contexts[forward_group_id]["local_visual_pos_masks"] is not None:
                        shape = model.hetero_dp_get_tensor_shape(
                            group, src, local_rank,
                            forward_group_id, "local_visual_pos_masks"
                        )
                        visual_pos_masks = model.hetero_dp_get_tensor(
                            group, src, local_rank, forward_group_id,
                            "local_visual_pos_masks", shape, needs_grad=False
                        )

                    if model.vit_contexts[forward_group_id]["local_deepstack_visual_embeds"] is not None:
                        len_deepstack_visual_embeds = len(
                            model.vit_contexts[forward_group_id]["local_deepstack_visual_embeds"]
                        )
                        shape = model.hetero_dp_get_tensor_shape(
                            group, src, local_rank, forward_group_id,
                            "local_deepstack_visual_embeds", idx=0
                        )
                        deepstack_visual_embeds = []
                        for i in range(len_deepstack_visual_embeds):
                            tmp_deepstack_visual_embeds = model.hetero_dp_get_tensor(
                                group, src, local_rank, forward_group_id,
                                "local_deepstack_visual_embeds", shape, idx=i
                            )

                            def deepstack_visual_embeds_grad_hook_factory(
                                forward_group_id, inner_group_id, vit_contexts, idx
                            ):
                                def hook(grad):
                                    ctx = vit_contexts[forward_group_id]
                                    tp_id = mpu.get_tensor_model_parallel_rank()
                                    if tp_id == inner_group_id:
                                        ctx["local_deepstack_visual_embeds_grads"][idx] = grad.clone()
                                return hook

                            tmp_deepstack_visual_embeds.register_hook(
                                deepstack_visual_embeds_grad_hook_factory(
                                    forward_group_id, inner_group_id, model.vit_contexts, i
                                )
                            )
                            deepstack_visual_embeds.append(tmp_deepstack_visual_embeds)

            elif model.add_encoder and mpu.is_pipeline_first_stage()  and self.enable_full_hetero_dp:
                from loongforge.engines.megatron.initialize import get_model_size
                if mpu.is_pipeline_first_stage():
                    from loongforge.engines.megatron.full_hetero_cpu_offload import get_cpu_offload_manager
                    from loongforge.training.vlm.pretrain_vlm import (
                        get_grad_list, get_embedding_list,
                        get_visual_pos_masks_list, get_deepstack_visual_embeds_list,
                        get_deepstack_grad_list,
                    )

                    group = mpu.get_tensor_model_parallel_group()
                    src_rank = torch.distributed.get_global_rank(group, 0)
                    local_rank = torch.distributed.get_rank()

                    embedding_list = get_embedding_list()
                    visual_pos_masks_list = get_visual_pos_masks_list()
                    deepstack_visual_embeds_list = get_deepstack_visual_embeds_list()
                    model_size = get_model_size()
                    forward_group_id = self.forward_group_id
                    round_num = forward_group_id // model_size
                    inner_num = forward_group_id % model_size

                    _offload_mgr = get_cpu_offload_manager()

                    # Reload embedding from CPU if offloaded
                    if _offload_mgr.enabled and local_rank == src_rank:
                        from loongforge.engines.megatron.full_hetero_cpu_offload import reload_list_item
                        reload_list_item(
                            _offload_mgr, embedding_list[round_num], inner_num,
                            f"emb_r{round_num}"
                        )

                    ref_tensor = model.vit_contexts[round_num]["local_embedding"]
                    local_tensor = embedding_list[round_num][inner_num] if local_rank == src_rank else ref_tensor

                    shape = model.hetero_dp_get_tensor_shape(
                        group, src_rank, local_rank, local_tensor=local_tensor
                    )
                    combined_embeddings = model.hetero_dp_get_tensor(
                        group, src_rank, local_rank, shape=shape, local_tensor=local_tensor
                    )

                    def full_hetero_dp_grad_hook_factory(group, offload_mgr):
                        def hook(grad):
                            if torch.distributed.get_rank(group=group) == 0:
                                grad = grad.clone()
                                grad_list = get_grad_list()
                                grad_idx = len(grad_list)
                                grad_list.append(grad)
                                if offload_mgr.enabled:
                                    offload_mgr.offload(f"grad_{grad_idx}", grad)
                                    grad_list[grad_idx] = None
                        return hook

                    combined_embeddings.register_hook(
                        full_hetero_dp_grad_hook_factory(group, _offload_mgr)
                    )

                    if model.config.context_parallel_size > 1:
                        combined_embeddings = get_inputs_on_this_cp_rank(combined_embeddings, packed_seq_params)

                    if model.config.sequence_parallel:
                        combined_embeddings = tensor_parallel.scatter_to_sequence_parallel_region(combined_embeddings)

                    # Handle visual_pos_masks
                    if model.vit_contexts[round_num]["local_visual_pos_masks"] is not None:
                        # Reload visual_pos_masks from CPU if offloaded
                        if _offload_mgr.enabled and local_rank == src_rank:
                            from loongforge.engines.megatron.full_hetero_cpu_offload import reload_list_item
                            reload_list_item(
                                _offload_mgr, visual_pos_masks_list[round_num], inner_num,
                                f"vpm_r{round_num}"
                            )

                        ref_masks = model.vit_contexts[round_num]["local_visual_pos_masks"]
                        local_masks = (
                            visual_pos_masks_list[round_num][inner_num]
                            if local_rank == src_rank else ref_masks
                        )
                        shape = model.hetero_dp_get_tensor_shape(
                            group, src_rank, local_rank, local_tensor=local_masks
                        )
                        visual_pos_masks = model.hetero_dp_get_tensor(
                            group, src_rank, local_rank, shape=shape,
                            local_tensor=local_masks, needs_grad=False,
                        )

                    # Handle deepstack_visual_embeds
                    if model.vit_contexts[round_num]["local_deepstack_visual_embeds"] is not None:
                        ref_embeds = model.vit_contexts[round_num]["local_deepstack_visual_embeds"]

                        def full_hetero_dp_deepstack_grad_hook_factory(group, round_num, inner_num, i):
                            def hook(grad):
                                if torch.distributed.get_rank(group=group) == 0:
                                    get_deepstack_grad_list()[round_num][i][inner_num] = grad.clone()
                            return hook

                        deepstack_visual_embeds = []
                        for i in range(len(ref_embeds)):
                            # Reload deepstack embed from CPU if offloaded
                            if _offload_mgr.enabled and local_rank == src_rank:
                                from loongforge.engines.megatron.full_hetero_cpu_offload import reload_list_item
                                reload_list_item(
                                    _offload_mgr, deepstack_visual_embeds_list[round_num][i],
                                    inner_num, f"ds_r{round_num}_l{i}"
                                )

                            local_embed = (
                                deepstack_visual_embeds_list[round_num][i][inner_num]
                                if local_rank == src_rank
                                else ref_embeds[i]
                            )
                            shape = model.hetero_dp_get_tensor_shape(
                                group, src_rank, local_rank, local_tensor=local_embed
                            )
                            embed = model.hetero_dp_get_tensor(
                                group, src_rank, local_rank, shape=shape, local_tensor=local_embed,
                            )
                            embed.register_hook(
                                full_hetero_dp_deepstack_grad_hook_factory(group, round_num, inner_num, i)
                            )
                            deepstack_visual_embeds.append(embed)

            elif model.add_encoder and not self.enable_encoder_hetero_dp and not self.enable_full_hetero_dp:
                combined_embeddings, decode_input, visual_pos_masks, deepstack_visual_embeds = model.encoder_model(
                    input_ids=input_ids,
                    image_inputs=image_inputs,
                    video_inputs=video_inputs,
                    inference_params=inference_params,
                )

                if model.config.context_parallel_size > 1:
                    combined_embeddings = get_inputs_on_this_cp_rank(combined_embeddings, packed_seq_params)

                if model.config.sequence_parallel:
                    combined_embeddings = tensor_parallel.scatter_to_sequence_parallel_region(combined_embeddings)

            if not model.pre_process:
                combined_embeddings = None

            decoder_input = combined_embeddings

        # Decoder embedding.
        if decoder_input is not None:
            pass
        elif model.foundation_model.pre_process:
            decoder_input = model.foundation_model.embedding(input_ids=input_ids, position_ids=position_ids)
        else:
            decoder_input = model.foundation_model.decoder.input_tensor

        # Rotary positional embeddings (embedding is None for PP intermediate devices)
        rotary_pos_emb = None
        rotary_pos_cos = None
        rotary_pos_sin = None
        if (
            rotary_pos_emb is None
            and model.foundation_model.position_embedding_type == "rope"
            and not model.foundation_model.config.multi_latent_attention
            and model.foundation_model.config.rotary_emb_func not in \
                ["Qwen2VLRotaryEmbedding", "Qwen3VLRotaryEmbedding", "Qwen35RotaryEmbedding"]
        ):
            rotary_seq_len = model.foundation_model.rotary_pos_emb.get_rotary_seq_len(
                inference_params,
                model.foundation_model.decoder,
                decoder_input,
                model.foundation_model.config,
                packed_seq_params,
            )
            rotary_pos_emb = model.foundation_model.rotary_pos_emb(
                rotary_seq_len,
                packed_seq=packed_seq_params is not None
                and packed_seq_params.qkv_format == "thd",
            )
        else:
            rotary_pos_emb = model.foundation_model.rotary_pos_emb(
                position_ids,
                packed_seq=packed_seq_params,
            )

        #(model.config.enable_cuda_graph or model.config.flash_decode)
        if (
            (model.foundation_model.config.enable_cuda_graph)
            and rotary_pos_cos is not None
            and inference_params
        ):
            sequence_len_offset = torch.tensor(
                [inference_params.sequence_len_offset] * inference_params.current_batch_size,
                dtype=torch.int32,
                device=rotary_pos_cos.device,  # Co-locate this with the rotary tensors
            )
        else:
            sequence_len_offset = None
        
        # saved for later use
        self.chunk_state.decoder_input = decoder_input
        self.chunk_state.visual_pos_masks = visual_pos_masks
        self.chunk_state.deepstack_visual_embeds = deepstack_visual_embeds
        self.chunk_state.rotary_pos_emb = rotary_pos_emb
        self.chunk_state.rotary_pos_cos = rotary_pos_cos
        self.chunk_state.rotary_pos_sin = rotary_pos_sin
        self.chunk_state.sequence_len_offset = sequence_len_offset
        return decoder_input


class PostProcessNode(ScheduleNode):
    """Node responsible for postprocessing operations in the model.

    This node handles final layer normalization and output layer computation
    after the main transformer layers.
    """

    def __init__(self, gpt_model, chunk_state, event, stream):
        """Initializes a postprocessing node.

        Args:
            gpt_model: The GPT model instance.
            chunk_state (TransformerChunkState): State shared within a chunk
            event: CUDA event for synchronization.
            stream: CUDA stream for execution.
        """
        super().__init__(weak_method(self.forward_impl), stream, event, name="post_process")
        self.gpt_model = gpt_model
        self.chunk_state = chunk_state

    def forward_impl(self, hidden_states):
        """Implements the forward pass for postprocessing.

        This method handles:
        1. Output layer computation
        2. Loss computation if labels are provided

        Args:
            hidden_states: The hidden states from the transformer layers.

        Returns:
            The logits or loss depending on whether labels are provided.
        Note:
            Final layernorm now has been moved from the post-process stage to the
            last decoder layer, so we don't need to run the final layer norm here.
        """

        # Run GPTModel._postprocess
        loss = self.gpt_model._postprocess(
            hidden_states=hidden_states,
            input_ids=self.chunk_state.input_ids,
            position_ids=self.chunk_state.position_ids,
            labels=self.chunk_state.labels,
            decoder_input=self.chunk_state.decoder_input,
            rotary_pos_emb=self.chunk_state.rotary_pos_emb,
            rotary_pos_cos=self.chunk_state.rotary_pos_cos,
            rotary_pos_sin=self.chunk_state.rotary_pos_sin,
            mtp_in_postprocess=False,
            loss_mask=self.chunk_state.loss_mask,
            attention_mask=self.chunk_state.attention_mask,
            packed_seq_params=self.chunk_state.packed_seq_params,
            sequence_len_offset=self.chunk_state.sequence_len_offset,
            runtime_gather_output=self.chunk_state.runtime_gather_output,
            extra_block_kwargs=self.chunk_state.extra_block_kwargs,
        )

        # For now, 1f1b only supports fp16 module
        return float16_to_fp32(loss)


class TransformerLayerNode(ScheduleNode):
    """Base class for transformer layer computation nodes.

    This class provides common functionality for different types of
    transformer layer nodes (attention, MLP, etc.)
    """

    def __init__(
        self,
        stream,
        event,
        layer_state,
        chunk_state,
        submodule,
        name="default",
        bwd_dw_callables=None,
        extra_args={},
    ):
        """Initialize a transformer layer node.

        Args:
            stream (torch.cuda.Stream): CUDA stream for execution
            event (torch.cuda.Event): Synchronization event
            layer_state (TransformerLayerState): State shared within a layer
            chunk_state (TransformerChunkState): State shared within a chunk
            submodule (function): The submodule contain forward and dw function
            it's the per_batch_state_context, o.w. nullcontext
            name (str): Node name, also used to determine memory strategy
            bwd_dw_callables (list): List of weight gradient functions for the layer.
            extra_args (dict): Extra arguments for nodes: is_moe, enable_deepep, enable_hybridep.
        """
        # determine whether to free input memory
        is_moe = extra_args.get("is_moe", False)
        enable_deepep = extra_args.get("enable_deepep", False)
        enable_hybridep = extra_args.get("enable_hybridep", False)
        free_input = should_free_input(name, is_moe, enable_deepep, enable_hybridep)
        self.delay_wgrad_compute = extra_args.get("delay_wgrad_compute", False)
        self.layer_idx = extra_args.get("layer_idx", None)

        super().__init__(
            weak_method(self.forward_impl),
            stream,
            event,
            weak_method(self.backward_impl),
            free_input=free_input,
            name=name,
        )
        self.layer_state = layer_state
        self.chunk_state = chunk_state
        self.submodule = submodule
        self.detached = tuple()
        self.before_detached = tuple()
        self.is_mtp = extra_args.get("is_mtp", False)

        # Create flags to indicate first and last layer
        self.is_first_layer = extra_args.get("is_first_layer", False)
        self.is_last_layer = extra_args.get("is_last_layer", False)

        # Initialize list to store registered dw callables
        self.bwd_dw_callables = []
        if bwd_dw_callables is not None:
            self.bwd_dw_callables = (
                bwd_dw_callables if isinstance(bwd_dw_callables, list) else [bwd_dw_callables]
            )

    def detach(self, t):
        """Detaches a tensor and stores it for backward computation."""
        detached = make_viewless(t).detach()
        detached.requires_grad = t.requires_grad
        self.before_detached = self.before_detached + (t,)
        self.detached = self.detached + (detached,)
        return detached

    def forward_impl(self, *args):
        """Calls the submodule as the forward pass."""
        return self.submodule(self, *args)

    def backward_impl(self, outputs, output_grad):
        """Implements the backward pass for the transformer layer node."""
        detached_grad = tuple([e.grad for e in self.detached])
        grads = output_grad + detached_grad
        self.default_backward_func(outputs + self.before_detached, grads)
        self._release_state()
        # return grads for record stream
        return grads

    def backward_dw(self):
        """Computes the weight gradients for the transformer layer node."""
        if not self.delay_wgrad_compute:
            return
        with torch.cuda.nvtx.range(f"{self.name} wgrad"):
            for module in self.bwd_dw_callables:
                module.backward_dw()
        self.bwd_dw_callables = None

    def _release_state(self):
        # Release reference as early as possible, this helps avoid memory leak.
        self.before_detached = None
        self.detached = None
        self.layer_state = None
        self.chunk_state = None
        self.submodule = None


def build_transformer_layer_callables(layer: TransformerLayer):
    """Create callables for transformer layer nodes.
    Divides the transformer layer's operations into a sequence of smaller, independent
    functions. This decomposition separates computation-heavy tasks (e.g., self-attention,
    MLP) from communication-heavy tasks (e.g., MoE's All-to-All).

    The five callables are:
    1. Attention (computation)
    2. Post-Attention (computation)
    3. MoE Dispatch (communication)
    4. MLP / MoE Experts (computation)
    5. MoE Combine (communication)

    By assigning these functions to different CUDA streams (e.g., a compute stream
    and a communication stream), the scheduler can overlap their execution, preventing
    tasks from competing for resources and hiding communication latency by running them
    in parallel with functions from other micro-batches.

    Args:
        layer: The transformer layer to build callables for.

    Returns:
        A tuple containing:
        - forward_funcs: List of callable functions for the layer
        - backward_dw: Dict of weight gradient functions for the layer
    """

    is_moe = isinstance(layer.mlp, MoELayer)
    enable_deepep = (
        layer.config.moe_token_dispatcher_type == "flex"
        and layer.config.moe_flex_dispatcher_backend == "deepep"
    )
    enable_hybridep = (
        layer.config.moe_token_dispatcher_type == "flex"
        and layer.config.moe_flex_dispatcher_backend == "hybridep"
    )
    is_alltoall_dispatcher = (
        is_moe and layer.config.moe_token_dispatcher_type == "alltoall"
    )

    def submodule_attn_forward(node: ScheduleNode, hidden_states: torch.Tensor):
        """
        Performs same attnention forward logic as GPT Model.
        """
        attention_mask = node.chunk_state.attention_mask
        rotary_pos_emb = node.chunk_state.rotary_pos_emb
        packed_seq_params = node.chunk_state.packed_seq_params
        rotary_pos_cos = node.chunk_state.rotary_pos_cos
        rotary_pos_sin = node.chunk_state.rotary_pos_sin
        sequence_len_offset = node.chunk_state.sequence_len_offset

        if layer.a2a_overlap_attn_recompute:
            def custom_forward(hidden_states, attention_mask, rotary_pos_emb):
                output_, _ = layer._forward_attention(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    rotary_pos_emb=rotary_pos_emb,
                    rotary_pos_cos=rotary_pos_cos,
                    rotary_pos_sin=rotary_pos_sin,
                    packed_seq_params=packed_seq_params,
                    sequence_len_offset=sequence_len_offset
                )
                return output_    

            hidden_states = tensor_parallel.checkpoint(
                    custom_forward, False, hidden_states, attention_mask, rotary_pos_emb)                        
        else:
            hidden_states, _ = layer._forward_attention(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset
            )
        if (
            "dispatched_input" in layer.config.offload_tensors
            or "pre_mlp_layernorm_output" in layer.config.offload_tensors
        ):
            hidden_states = fine_grained_offloading_group_start(hidden_states, name="dispatched-pre_mlp_layernorm")

        return hidden_states

    def submodule_post_attn_forward(node: ScheduleNode, hidden_states: torch.Tensor):
        """
        Run forward pass for computations between attention and dispatch:
            pre mlp layernorm->router->dispatch preprocess
        """
        if layer.a2a_overlap_post_attn_recompute:
            metadata_holder = {}
            def custom_forward(hidden_states):
                pre_mlp_layernorm_output = layer.pre_mlp_layernorm(hidden_states)
                local_tokens, probs, metadata_holder['metadata'], _ = (
                    layer.mlp.router_and_preprocess(pre_mlp_layernorm_output)
                )
                return pre_mlp_layernorm_output, local_tokens, probs  

            pre_mlp_layernorm_output, local_tokens, probs  = tensor_parallel.checkpoint(
                    custom_forward, False, hidden_states)
            metadata = metadata_holder['metadata']

        else:
            if layer.offload_mlp_norm:
                hidden_states = fine_grained_offloading_group_start(hidden_states, name="mlp_norm")
            if layer.recompute_pre_mlp_layernorm:
                layer.pre_mlp_norm_checkpoint = tensor_parallel.CheckpointWithoutOutput()
                with get_fine_grained_offloading_context(layer.offload_mlp_norm):
                    pre_mlp_layernorm_output = layer.pre_mlp_norm_checkpoint.checkpoint(
                        layer.pre_mlp_layernorm, hidden_states
                    )
            else:
                with get_fine_grained_offloading_context(layer.offload_mlp_norm):
                    pre_mlp_layernorm_output = layer.pre_mlp_layernorm(hidden_states)

            local_tokens, probs, metadata, _ = layer.mlp.router_and_preprocess(
                pre_mlp_layernorm_output
            )

        node.layer_state.dispatch_metadata = metadata

        # Save token_dispatcher attributes to per-microbatch layer_state to protect against
        # recompute corruption when f_layer == b_layer in combined 1F1B schedule
        # (occurs at the middle layer when chunk has odd number of layers).
        # These attributes are used in combine_postprocess for unpermute and view operations.
        node.layer_state.hidden_shape = metadata.hidden_shape
        # hidden_shape_before_permute and reversed_local_input_permutation_mapping are only
        # used in AlltoAll dispatcher's combine_postprocess (unpermute). AllGather uses them
        # in combine_preprocess which runs before post_combine, and Flex uses a different
        # attribute (reversed_mapping_for_combine). So we only save them for alltoall.
        if is_alltoall_dispatcher:
            node.layer_state.hidden_shape_before_permute = (
                metadata.hidden_shape_before_permute
            )
            # reversed_local_input_permutation_mapping is used as indices in unpermute.
            # It's an index tensor that doesn't require grad, so we save it directly
            # without using node.detach() to avoid adding it to the backward graph.
            node.layer_state.reversed_local_input_permutation_mapping = (
                metadata.reversed_local_input_permutation_mapping
            )

        # Detach here for mlp_bda residual connection
        node.layer_state.residual = node.detach(hidden_states)
        if layer.mlp.use_shared_expert and not layer.mlp.shared_expert_overlap:
            # Detach here for shared expert connection
            node.layer_state.pre_mlp_layernorm_output = node.detach(pre_mlp_layernorm_output)

        return local_tokens, probs

    def submodule_dispatch_forward(
        node: ScheduleNode, local_tokens: torch.Tensor, probs: torch.Tensor
    ):
        """
        Dispatches tokens to the experts based on the router output.
        """
        metadata = node.layer_state.dispatch_metadata
        if enable_deepep or enable_hybridep:
            # update token_probs to be the detached version, prevents
            # backward graph from connecting to attn submodule.
            # NOTE: DeepEP/HybridEP managers now read probs from `metadata`
            # (moved off `_comm_manager` by the MoE load-balance refactor),
            # so the detached probs must be written onto `metadata`.
            metadata.token_probs = probs

        dispatched_tokens, dispatched_probs = layer.mlp.dispatch(local_tokens, probs, metadata)
        node.layer_state.dispatched_probs = node.detach(dispatched_probs)
        return dispatched_tokens

    def submodule_moe_forward(
        node: ScheduleNode, dispatched_tokens: torch.Tensor
    ):
        """
        Run forward pass for computations between dispatch and combine:
            post dispatch->experts->combine preprocess
        """
        shared_expert_output = None
        dispatched_probs = node.layer_state.dispatched_probs
        metadata = node.layer_state.dispatch_metadata
        if enable_deepep or enable_hybridep:
            # update dispatched_probs to be detached version, prevents
            # backward graph from connecting to dispatch submodule.
            # NOTE: probs now live on `metadata` (see submodule_dispatch_forward).
            metadata.dispatched_probs = dispatched_probs

        pre_mlp_layernorm_output = getattr(node.layer_state, 'pre_mlp_layernorm_output', None)

        dispatched_input, tokens_per_expert, permuted_probs = layer.mlp.pre_routed_experts_compute(
            dispatched_tokens, dispatched_probs, metadata)

        if layer.a2a_overlap_mlp_recompute:
            def custom_forward(dispatched_input, tokens_per_expert, permuted_probs, pre_mlp_layernorm_output):
                shared_expert_output = layer.mlp.shared_experts_compute(pre_mlp_layernorm_output)
                expert_output, mlp_bias = layer.mlp.routed_experts_compute(
                    dispatched_input, tokens_per_expert, permuted_probs
                )
                return expert_output, shared_expert_output, mlp_bias

            maybe_set_offload_tag('dispatched_input', dispatched_input, layer.config)
            maybe_set_offload_tag('pre_mlp_layernorm_output', pre_mlp_layernorm_output, layer.config)
            with get_fine_grained_offloading_context(
                "dispatched_input" in layer.config.offload_tensors
                or "pre_mlp_layernorm_output" in layer.config.offload_tensors
            ):
                expert_output, shared_expert_output, mlp_bias = tensor_parallel.checkpoint(
                    custom_forward, False, dispatched_input, tokens_per_expert, permuted_probs, pre_mlp_layernorm_output
                )     
        else:
            shared_expert_output = layer.mlp.shared_experts_compute(pre_mlp_layernorm_output)
            expert_output, mlp_bias = layer.mlp.routed_experts_compute(
                dispatched_input, tokens_per_expert, permuted_probs
            )   

        expert_output = layer.mlp.post_routed_experts_compute(expert_output, metadata)

        if layer.recompute_pre_mlp_layernorm:
            # discard the output of the pre-mlp layernorm and register the recompute
            # as a gradient hook of expert_output
            layer.pre_mlp_norm_checkpoint.discard_output_and_register_recompute(expert_output)

        if (
            "dispatched_input" in layer.config.offload_tensors
            or "pre_mlp_layernorm_output" in layer.config.offload_tensors
        ):
            expert_output = fine_grained_offloading_group_commit(
                expert_output,
                name="dispatched-pre_mlp_layernorm",
                forced_released_tensors=[pre_mlp_layernorm_output],
            )
        # release tensor reference after use
        node.layer_state.dispatched_probs = None
        node.layer_state.pre_mlp_layernorm_output = None
        if shared_expert_output is not None:
        # Save shared_expert_output to layer state for later use in post_combine
            node.layer_state.shared_expert_output = node.detach(shared_expert_output)
        return expert_output

    def submodule_combine_forward(
        node: ScheduleNode, output: torch.Tensor
    ):
        """
        Triggers token combine communication.
        This communication can be overlapped with computation from another microbatch.
        """
        metadata = node.layer_state.dispatch_metadata
        output = layer.mlp.combine(output, metadata)
        return output

    def submodule_post_combine_forward(
        node: ScheduleNode, output: torch.Tensor
    ):
        """
        Post-processes combined output and completes the transformer layer computation.
        Adds shared expert output and performs bias-dropout-add operation.
        """
        residual = node.layer_state.residual
        shared_expert_output = getattr(node.layer_state, 'shared_expert_output', None)
        metadata = node.layer_state.dispatch_metadata

        # Restore token_dispatcher attributes from per-microbatch layer_state before
        # combine_postprocess, to avoid corruption when backward recompute of another
        # microbatch overwrites token_dispatcher attributes (happens when f_layer == b_layer
        # in combined 1F1B).
        saved_hidden_shape = getattr(node.layer_state, 'hidden_shape', None)
        if saved_hidden_shape is not None:
            metadata.hidden_shape = saved_hidden_shape
        # Only restore alltoall-specific attributes when using alltoall dispatcher.
        if is_alltoall_dispatcher:
            saved_hidden_shape_before_permute = getattr(
                node.layer_state, 'hidden_shape_before_permute', None
            )
            saved_reversed_local_input_permutation_mapping = getattr(
                node.layer_state, 'reversed_local_input_permutation_mapping', None
            )
            if saved_hidden_shape_before_permute is not None:
                metadata.hidden_shape_before_permute = saved_hidden_shape_before_permute
            if saved_reversed_local_input_permutation_mapping is not None:
                metadata.reversed_local_input_permutation_mapping = (
                    saved_reversed_local_input_permutation_mapping
                )
            # Release the index tensor reference early to allow GC before _release_state()
            node.layer_state.reversed_local_input_permutation_mapping = None
        
        # Post-process combine and add shared expert output
        output = layer.mlp.post_combine(output, metadata, shared_expert_output)
        mlp_output_with_bias = (output, None)

        with layer.bias_dropout_add_exec_handler():
            hidden_states = layer.mlp_bda(layer.training, layer.config.bias_dropout_fusion)(
                mlp_output_with_bias, residual, layer.hidden_dropout
            )
        if layer.offload_mlp_norm:
            (hidden_states,) = fine_grained_offloading_group_commit(
                hidden_states, name="mlp_norm", forced_released_tensors=[residual]
            )
        output = make_viewless_tensor(
            inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
        )

        # Need to record residual to comm stream, since it's created on comp stream
        node.layer_state.residual.record_stream(torch.cuda.current_stream())

        # release tensor references after use
        if shared_expert_output is not None:
            shared_expert_output.untyped_storage().resize_(0)
        node.layer_state.residual = None
        node.layer_state.shared_expert_output = None
        node.layer_state.dispatch_metadata = None

        # final layer norm from decoder
        final_layernorm = node.chunk_state.model.foundation_model.decoder.final_layernorm
        if not node.is_mtp and final_layernorm and node.is_last_layer:
            output = final_layernorm(output)
            output = make_viewless_tensor(inp=output, requires_grad=True, keep_graph=True)

        return output
    
    def submodule_deepstack_forward_wrapper(_deepstack_process: Callable):
        """
        Adds deepstack_visual_embeds to the transformer layer output.
        """
        def submodule_deepstack_forward(node: ScheduleNode, output: torch.Tensor):
        
            deepstack_visual_embeds = node.chunk_state.deepstack_visual_embeds
            if deepstack_visual_embeds is None:
                return output
            visual_pos_masks = node.chunk_state.visual_pos_masks

            output = _deepstack_process(
                output.clone(),
                visual_pos_masks,
                deepstack_visual_embeds[node.layer_idx].detach(),
            )

            return output

        return submodule_deepstack_forward

    def mlp_wrapper(node: ScheduleNode, *args, **kwargs):
        """Wrapper for Dense forward."""
        return layer._forward_mlp(*args, **kwargs)

    def raise_not_implemented(*args):
        """Raise NotImplementedError for Dense layer."""
        raise NotImplementedError("This callable is not implemented for Dense layer.")

    # Build forward and backward callable functions
    attn_func = submodule_attn_forward
    post_attn_func = submodule_post_attn_forward if is_moe else raise_not_implemented
    dispatch_func = submodule_dispatch_forward if is_moe else raise_not_implemented
    mlp_func = submodule_moe_forward if is_moe else mlp_wrapper
    combine_func = submodule_combine_forward if is_moe else raise_not_implemented
    post_combine_func = submodule_post_combine_forward if is_moe else raise_not_implemented
    deepstack_func = submodule_deepstack_forward_wrapper

    forward_funcs = [
        attn_func, post_attn_func, dispatch_func, mlp_func, combine_func, post_combine_func, None, deepstack_func
    ]
    backward_dw = {"attn": layer.self_attention, "mlp": layer.mlp}
    return forward_funcs, backward_dw


def build_mtp_layer_callables(layer):
    """Callables for multi-token prediction layer nodes.

    This class contains the callable functions for different types of
    multi-token prediction layer nodes (attention, MLP, etc.)
    """

    forward_funcs, backward_dw = build_transformer_layer_callables(layer.transformer_layer)
    attn_forward, post_attn_forward, dispatch_forward, mlp_forward, combine_forward, post_combine_forward, _, _ = (
        forward_funcs
    )
    is_moe = isinstance(layer.transformer_layer.mlp, MoELayer)
    assert is_moe, "MTP layer in a2a overlap only supports MoE layer for now."

    def submodule_mtp_attn_forward(node, hidden_states):
        # MTP Block Preprocess
        if node.is_first_layer:
            offset = get_mtp_layer_offset(layer.config, node.chunk_state.model.vp_stage)
            node.chunk_state.mtp_hidden_states = list(torch.chunk(hidden_states, 1 + offset, dim=0))
            hidden_states = node.chunk_state.mtp_hidden_states[offset]

        model = node.chunk_state.model
        embedding = model.foundation_model.embedding if hasattr(model, 'foundation_model') else model.embedding
        input_ids, position_ids, decoder_input, hidden_states = layer._get_embeddings(
            input_ids=node.chunk_state.input_ids,
            position_ids=node.chunk_state.position_ids,
            embedding=embedding,
            hidden_states=hidden_states,
        )
        node.chunk_state.input_ids = input_ids
        node.chunk_state.position_ids = position_ids

        # MTP Layer Preprocess
        # norm, linear projection and transformer
        assert (
            node.chunk_state.context is None
        ), "multi token prediction + cross attention is not yet supported."

        if layer.config.sequence_parallel:
            rng_context = tensor_parallel.get_cuda_rng_tracker().fork()
        else:
            rng_context = nullcontext()

        # fp8 context is added in 1f1b schedule, so we don't need to add it here
        with rng_context:
            hidden_states = layer._concat_embeddings(hidden_states, decoder_input)
            return attn_forward(node, hidden_states)

    def submodule_mtp_postprocess_forward(node, hidden_states):
        hidden_states = layer._postprocess(hidden_states)
        node.chunk_state.mtp_hidden_states.append(hidden_states)
        if node.is_last_layer:
            hidden_states = torch.cat(node.chunk_state.mtp_hidden_states, dim=0)
            node.chunk_state.mtp_hidden_states = None
        return hidden_states

    def rng_context_wrapper(func, *args, **kwargs):
        """
        Wrapper to add rng context to submodule callables
        """
        if layer.config.sequence_parallel:
            rng_context = tensor_parallel.get_cuda_rng_tracker().fork()
        else:
            rng_context = nullcontext()
        with rng_context:
            return func(*args, **kwargs)

    # Build forward and backward callable functions
    # attn_forward already has rng context, no need to wrap
    attn_func = submodule_mtp_attn_forward
    post_attn_func = partial(rng_context_wrapper, post_attn_forward)
    dispatch_func = partial(rng_context_wrapper, dispatch_forward)
    mlp_func = partial(rng_context_wrapper, mlp_forward)
    combine_func = partial(rng_context_wrapper, combine_forward)
    post_combine_func = partial(rng_context_wrapper, post_combine_forward)
    mtp_post_process_func = submodule_mtp_postprocess_forward

    forward_funcs = [
        attn_func,
        post_attn_func,
        dispatch_func,
        mlp_func,
        combine_func,
        post_combine_func,
        mtp_post_process_func,
        None,
    ]
    backward_dw = {
        "attn": [layer.transformer_layer.self_attention, layer.eh_proj],
        "mlp": layer.transformer_layer.mlp,
    }
    return forward_funcs, backward_dw


def build_layer_callables(layer):
    """
    Builds the callable functions(forward and dw) for the given layer.
    For now, 1f1b overlap only support TransformerLayer and MultiTokenPredictionLayer.

    Args:
        layer: The layer to build callables for.

    Returns:
        forward_funcs: list of callable functions for the layer.
        backward_dw: dict of weight gradient functions for the layer.
    """
    if isinstance(layer, TransformerLayer):
        return build_transformer_layer_callables(layer)
    elif isinstance(layer, MultiTokenPredictionLayer):
        return build_mtp_layer_callables(layer)

    raise ValueError(f"Unsupported layer type: {type(layer)}")
