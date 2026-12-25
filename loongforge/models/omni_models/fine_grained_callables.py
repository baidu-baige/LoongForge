# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified from Megatron-LM under the BSD 3-Clause License.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""Fine-grained callables."""

import weakref
from typing import Callable

import torch

from megatron.core import tensor_parallel
from megatron.core.models.common.fine_grained_callables import (
    build_mtp_layer_callables as build_core_mtp_callables,
)
from megatron.core.models.gpt.fine_grained_callables import (
    build_transformer_layer_callables as build_core_transformer_callables,
)
from megatron.core.pipeline_parallel.utils import ScheduleNode, get_schedule_gradient_edge, make_viewless
from megatron.core.transformer.module import float16_to_fp32
from megatron.core.transformer.multi_token_prediction import (
    MultiTokenPredictionLayer,
)
from megatron.core.transformer.transformer_layer import TransformerLayer
from loongforge.models.foundation.deepstack_pp import unpack_deepstack_pp
from loongforge.models.omni_models.utils import get_inputs_on_this_cp_rank
from loongforge.engines.megatron.encoder_hetero_dp import align_encoder_deepstack, make_encoder_backward_hook
from loongforge.engines.megatron.initialize import mpu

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
        self.visual_outputs = []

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
                inner_group_id = self.inner_group_id
                forward_group_id = self.forward_group_id
                batch_list = self.batch_list

                if inner_group_id == 0:
                    batch_id = model.pg_collection.tp.rank()

                    input_embeds = model.encoder_model.hetero_text_forward(batch_list, model.pg_collection.tp)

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
                        inputs_embeds=input_embeds,
                        enable_encoder_hetero_dp=True,
                    )

                    if getattr(model.encoder_model.config.image_encoder, "deepstack_visual_indexes", None):
                        visual_pos_masks, deepstack_visual_embeds = align_encoder_deepstack(
                            combined_embeddings, visual_pos_masks, deepstack_visual_embeds, model.pg_collection.tp,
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
                    group = model.pg_collection.tp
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

                    combined_embeddings.register_hook(
                        make_encoder_backward_hook(model.vit_contexts, forward_group_id, inner_group_id, group)
                    )

                    if model.config.context_parallel_size > 1:
                        combined_embeddings = get_inputs_on_this_cp_rank(
                        combined_embeddings, packed_seq_params, cp_group=model.pg_collection.cp
                    )

                    if model.config.sequence_parallel:
                        combined_embeddings = tensor_parallel.scatter_to_sequence_parallel_region(combined_embeddings, group=model.pg_collection.tp)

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
                                    tp_id = model.pg_collection.tp.rank()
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

                    group = model.pg_collection.tp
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
                                if offload_mgr.enabled:
                                    offload_mgr.offload(f"grad_{forward_group_id}", grad)
                                    grad = None
                                grad_list[forward_group_id] = grad
                        return hook

                    combined_embeddings.register_hook(
                        full_hetero_dp_grad_hook_factory(group, _offload_mgr)
                    )

                    if model.config.context_parallel_size > 1:
                        combined_embeddings = get_inputs_on_this_cp_rank(
                        combined_embeddings, packed_seq_params, cp_group=model.pg_collection.cp
                    )

                    if model.config.sequence_parallel:
                        combined_embeddings = tensor_parallel.scatter_to_sequence_parallel_region(combined_embeddings, group=model.pg_collection.tp)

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
                    position_ids=position_ids,
                    image_inputs=image_inputs,
                    video_inputs=video_inputs,
                    inference_params=inference_params,
                )

                if model.config.context_parallel_size > 1:
                    combined_embeddings = get_inputs_on_this_cp_rank(
                        combined_embeddings, packed_seq_params, cp_group=model.pg_collection.cp
                    )

                if model.config.sequence_parallel:
                    combined_embeddings = tensor_parallel.scatter_to_sequence_parallel_region(combined_embeddings, group=model.pg_collection.tp)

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

        # Separate schedule nodes share these leaves. Propagate their gradients
        # together with the main embedding gradient to the common encoder graph.
        self.chunk_state.deepstack_increments = {}
        if self.chunk_state.deepstack_input_indices:
            self.chunk_state.deepstack_pipeline_input = decoder_input
            decoder_input, increments = unpack_deepstack_pp(
                decoder_input, len(self.chunk_state.deepstack_input_indices)
            )
            self.chunk_state.deepstack_increments = {
                index: self._save_visual_output(value)
                for index, value in zip(self.chunk_state.deepstack_input_indices, increments, strict=True)
            }
        if deepstack_visual_embeds is not None:
            deepstack_visual_embeds = [self._save_visual_output(value) for value in deepstack_visual_embeds]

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


    def _save_visual_output(self, value):
        if value is None or not value.requires_grad:
            return value
        leaf = make_viewless(value).detach().requires_grad_(True)
        self.visual_outputs.append((get_schedule_gradient_edge(value), leaf))
        return leaf

    def default_backward_func(self, outputs, output_grad):
        for edge, leaf in self.visual_outputs:
            if leaf.grad is not None:
                outputs += (edge,)
                output_grad += (leaf.grad,)
        self.visual_outputs.clear()
        return super().default_backward_func(outputs, output_grad)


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
        self.deepstack_index = extra_args.get("deepstack_index")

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
    """Use Megatron's language layer segments and retain Omni's DeepStack step."""
    core_functions, core_backward = build_core_transformer_callables(layer)
    pre_dispatch, dispatch, mlp, combine, _ = core_functions

    def submodule_deepstack_forward_wrapper(_deepstack_process: Callable):
        """
        Adds deepstack_visual_embeds to the transformer layer output.
        """
        def submodule_deepstack_forward(node: ScheduleNode, output: torch.Tensor):
        
            state = node.chunk_state
            index = node.deepstack_index
            increment = state.deepstack_increments.get(index)
            if increment is not None:
                output = output + increment
            elif state.deepstack_visual_embeds is not None and index < len(state.deepstack_visual_embeds):
                output = _deepstack_process(
                    output, state.visual_pos_masks, state.deepstack_visual_embeds[index],
                )
            if node.is_last_layer and state.model.decoder.final_layernorm is not None:
                output = state.model.decoder.final_layernorm(output)
            return output

        return submodule_deepstack_forward

    forward_funcs = [pre_dispatch, None, dispatch, mlp, combine, None, None, submodule_deepstack_forward_wrapper]
    backward_dw = {"attn": core_backward["pre_dispatch_computation"], "mlp": core_backward["mlp"]}
    return forward_funcs, backward_dw


def build_mtp_layer_callables(layer):
    """Adapt Megatron's MTP segments to Omni's schedule nodes."""
    core_functions, core_backward = build_core_mtp_callables(layer)
    pre_dispatch, dispatch, mlp, combine, postprocess = core_functions
    forward_funcs = [pre_dispatch, None, dispatch, mlp, combine, None, postprocess, None]
    backward_dw = {"attn": core_backward["pre_dispatch_computation"], "mlp": core_backward["mlp"]}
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
