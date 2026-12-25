# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified from Megatron-LM under the BSD 3-Clause License.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""Model chunk schedule plan."""
from contextlib import nullcontext
from typing import Optional, Dict

import os
import torch
from torch import Tensor

from megatron.core.enums import Fp8Recipe
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.pipeline_parallel.utils import (
    AbstractSchedulePlan,
    NoopScheduleNode,
    ScheduleNode,
    get_comm_stream,
    get_comp_stream,
)
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset
from megatron.core.utils import get_pg_rank

from loongforge.engines.megatron import get_model_config
from loongforge.models.foundation.deepstack_pp import (
    check_deepstack_pp_config,
    dense_deepstack_increment,
    pack_deepstack_pp,
)


class ModelChunkState:
    """State shared across a model chunk.

    This class holds state that is shared between different components
    of a model chunk, such as input tensors, parameters, and configuration.
    """

    pass


class TransformerLayerSchedulePlan:
    """Schedule the executing plan of the nodes in a transformer/mtp layer.

    This class organizes the sub-modules of a transformer/mtp layer,
    including attention, post attention, MLP, dispatch, combine and
    mtp post process nodes.

    layer (TransformerLayerSchedulePlan)
    ├── attn (TransformerLayerNode): attention module
    ├── post_attn (TransformerLayerNode): layernorm -> router -> dispatch preprocess
    ├── moe_dispatch (TransformerLayerNode): dispatch All2All
    ├── mlp (TransformerLayerNode): mlp module
    ├── moe_combine (TransformerLayerNode): combine All2All
    ├── post_combine (TransformerLayerNode): combine post process -> mlp_bda
    └── mtp_post_process (PostProcessNode): mtp post process

    Note that MTP layer has the same operation and execution order with TransformerLayer regarding
    post_attn, moe_dispatch, mlp, moe_combine, but contains extra operations in attn and
    mtp_post_process:
    * mtp.attn wraps around transformer_layer.attn with extra norm, proj and embedding operations.
    * mtp.mtp_post_process contains output_layer, mtp loss operations, whereas
      transformer_layer.mtp_post_process is empty.
    """

    attn = None
    post_attn = None
    moe_dispatch = None
    mlp = None
    moe_combine = None
    post_combine = None
    deepstack = None
    mtp_post_process = None

    def __init__(self, layer, event, chunk_state, comp_stream, comm_stream, extra_args={}):
        """Initializes a transformer layer schedule plan.

        Args:
            layer (TransformerLayer):
                split a transformer layer into multiple nodes for fine-grained scheduling.
            event (torch.cuda.Event):
                record CUDA event across multiple nodes on different streams for synchronization.
            chunk_state (ModelChunkState): model state shared in the model chunk.
            comp_stream (torch.cuda.Stream): CUDA stream for computation.
            comm_stream (torch.cuda.Stream): CUDA stream for communication.
            extra_args (dict): extra arguments for the layer.

        The event and chunk_state are binded to the TransformerModelChunkSchedulePlan
        and shared across all layers in the model chunk.
        """
        from .fine_grained_callables import TransformerLayerState

        self.layer_state = TransformerLayerState()
        self.chunk_state = chunk_state
        self.layer = layer
        self.event = event
        self.comp_stream = comp_stream
        self.comm_stream = comm_stream

        # get callable nodes for transformer/mtp layer
        self._build_callable_nodes(event, comp_stream, comm_stream, extra_args)

    def _build_callable_nodes(self, event, comp_stream, comm_stream, extra_args):
        """
        Builds the callable nodes for the transformer/mtp layer:
            attn, post_attn, mlp, moe_dispatch and moe_combine, and mtp_post_process.
        """
        from .fine_grained_callables import (
            TransformerLayerNode,
            build_layer_callables,
        )
        from megatron.core.transformer.moe.moe_layer import MoELayer
        from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionLayer

        # build the forward and backward callables for the transformer/mtp layer
        fwd_callables, bwd_dw_callable_map = build_layer_callables(self.layer)

        # get flags for latter use
        is_mtp = isinstance(self.layer, MultiTokenPredictionLayer)
        is_moe = (
            isinstance(self.layer.mtp_model_layer.mlp, MoELayer)
            if is_mtp
            else isinstance(self.layer.mlp, MoELayer)
        )
        enable_deepep = (
            self.layer.config.moe_token_dispatcher_type == "flex"
            and self.layer.config.moe_flex_dispatcher_backend == "deepep"
        )
        enable_hybridep = (
            self.layer.config.moe_token_dispatcher_type == "flex"
            and self.layer.config.moe_flex_dispatcher_backend == "hybridep"
        )
        deepstack_handler = extra_args.pop("deepstack_handler")
        extra_args["enable_deepep"] = enable_deepep
        extra_args["enable_hybridep"] = enable_hybridep
        extra_args["is_moe"] = is_moe
        extra_args["delay_wgrad_compute"] = self.layer.config.delay_wgrad_compute
        extra_args["is_mtp"] = is_mtp

        # wrapper to help create TransformerLayerNode
        def create_node(stream, module, name):
            if module is None:
                return NoopScheduleNode()
            bwd_dw_callables = bwd_dw_callable_map.get(name, None)
            return TransformerLayerNode(
                stream,
                event,
                self.layer_state,
                self.chunk_state,
                module,
                name=name,
                bwd_dw_callables=bwd_dw_callables,
                extra_args=(
                    dict(extra_args, is_last_layer=False)
                    if name == "moe_combine" and deepstack_handler is not None
                    else extra_args
                ),
            )

        (
            attn_module,
            post_attn_module,
            moe_dispatch_module,
            mlp_module,
            moe_combine_module,
            post_combine_module,
            mtp_post_process_module,
            deepstack_module_wrapper
        ) = fwd_callables

        # Create nodes for different operations in the layer
        # Each node type has a predefined name that determines its memory strategy
        self.attn = create_node(comp_stream, attn_module, "attn")
        self.mlp = create_node(comp_stream, mlp_module, "mlp")
        if is_moe:
            self.post_attn = create_node(comp_stream, post_attn_module, "post_attn")
            self.moe_dispatch = create_node(comm_stream, moe_dispatch_module, "moe_dispatch")
            self.moe_combine = create_node(comm_stream, moe_combine_module, "moe_combine")
            self.post_combine = create_node(comp_stream, post_combine_module, "post_combine")
        else:
            self.post_attn = NoopScheduleNode()
            self.moe_dispatch = NoopScheduleNode()
            self.moe_combine = NoopScheduleNode()
            self.post_combine = NoopScheduleNode()

        if is_mtp:
            self.mtp_post_process = create_node(
                comp_stream, mtp_post_process_module, "mtp_post_process"
            )
        else:
            self.mtp_post_process = NoopScheduleNode()

        if deepstack_handler is not None:
            self.deepstack = create_node(comp_stream, deepstack_module_wrapper(deepstack_handler), "deepstack")
        else:
            self.deepstack = NoopScheduleNode()

    def get_fp8_context(self):
        """
        Get the fp8 context for the transformer layer.
        """
        use_inner_fp8_context = (
            self.layer.config.fp8 and self.layer.config.fp8_recipe != Fp8Recipe.delayed
        )
        return (
            get_fp8_context(self.layer.config, self.layer.layer_number - 1)
            if use_inner_fp8_context
            else nullcontext()
        )

    @staticmethod
    def run(
        f_layer, 
        b_layer, 
        f_input=None, 
        b_grad=None, 
        is_last_layer_in_bwd=False,
        early_comm_launch=False,
    ):
        """Schedule one-forward-one-backward operations for a single transformer layer.

        This function interleaves forward and backward operations, overlapping the communications
        (dispatch or combine) of one with the computations (att or mlp) of the other
        to maximize parallelism and efficiency.

        Two execution modes are supported, controlled by CUDA_DEVICE_MAX_CONNECTIONS:

        1) CUDA_DEVICE_MAX_CONNECTIONS = 1 (early_comm_launch=False):

        When f_layer and b_layer are not None, forward and backward pass are overlapped as follows:
        comm_stream: combine_bwd            | dispatch_fwd->dispatch_bwd  | combine_fwd
        comp_stream: attn_fwd->post_attn_fwd| mlp_bwd->mlp_bwd_dw->mlp_fwd| post_attn_bwd->attn_bwd
        For MTP, mtp_post_process_fwd is executed after the combine_fwd in the comp_stream,
        and mtp_post_process_bwd is executed before the combine_bwd in the comp_stream.

        2) CUDA_DEVICE_MAX_CONNECTIONS = 32 (early_comm_launch = True):

        In this mode, CUDA allows more concurrent kernel launches.
        To better handle the operator sparsity at the beginning of the MLP backward phase,
        the launch of MLP backward is moved ahead of the dispatch forward,
        so as to improve overlap with forward computation and communication.

        Args:
            f_layer (TransformerLayerSchedulePlan): Forward layer (for current microbatch)
            b_layer (TransformerLayerSchedulePlan): Backward layer (for previous microbatch)
            f_input (Tensor): Input for forward computation
            b_grad (Tensor): Gradient for backward computation
            is_last_layer_in_bwd (bool):
                Whether the current layer is the last layer in the backward pass.
            early_comm_launch (bool):
                Enable fine-grained communication / computation overlap
        Returns:
            Functions or values for next iteration's computation
        """

        if b_layer is not None:
            b_grad = b_layer.mtp_post_process.backward(b_grad)
            b_grad = b_layer.deepstack.backward(b_grad)
            b_grad = b_layer.post_combine.backward(b_grad)
            b_grad = b_layer.moe_combine.backward(b_grad)

        if f_layer is not None:
            with f_layer.get_fp8_context():
                f_input = f_layer.attn.forward(f_input)
                f_input = f_layer.post_attn.forward(f_input)

        if early_comm_launch:
            if f_layer is not None:
                with f_layer.get_fp8_context():
                    f_input = f_layer.moe_dispatch.forward(f_input)

        if b_layer is not None:
            with b_layer.get_fp8_context():
                b_grad = b_layer.mlp.backward(b_grad)

        if not early_comm_launch:
            if f_layer is not None:
                with f_layer.get_fp8_context():
                    f_input = f_layer.moe_dispatch.forward(f_input)

        if b_layer is not None:
            b_grad = b_layer.moe_dispatch.backward(b_grad)

        if f_layer is not None:
            with f_layer.get_fp8_context():
                f_input = f_layer.mlp.forward(f_input)

        if f_layer is not None:
            with f_layer.get_fp8_context():
                f_input = f_layer.moe_combine.forward(f_input)

        if b_layer is not None:
            b_layer.mlp.backward_dw()
            b_grad = b_layer.post_attn.backward(b_grad)

        if f_layer is not None:
            with f_layer.get_fp8_context():
                f_input = f_layer.post_combine.forward(f_input)
                f_input = f_layer.deepstack.forward(f_input)
                f_input = f_layer.mtp_post_process.forward(f_input)

        # Delay the last attn_bwd in backward pass
        # for overlapping with the p2p comm            
        if b_layer is not None and not is_last_layer_in_bwd:
            with b_layer.get_fp8_context():
                b_grad = b_layer.attn.backward(b_grad)

        # Delay the last attn_dw in backward pass (attn_dw of the first layer)
        # for overlapping with the p2p comm
        if b_layer is not None and not is_last_layer_in_bwd:
            b_layer.attn.backward_dw()

        return f_input, b_grad


class TransformerModelChunkSchedulePlan(AbstractSchedulePlan):
    """Schedule the executing plan of the sub-modules in a model chunk sub-modules.

    This class organizes the computation nodes for a model chunk,
    including preprocessing, transformer layers, and postprocessing.

    TransformerModelChunkSchedulePlan
    ├── pre_process: PreProcessNode
    ├── layers: List[TransformerLayerSchedulePlan]
    │   ├── layer[0]: TransformerLayerSchedulePlan
    │   ├── layer[1]: TransformerLayerSchedulePlan
    │   └── ...
    └── post_process: PostProcessNode
    """

    def __init__(
        self,
        model,
        image_inputs: Optional[Dict[str, torch.Tensor]] = None,
        video_inputs: Optional[Dict[str, torch.Tensor]] = None,
        audio_inputs: Optional[Dict[str, torch.Tensor]] = None,
        *,
        input_ids: Tensor,
        position_ids: Tensor,
        attention_mask: Tensor,
        decoder_input: Tensor = None,
        labels: Tensor = None,
        packed_seq_params=None,
        extra_block_kwargs=None,
        runtime_gather_output: Optional[bool] = None,
        loss_mask: Optional[Tensor] = None,
        enable_encoder_hetero_dp: bool = False,
        batch_list=None,
        forward_group_id: Optional[int] = None,
        inner_group_id: Optional[int] = None,
        enable_full_hetero_dp: bool = False,
    ):
        """Initialize the schedule plan of all Transformer layers' sub-modules.

        This function creates a schedule plan for a model chunk, including
        preprocessing, transformer layers, and postprocessing.

        Args:
            model: The model to build a schedule plan for.
            image_inputs: Image inputs.
            video_inputs: Video inputs.
            audio_inputs: Audio inputs.
            input_ids: Input token IDs.
            position_ids: Position IDs.
            attention_mask: Attention mask.
            decoder_input: Decoder input tensor.
            labels: Labels for loss computation.
            packed_seq_params: Parameters for packed sequences.
            extra_block_kwargs: Additional keyword arguments for blocks.
            runtime_gather_output: Whether to gather output at runtime.
            loss_mask (torch.Tensor): Used to mask out some portions of the loss

        Returns:
            The model chunk schedule plan.
        """
        from .fine_grained_callables import PostProcessNode, PreProcessNode

        self._model_chunk_state = ModelChunkState()
        self._transformer_layers = []
        self._event = torch.cuda.Event()
        self.pre_process = None
        self.post_process = None
        self.vp_stage = model.vp_stage

        comp_stream = get_comp_stream()
        comm_stream = get_comm_stream()

        # save the inputs of model.forward() to ModelChunkState
        self._model_chunk_state.image_inputs = image_inputs
        self._model_chunk_state.video_inputs = video_inputs
        self._model_chunk_state.audio_inputs = audio_inputs
        self._model_chunk_state.input_ids = input_ids
        self._model_chunk_state.position_ids = position_ids
        self._model_chunk_state.attention_mask = attention_mask
        self._model_chunk_state.padding_mask = None
        self._model_chunk_state.decoder_input = decoder_input
        self._model_chunk_state.labels = labels
        self._model_chunk_state.mtp_hidden_states = None
        self._model_chunk_state.loss_mask = loss_mask
        self._model_chunk_state.packed_seq_params = packed_seq_params
        self._model_chunk_state.extra_block_kwargs = extra_block_kwargs
        self._model_chunk_state.runtime_gather_output = runtime_gather_output
        self._model_chunk_state.context = None
        self._model_chunk_state.context_mask = None
        self._model_chunk_state.attention_bias = None

        # build preprocess
        self.pre_process = PreProcessNode(
            model, self._model_chunk_state, self._event, comp_stream,
            enable_encoder_hetero_dp=enable_encoder_hetero_dp,
            batch_list=batch_list,
            forward_group_id=forward_group_id,
            inner_group_id=inner_group_id,
            enable_full_hetero_dp=enable_full_hetero_dp,
        )

        image_config = getattr(get_model_config(), "image_encoder", None)
        indexes = getattr(image_config, "deepstack_visual_indexes", None) or ()

        # if has foundation, use foundation as model
        if hasattr(model, "foundation_model"):
            model = model.foundation_model
        self._model_chunk_state.model = model
        self._layer_offset = get_transformer_layer_offset(
            model.config, self.vp_stage, get_pg_rank(model.decoder.pg_collection.pp)
        )
        self._deepstack_count = min(len(indexes), model.config.num_layers)
        self.state.deepstack_input_indices = (
            range(self._layer_offset, self._deepstack_count) if not model.pre_process else ()
        )
        self._deepstack_output_indices = range(
            self._layer_offset + len(model.decoder.layers), self._deepstack_count
        )
        self.pack_deepstack = None
        if self.state.deepstack_input_indices or self._deepstack_output_indices:
            check_deepstack_pp_config(model.config)
        if self._deepstack_output_indices:
            self.pack_deepstack = ScheduleNode(
                self._pack_deepstack, comp_stream, self.event, name="deepstack_pack",
            )

        # build layer schedule plan for each layer.
        # The methods to obtain layers are different for MTP so we need the other build plan for
        # MTP. Also, this can help annotate MTP layer so that it can know where MTP is.
        self._build_layer_schedule_plan(model, model.decoder, comp_stream, comm_stream)
        self._build_layer_schedule_plan(model, getattr(model, "mtp", None), comp_stream, comm_stream)

        # build post process
        if model.post_process:
            self.post_process = PostProcessNode(
                model, self._model_chunk_state, self._event, comp_stream
            )

    def _build_layer_schedule_plan(self, model, module, comp_stream, comm_stream):
        if module is None:
            return
        num_layers = len(module.layers)
        for layer_idx in range(num_layers):
            deepstack_index = self._layer_offset + layer_idx
            deepstack_handler = (
                model.decoder._deepstack_process
                if module is model.decoder and deepstack_index < self._deepstack_count
                else None
            )
            extra_args = {
                "layer_idx": layer_idx,
                "deepstack_index": deepstack_index,
                "is_first_layer": layer_idx == 0,
                "is_last_layer": layer_idx == num_layers - 1,
                "deepstack_handler": deepstack_handler,
            }
            layer_plan = TransformerLayerSchedulePlan(
                module.layers[layer_idx],
                self.event,
                self.state,
                comp_stream,
                comm_stream,
                extra_args,
            )
            self._transformer_layers.append(layer_plan)

    def _pack_deepstack(self, hidden_states):
        state = self.state
        increments = []
        for index in self._deepstack_output_indices:
            value = state.deepstack_increments.get(index)
            if value is None:
                if state.deepstack_visual_embeds is None or index >= len(state.deepstack_visual_embeds):
                    value = hidden_states.new_zeros(hidden_states.shape)
                else:
                    value = dense_deepstack_increment(
                        hidden_states, state.visual_pos_masks, state.deepstack_visual_embeds[index],
                    )
            increments.append(value)
        return pack_deepstack_pp(hidden_states, increments)

    @property
    def event(self):
        """Gets the CUDA event for synchronization."""
        return self._event

    def record_current_stream(self):
        """Records the current CUDA stream in the event."""
        stream = torch.cuda.current_stream()
        self.event.record(stream)

    def wait_current_stream(self):
        """Waits for the event to complete on the current CUDA stream."""
        stream = torch.cuda.current_stream()
        self.event.wait(stream)

    def get_layer(self, i):
        """Gets the transformer layer at the specified index."""
        assert i < self.num_layers()
        return self._transformer_layers[i]

    def num_layers(self):
        """Gets the number of transformer layers."""
        return len(self._transformer_layers)

    @property
    def state(self):
        """Gets the model chunk state."""
        return self._model_chunk_state

    def release_state(self):
        """Release reference, this helps avoid memory leak."""
        self._model_chunk_state.model = None
        self.pre_process.model_chunk_state = None
        self.pack_deepstack = None
        self.pre_process = None

        if self.post_process is not None:
            self.post_process.model_chunk_state = None
            self.post_process = None

    @staticmethod
    def run(
        f_schedule_plan,
        b_schedule_plan,
        b_grad=None,
        pre_forward=None,
        pre_backward=None,
        post_forward=None,
        post_backward=None,
    ):
        """Model Chunk level 1f1b fine-grained scheduler.

        This function schedules the forward and backward passes for a model chunk,
        which interleaves forward and backward function of multiple Transformer layers
        within a model chunk, and this is needed to overlap the submodules between the individual
        forward and backward functions.

        Assume there are 4 layers in the given model chunk:
        Phase 0: p2p_comm_sync -> forward_preprocess -> p2p_comm_sync -> backward_postprocess
        Phase 1: forward_layer[0] + backward_layer[3], overlapped execution by schedule_layer_1f1b
        Phase 2: forward_layer[1] + backward_layer[2], overlapped execution by schedule_layer_1f1b
        Phase 3: forward_layer[2] + backward_layer[1], overlapped execution by schedule_layer_1f1b
        Phase 4: forward_layer[3] + backward_layer[0], overlapped execution by schedule_layer_1f1b
        Phase 5: send_forward_recv_backward -> send_backward_recv_forward
        Phase 6: backward_dw of the first layer -> forward_postprocess -> backward_preprocess

        Args:
            f_schedule_plan (TransformerModelChunkSchedulePlan): The forward schedule plan
            b_schedule_plan (TransformerModelChunkSchedulePlan): The backward schedule plan
            b_grad (Tensor or None): The gradient of the loss function
            pre_forward (callable or None): The function to call before the forward pass
            pre_backward (callable or None): The function to call before the backward pass
            post_forward (callable or None): The function to call after the forward pass
            post_backward (callable or None): The function to call after the backward pass
        Returns:
            The output of the forward pass.
        """
        f_input = None
        if f_schedule_plan:
            # pp output send/receive sync
            if pre_forward is not None:
                pre_forward(f_schedule_plan.vp_stage)
            f_schedule_plan.record_current_stream()
            f_input = f_schedule_plan.pre_process.forward()

        if b_schedule_plan:
            b_schedule_plan.record_current_stream()
            assert b_grad is not None
            if pre_backward is not None:
                pre_backward(b_schedule_plan.vp_stage)
                b_schedule_plan.record_current_stream()

            if b_schedule_plan.post_process is not None:
                b_grad = b_schedule_plan.post_process.backward(b_grad)
            if b_schedule_plan.pack_deepstack is not None:
                b_grad = b_schedule_plan.pack_deepstack.backward(b_grad)

        f_num_layers = f_schedule_plan.num_layers() if f_schedule_plan is not None else 0
        b_num_layers = b_schedule_plan.num_layers() if b_schedule_plan is not None else 0
        overlapped_layers = min(f_num_layers, b_num_layers)
        early_comm_launch = os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS") == "1"

        # combined forward and backward pass for overlapped layers
        for i in range(overlapped_layers):
            f_layer = f_schedule_plan.get_layer(i)
            b_layer = b_schedule_plan.get_layer(b_num_layers - 1 - i)
            torch.cuda.nvtx.range_push(f"layer_{i}f-layer_{b_num_layers - 1 - i}b")
            f_input, b_grad = TransformerLayerSchedulePlan.run(
                f_layer,
                b_layer,
                f_input=f_input,
                b_grad=b_grad,
                is_last_layer_in_bwd=(i == b_num_layers - 1),
                early_comm_launch=early_comm_launch,
            )
            torch.cuda.nvtx.range_pop()

        # backward pass for the remaining layers
        for i in range(overlapped_layers, b_num_layers):
            b_layer = b_schedule_plan.get_layer(b_num_layers - 1 - i)
            torch.cuda.nvtx.range_push(f"layer_{b_num_layers - 1 - i}b")
            _, b_grad = TransformerLayerSchedulePlan.run(
                None,
                b_layer,
                b_grad=b_grad,
                is_last_layer_in_bwd=(i == b_num_layers - 1),
                early_comm_launch=early_comm_launch,
            )
            torch.cuda.nvtx.range_pop()

        # forward pass for the remaining layers
        for i in range(overlapped_layers, f_num_layers):
            f_layer = f_schedule_plan.get_layer(i)
            torch.cuda.nvtx.range_push(f"layer_{i}f")
            f_input, _ = TransformerLayerSchedulePlan.run(
                f_layer,
                None,
                f_input=f_input,
                early_comm_launch=early_comm_launch,
            )
            torch.cuda.nvtx.range_pop()

        if f_schedule_plan is not None and f_schedule_plan.pack_deepstack is not None:
            f_input = f_schedule_plan.pack_deepstack.forward(f_input)

        if f_schedule_plan is not None and post_forward is not None:
            # post_forward()/send_forward_recv_forward() is running in the communication stream,
            # so the p2p comm could be overlapped with the attn backward
            with torch.cuda.stream(get_comm_stream()):
                f_schedule_plan.wait_current_stream()
                post_forward(f_input, f_schedule_plan.vp_stage)

        # Delay the last attn_bwd in backward pass
        # for overlapping with the p2p comm
        if b_num_layers > 0:
            with b_layer.get_fp8_context():
                b_grad = b_schedule_plan.get_layer(0).attn.backward(b_grad)

        # post_backward()/send_backward_recv_backward() is running in the computation stream,
        # so the p2p comm could be overlapped with the wgrad of attn backward
        if b_schedule_plan is not None and post_backward is not None:
            if b_schedule_plan.state.deepstack_input_indices:
                b_schedule_plan.pre_process.backward(b_grad)
                b_grad = b_schedule_plan.state.deepstack_pipeline_input.grad
            b_schedule_plan.wait_current_stream()
            post_backward(b_grad, b_schedule_plan.vp_stage)

        # Delay the last attn_dw in backward pass (attn_dw of the first layer)
        # for overlapping with the p2p comm
        if b_num_layers > 0:
            b_schedule_plan.get_layer(0).attn.backward_dw()

        # post process forward
        if f_schedule_plan is not None and f_schedule_plan.post_process is not None:
            f_input = f_schedule_plan.post_process.forward(f_input)
        # pre process backward
        if b_schedule_plan is not None and not (
            post_backward is not None and b_schedule_plan.state.deepstack_input_indices
        ):
            b_schedule_plan.pre_process.backward(b_grad)

        if f_schedule_plan:
            f_schedule_plan.wait_current_stream()
        if b_schedule_plan:
            b_schedule_plan.wait_current_stream()

        # Release reference as early as possible, this helps avoid memory leak.
        if b_schedule_plan is not None:
            b_schedule_plan.release_state()

        return f_input
