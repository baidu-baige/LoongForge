# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified from Megatron-LM under the BSD 3-Clause License.
# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Language Transformer Block"""

import logging
from contextlib import nullcontext
from typing import Optional, Union

import torch
from torch import Tensor

from megatron.core import tensor_parallel
from megatron.core.enums import Fp8Recipe
from megatron.core.fp4_utils import get_fp4_context
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.fusions.fused_layer_norm import FusedLayerNorm
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.chunkpipe import get_decoder_chunk
from megatron.core.transformer.experimental_attention_variant.dsa import (
    dsa_index_share_carrier_scope,
    get_current_dsa_index_share_carrier,
)
from megatron.core.transformer.hyper_connection import HyperConnectionModule, learned_output_contract
from megatron.core.utils import (
    WrappedTensor,
    deprecate_inference_params,
    get_pg_rank,
    make_viewless_tensor,
)
from megatron.core.transformer.transformer_block import (
    TransformerBlock as MegatronTransformerBlock,
)
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset
from .deepstack_pp import (
    check_deepstack_pp_config,
    dense_deepstack_increment,
    pack_deepstack_pp,
    unpack_deepstack_pp,
)

try:
    import transformer_engine.pytorch as te  # pylint: disable=unused-import

    HAVE_TE = True
except ImportError:
    HAVE_TE = False

try:
    import apex  # pylint: disable=unused-import

    HAVE_APEX = True
except ImportError:
    HAVE_APEX = False

get_cpu_offload_context = None
te_checkpoint = None

if HAVE_TE:
    from megatron.core.extensions.transformer_engine import (
        TENorm,
        te_checkpoint,
    )

    LayerNormImpl = TENorm

elif HAVE_APEX:
    LayerNormImpl = FusedLayerNorm

else:
    from megatron.core.transformer.torch_norm import WrappedTorchNorm

    LayerNormImpl = WrappedTorchNorm


logger = logging.getLogger(__name__)


class _LearnedContraction(torch.nn.Module):
    """Keep LoongForge's checkpoint keys for Megatron's learned contraction."""

    def __init__(self, config):
        super().__init__()
        self.streams = config.mhc_num_residual_streams
        self.eps = config.layernorm_epsilon
        self.hc_head_fn = torch.nn.Parameter(torch.randn(self.streams, self.streams * config.hidden_size))
        self.hc_head_base = torch.nn.Parameter(torch.zeros(self.streams))
        self.hc_head_scale = torch.nn.Parameter(torch.ones(1))
        torch.nn.init.xavier_uniform_(self.hc_head_fn)
        for parameter in self.parameters():
            if config.sequence_parallel:
                parameter.sequence_parallel = True
            elif config.tensor_model_parallel_size > 1:
                parameter.average_gradients_across_tp_domain = True

    def forward(self, hidden_states: Tensor) -> Tensor:
        return learned_output_contract(
            hidden_states, self.hc_head_fn, self.hc_head_base, self.hc_head_scale, self.streams, self.eps
        )


class TransformerBlock(MegatronTransformerBlock):
    """Language Transformer Class."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.config.enable_mhc_connections and self.has_final_layernorm_in_this_stage():
            self.head_hyper_connection = _LearnedContraction(self.config)
        self._deepstack_feature_count = 0
        if getattr(self.config, "pipeline_model_parallel_size", 1) > 1:
            from loongforge.engines.megatron import get_model_config

            model_config = get_model_config()
            image_config = getattr(model_config, "image_encoder", None)
            indexes = getattr(image_config, "deepstack_visual_indexes", None)
            self._deepstack_feature_count = len(indexes) if indexes is not None else 0
        self._deepstack_pp_enabled = self._deepstack_feature_count > 0

    def forward(
        self,
        hidden_states: Union[Tensor, WrappedTensor],
        attention_mask: Optional[Tensor],
        context: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
        rotary_pos_emb: Optional[Tensor] = None,
        rotary_pos_cos: Optional[Tensor] = None,
        rotary_pos_sin: Optional[Tensor] = None,
        rotary_pos_cos_sin: Optional[Tensor] = None,
        attention_bias: Optional[Tensor] = None,
        inference_context: Optional[BaseInferenceContext] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[Tensor] = None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        dynamic_inference_decode_only: Optional[bool] = None,
        **kwargs,
    ):
        """
        Perform the forward pass through the transformer block.

        This method handles the core computation of the transformer, including
        self-attention, optional cross-attention, and feed-forward operations.

        Args:
            hidden_states (Union[Tensor, WrappedTensor]): Input tensor of shape [s, b, h]
                where s is the sequence length, b is the batch size, and h is the hidden size.
                Can be passed as a WrappedTensor during inference to avoid an obsolete
                reference in the calling function.
            attention_mask (Tensor): Boolean tensor of shape [1, 1, s, s] for masking
                self-attention.
            context (Tensor, optional): Context tensor for cross-attention.
            context_mask (Tensor, optional): Mask for cross-attention context
            rotary_pos_emb (Tensor, optional): Rotary positional embeddings.
            rotary_pos_cos (Optional[Tensor]): Rotary embedding cosine.
            rotary_pos_sin (Optional[Tensor]): Rotary embedding sine.
            rotary_pos_cos_sin (Optional[Tensor]): Combined rotary embedding cosine and sine.
            Currently used exclusively for inference with dynamic batching and flashinfer RoPE.
            attention_bias (Tensor): Bias tensor for Q * K.T of shape in shape broadcastable
                to [b, num_head, sq, skv], e.g. [1, 1, sq, skv].
                Used as an alternative to apply attention mask for TE cuDNN attention.
            inference_context (BaseInferenceContext, optional): Parameters for inference-time
                optimizations.
            packed_seq_params (PackedSeqParams, optional): Parameters for packed sequence
                processing.
            dynamic_inference_decode_only: Optional[bool]: If true, indicates that the current
                inference context is for decode-only. This args is only used to uniquely
                identify decode and non-decode cuda graph runners in the cuda graph manager.

        Returns:
            Union[Tensor, Tuple[Tensor, Tensor]]: The output hidden states tensor of shape
            [s, b, h], and optionally the updated context tensor if cross-attention is used.
        """

        if (
            (not getattr(self.config, 'enable_chunkpipe', False) or get_decoder_chunk() is not None)
            and not self.config.enable_mhc_connections
            and kwargs.keys() <= {'padding_mask'}
            and not isinstance(packed_seq_params, list)
            and not (self._deepstack_pp_enabled and not self.pre_process)
        ):
            return super().forward(
                hidden_states,
                attention_mask,
                context=context,
                context_mask=context_mask,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                rotary_pos_cos_sin=rotary_pos_cos_sin,
                attention_bias=attention_bias,
                inference_context=inference_context,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                inference_params=inference_params,
                dynamic_inference_decode_only=dynamic_inference_decode_only,
                **kwargs,
            )

        inference_context = deprecate_inference_params(inference_context, inference_params)
        # Remove 'dynamic_inference_decode_only' from kwargs if present
        # this is only used to uniquely identify decode and non-decode cuda graph
        # runners in the cuda graph manager

        # Delete the obsolete reference to the initial input tensor if necessary
        if isinstance(hidden_states, WrappedTensor):
            hidden_states = hidden_states.unwrap()

        if not self.pre_process:
            # See set_input_tensor()
            hidden_states = self.input_tensor

        token_ids = kwargs.get("input_ids")
        if (
            self.config.moe_num_hash_layers > 0
            and self.config.sequence_parallel
            and token_ids is not None
            and token_ids.shape[1] != hidden_states.shape[0]
        ):
            kwargs["input_ids"] = tensor_parallel.scatter_to_sequence_parallel_region(
                token_ids.transpose(0, 1).contiguous(), group=self.pg_collection.tp
            ).transpose(0, 1).contiguous()

        # Viewless tensor.
        # - We only need to create a viewless tensor in the case of micro batch
        #   size (mbs) == 1, since in this case, 'hidden_states.transpose()'
        #   above creates a view tensor, and '.contiguous()' is a pass-through.
        #   For mbs >= 2, '.contiguous()' creates a new tensor, eliminating
        #   the need to make it viewless.
        #
        #   However, we don't explicitly check mbs == 1 here because
        #   make_viewless_tensor() has negligible overhead when its input
        #   is already viewless.
        #
        # - For the 'else' case above, calling make_viewless_tensor() here is
        #   likely redundant, since p2p_communication.py (likely originator)
        #   already creates viewless tensors. That said, make_viewless_tensor()
        #   is called here to be future-proof and corner-case-proof.
        hidden_states = make_viewless_tensor(inp=hidden_states, requires_grad=True, keep_graph=True)

        deepstack_visual_embeds = kwargs.pop('deepstack_visual_embeds', None)
        visual_pos_masks = kwargs.pop('visual_pos_masks', None)
        deepstack_features = {}
        if deepstack_visual_embeds is not None:
            deepstack_features = {
                index: feature
                for index, feature in enumerate(deepstack_visual_embeds)
                if feature is not None
            }
        deepstack_increments = {}
        layer_offset = 0
        if self._deepstack_pp_enabled or deepstack_features or visual_pos_masks is not None:
            pp_group = self.pg_collection.pp if hasattr(self.pg_collection, "pp") else None
            layer_offset = get_transformer_layer_offset(
                self.config, self.vp_stage, get_pg_rank(pp_group)
            )
        valid_feature_count = (
            min(self._deepstack_feature_count, self.config.num_layers)
            if self._deepstack_pp_enabled
            else 0
        )
        if self._deepstack_pp_enabled and not self.pre_process:
            expected_indices = list(range(layer_offset, valid_feature_count))
            if expected_indices:
                hidden_states, increments = unpack_deepstack_pp(
                    hidden_states, len(expected_indices)
                )
                deepstack_increments = dict(zip(expected_indices, increments))
                for index in deepstack_increments:
                    deepstack_features.pop(index, None)
        if deepstack_features and visual_pos_masks is None:
            raise ValueError(
                "deepstack_visual_embeds and visual_pos_masks must be provided together."
            )
        has_deepstack = bool(deepstack_features or deepstack_increments)

        # Expand hidden states for hyper connections at the start of the block
        if self.config.enable_mhc_connections and self.pre_process:
            hidden_states = HyperConnectionModule.input_expand(
                hidden_states, self.config.mhc_num_residual_streams
            )  # [s, b, C] -> [s, b, n*C]

        if self.config.sequence_parallel:
            rng_context = tensor_parallel.get_cuda_rng_tracker().fork()
        else:
            rng_context = nullcontext()

        # If fp8_recipe is delayed, wrap the entire pass with get_fp8_context(),
        # otherwise do nothing extra at the outer level
        # if we are using other fp8 recipes, then the context manager enter&exit are free
        # we can wrap fp8_context within the for loop over layers, so that we can fine-grained
        # control which layer will be fp8 or bf16
        # For FP4: NVFP4BlockScaling doesn't have delayed scaling, always uses inner context
        if self.config.fp8:
            use_outer_quantization_context = self.config.fp8_recipe == Fp8Recipe.delayed
            use_inner_quantization_context = self.config.fp8_recipe != Fp8Recipe.delayed
            outer_quantization_context = (
                get_fp8_context(self.config) if use_outer_quantization_context else nullcontext()
            )
        elif self.config.fp4:
            use_outer_quantization_context = False
            use_inner_quantization_context = True
            outer_quantization_context = nullcontext()
        else:
            # No quantization
            use_outer_quantization_context = False
            use_inner_quantization_context = False
            outer_quantization_context = nullcontext()

        with rng_context, outer_quantization_context:
            # Forward pass.
            if self.config.recompute_granularity == 'full' and self.training:
                hidden_states = self._checkpointed_forward(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    context=context,
                    context_mask=context_mask,
                    rotary_pos_emb=rotary_pos_emb,
                    attention_bias=attention_bias,
                    packed_seq_params=packed_seq_params,
                    use_inner_quantization_context=use_inner_quantization_context,
                    deepstack_features=deepstack_features,
                    deepstack_increments=deepstack_increments,
                    visual_pos_masks=visual_pos_masks,
                    layer_offset=layer_offset,
                    **kwargs,
                )
            else:
                for l_no, layer in enumerate(self.layers):
                    global_layer_idx = layer_offset + l_no
                    # Get appropriate inner quantization context
                    if use_inner_quantization_context:
                        if self.config.fp8:
                            inner_quantization_context = get_fp8_context(
                                self.config, layer.layer_number - 1
                            )
                        elif self.config.fp4:
                            inner_quantization_context = get_fp4_context(
                                self.config, layer.layer_number - 1
                            )
                        else:
                            inner_quantization_context = nullcontext()
                    else:
                        inner_quantization_context = nullcontext()

                    with self.offload_context, inner_quantization_context:
                        hidden_states, context = layer(
                            hidden_states,
                            attention_mask=attention_mask,
                            context=context,
                            context_mask=context_mask,
                            rotary_pos_emb=rotary_pos_emb,
                            rotary_pos_cos=rotary_pos_cos,
                            rotary_pos_sin=rotary_pos_sin,
                            rotary_pos_cos_sin=rotary_pos_cos_sin,
                            attention_bias=attention_bias,
                            inference_context=inference_context,
                            packed_seq_params=(packed_seq_params[l_no] if isinstance(packed_seq_params, list) else packed_seq_params),
                            sequence_len_offset=sequence_len_offset,
                            **kwargs,
                        )
                        
                        # vision deepstack features process
                        if (
                            has_deepstack and
                            global_layer_idx in deepstack_features
                        ):  
                            hidden_states = self._deepstack_process(
                                hidden_states,
                                visual_pos_masks,
                                deepstack_features[global_layer_idx],
                            )
                        if global_layer_idx in deepstack_increments:
                            hidden_states = hidden_states + deepstack_increments[global_layer_idx]

                    if (
                        torch.is_grad_enabled()
                        and self.config.cpu_offloading
                        and self.group_prefetch_offload_commit_async is not None
                    ):
                        hidden_states = self.group_prefetch_offload_commit_async(hidden_states)

        # Contract hyper connections at the end of the block using learned HyperHead
        mhc_multistream = None
        if self.config.enable_mhc_connections and self.has_final_layernorm_in_this_stage():
            # When MTP is enabled, save pre-contraction multi-stream for MTP input.
            if getattr(self.config, 'mtp_num_layers', None) and self.config.mtp_num_layers > 0:
                mhc_multistream = hidden_states
            hidden_states = self.head_hyper_connection(hidden_states)  # [s, b, n*C] -> [s, b, C]
        # Final layer norm.
        if self.final_layernorm is not None:
            hidden_states = self.final_layernorm(hidden_states)
            # TENorm produces a "viewed" tensor. This will result in schedule.py's
            # deallocate_output_tensor() throwing an error, so a viewless tensor is
            # created to prevent this.
            hidden_states = make_viewless_tensor(
                inp=hidden_states, requires_grad=True, keep_graph=True
            )

        # If this TransformerBlock is empty, input and output hidden states will be the same node
        # on the computational graph and will lead to unexpected errors in pipeline schedules.
        if not self.pre_process and len(self.layers) == 0 and not self.final_layernorm:
            hidden_states = hidden_states.clone()

        if self._deepstack_pp_enabled:
            local_end = layer_offset + len(self.layers)
            downstream_indices = list(range(local_end, valid_feature_count))
            if downstream_indices:
                check_deepstack_pp_config(self.config)
                increments = []
                for index in downstream_indices:
                    if index in deepstack_increments:
                        increment = deepstack_increments[index]
                    elif index in deepstack_features and visual_pos_masks is not None:
                        increment = dense_deepstack_increment(
                            hidden_states,
                            visual_pos_masks,
                            deepstack_features[index],
                        )
                    else:
                        increment = hidden_states.new_zeros(hidden_states.shape)
                    increments.append(increment)
                hidden_states = pack_deepstack_pp(hidden_states, increments)

        # When mHC + MTP, return both contracted [s,b,h] and pre-contraction [s,b,n*h]
        if mhc_multistream is not None:
            return hidden_states, mhc_multistream
        return hidden_states
        
    def _checkpointed_forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        context: Tensor,
        context_mask: Tensor,
        rotary_pos_emb: Tensor,
        attention_bias: Tensor,
        packed_seq_params: PackedSeqParams,
        use_inner_quantization_context: bool,
        deepstack_features: Optional[dict[int, Tensor]] = None,
        deepstack_increments: Optional[dict[int, Tensor]] = None,
        visual_pos_masks: Optional[Tensor] = None,
        layer_offset: int = 0,
        **kwargs,
    ):
        """Forward method with activation checkpointing."""
        recompute_num_layers = self.config.get_recompute_num_layers(self.pg_collection.pp)
        index_share_carrier = get_current_dsa_index_share_carrier()
        deepstack_features = deepstack_features or {}
        deepstack_increments = deepstack_increments or {}

        def run_layers(start: int, end: int, use_checkpoint: bool):
            visual_inputs = []
            visual_indices = {}
            for index in range(start, end):
                global_index = layer_offset + index
                if global_index in deepstack_features:
                    visual_indices[index] = (len(visual_inputs), False)
                    visual_inputs.append(deepstack_features[global_index])
                elif global_index in deepstack_increments:
                    visual_indices[index] = (len(visual_inputs), True)
                    visual_inputs.append(deepstack_increments[global_index])

            def custom_forward(
                hidden_states, attention_mask, context, context_mask, rotary_pos_emb, *visual, **_ignored
            ):
                for index in range(start, end):
                    layer = self._get_layer(index)

                    # Get appropriate inner quantization context
                    if use_inner_quantization_context:
                        if self.config.fp8:
                            inner_quantization_context = get_fp8_context(
                                self.config, layer.layer_number - 1
                            )
                        # TODO: check if fp4 is supported in this case
                        elif self.config.fp4:
                            inner_quantization_context = get_fp4_context(
                                self.config, layer.layer_number - 1
                            )
                        else:
                            inner_quantization_context = nullcontext()
                    else:
                        inner_quantization_context = nullcontext()

                    with inner_quantization_context, dsa_index_share_carrier_scope(index_share_carrier):
                        hidden_states, context = layer(
                            hidden_states,
                            attention_mask=attention_mask,
                            context=context,
                            context_mask=context_mask,
                            rotary_pos_emb=rotary_pos_emb,
                            attention_bias=attention_bias,
                            inference_context=None,
                            packed_seq_params=(
                                packed_seq_params[index] if isinstance(packed_seq_params, list) else packed_seq_params
                            ),
                            **kwargs,
                        )
                        if index in visual_indices:
                            value_idx, is_dense = visual_indices[index]
                            if is_dense:
                                hidden_states = hidden_states + visual[value_idx]
                            else:
                                hidden_states = self._deepstack_process(
                                    hidden_states, visual_pos_masks, visual[value_idx]
                                )
                return hidden_states, context

            inputs = (hidden_states, attention_mask, context, context_mask, rotary_pos_emb, *visual_inputs)
            if not use_checkpoint:
                return custom_forward(*inputs)
            if self.config.fp8 or self.config.fp4:
                return te_checkpoint(
                    custom_forward,
                    self.config.distribute_saved_activations,
                    tensor_parallel.random.get_cuda_rng_tracker,
                    self.pg_collection.tp,
                    *inputs,
                    **kwargs,
                )
            return tensor_parallel.checkpoint(custom_forward, self.config.distribute_saved_activations, *inputs)

        if self.config.recompute_method == 'uniform':
            for start in range(0, self.num_layers_per_pipeline_rank, recompute_num_layers):
                end = min(start + recompute_num_layers, self.num_layers_per_pipeline_rank)
                hidden_states, context = run_layers(start, end, True)
        elif self.config.recompute_method == 'block':
            recompute_skip_num_layers = 0
            for layer_idx in range(self.num_layers_per_pipeline_rank):
                # Reentrant checkpointing needs an input that requires gradients.
                if (self.config.fp8 or self.config.fp4) and not hidden_states.requires_grad:
                    recompute_skip_num_layers += 1
                use_checkpoint = (
                    recompute_skip_num_layers <= layer_idx < recompute_skip_num_layers + recompute_num_layers
                )
                hidden_states, context = run_layers(layer_idx, layer_idx + 1, use_checkpoint)
        else:
            raise ValueError("Invalid activation recompute method.")

        return hidden_states

    def _deepstack_process(
        self, hidden_states: torch.Tensor, visual_pos_masks: torch.Tensor, visual_embeds: torch.Tensor
    ):
        visual_pos_masks = visual_pos_masks.to(hidden_states.device)
        visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
        if self.config.sequence_parallel:
            hidden_states = tensor_parallel.gather_from_sequence_parallel_region(hidden_states)
        output = hidden_states.clone()
        output[visual_pos_masks, :] = hidden_states[visual_pos_masks, :] + visual_embeds
        hidden_states = output
        if self.config.sequence_parallel:
            hidden_states = tensor_parallel.scatter_to_sequence_parallel_region(hidden_states)  
        return hidden_states
