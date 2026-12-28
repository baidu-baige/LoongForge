# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Orchestrate the execution flow of encoder -> foundation -> decoder"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor
from .omni_encoder_model import OmniEncoderModel
from loongforge.data.dp_balance.vit_balance import all_ranks_have_vit_inputs
from .utils import get_inputs_on_this_cp_rank
from transformers.models.auto.modeling_auto import AutoModel
from loongforge.models.common import BaseMegatronModule, BaseModelConfig
from loongforge.models.foundation import register_foundation_model
from megatron.core import InferenceParams, tensor_parallel
from megatron.core.process_groups_config import MultiModuleProcessGroupCollection
from loongforge.engines.megatron import get_args
from loongforge.engines.megatron.encoder_hetero_dp import align_encoder_deepstack, make_encoder_backward_hook
from loongforge.engines.megatron.initialize import mpu

class OmniCombinationModel(BaseMegatronModule):
    """Omni multimodal combination model"""
    def __init__(
        self,
        config: BaseModelConfig,
        language_vocab_size: int,
        language_max_sequence_length: int,
        allow_missing_adapter_checkpoint: bool = False,
        parallel_output: bool = True,
        language_position_embedding_type: str = "rope",
        language_rotary_percent: float = 1.0,
        pre_process: bool = True,
        post_process: bool = True,
        add_encoder: bool = True,
        add_decoder: bool = True,
        language_rotary_base: int = 1000000,
        language_rope_scaling: bool = False,
        language_rope_scaling_factor: float = 8.0,
        language_rotary_dtype=torch.float32,
        fp16_lm_cross_entropy: bool = False,
        share_embeddings_and_output_weights: bool = True,
        seq_len_interpolation_factor: float = None,
        scatter_embedding_sequence_parallel=False,
        vp_stage: Optional[int] = None,
        *,
        module_process_groups: MultiModuleProcessGroupCollection,
    ) -> None:
        super().__init__(config.foundation)
        self.pre_process = pre_process
        self.post_process = post_process
        self.add_encoder = add_encoder
        self.add_decoder = add_decoder
        self.module_process_groups = module_process_groups
        self.pg_collection = module_process_groups.get_language_model_collection()

        if config.image_encoder is not None and add_encoder:
            self.encoder_model = OmniEncoderModel(
                config,
                vocab_size=language_vocab_size,
                max_sequence_length=language_max_sequence_length,
                position_embedding_type=language_position_embedding_type,
                scatter_embedding_sequence_parallel=scatter_embedding_sequence_parallel,
                allow_missing_adapter_checkpoint=allow_missing_adapter_checkpoint,
                vp_stage=vp_stage,
                module_process_groups=module_process_groups,
            )
            self.vit_contexts = {}
        else:
            self.encoder_model = None

        if config.foundation is not None and add_decoder:
            # TODO: remove this dependency?
            config.foundation.padded_vocab_size = language_vocab_size
            config.foundation.max_position_embeddings = language_max_sequence_length
            config.foundation.position_embedding_type = language_position_embedding_type
            config.foundation.rotary_percent = language_rotary_percent
            config.foundation.rotary_base = language_rotary_base
            config.foundation.use_rope_scaling = language_rope_scaling
            config.foundation.rope_scaling_factor = language_rope_scaling_factor
            config.foundation.rotary_seq_len_interpolation_factor = seq_len_interpolation_factor
            config.foundation.untie_embeddings_and_output_weights = not share_embeddings_and_output_weights
            config.foundation.fp16_lm_cross_entropy = fp16_lm_cross_entropy
            register_foundation_model(config.foundation)
            self.foundation_model = AutoModel.from_config(
                config.foundation,  
                pre_process=self.pre_process,
                post_process=self.post_process,
                parallel_output=parallel_output,
                scatter_embedding_sequence_parallel=scatter_embedding_sequence_parallel,
                language_embedding=self.encoder_model.text_encoder if add_encoder else None,
                rotary_dtype=language_rotary_dtype,
                vp_stage=vp_stage,
                pg_collection=self.pg_collection,
            )
        else:
            raise ValueError(
                "OmniCombinationModel requires a foundation_config to initialize foundation_model."
            )

        self.share_embeddings_and_output_weights = (
            self.foundation_model.share_embeddings_and_output_weights
        )
        
    @property
    def decoder(self):
        """Return the language decoder for Megatron's layer schedule."""
        return self.foundation_model.decoder

    def shared_embedding_or_output_weight(self):
        """Get shared embedding or output weight from foundation model.
        This is a convenience method to surface the language model's word embeddings, which is
        necessary for `finalize_model_grads._allreduce_word_embedding_grads`.
        """
        if self.add_decoder:
            return self.foundation_model.shared_embedding_or_output_weight()
        return None

    def set_input_embeddings(
        self, inputs: Dict[str, Any]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Skip encoder and use input values directly for foundation + decoder models."""
        input_embeds = inputs.get("inputs_embeds")
        decoder_inputs = inputs.get("decoder_inputs", {})

        if input_embeds is None:
            raise ValueError("In offline mode, `inputs_embeds` must be provided.")

        return input_embeds, decoder_inputs

    def set_input_tensor(self, input_tensor) -> None:
        """Set input tensor for the model"""
        # This is usually handled in schedules.py but some inference code still
        # gives us non-lists or None
        if not isinstance(input_tensor, list):
            input_tensor = [input_tensor]
        assert len(input_tensor) == 1, "input_tensor should only be length 1 for llava"

        if self.add_encoder and self.add_decoder:
            if self.pre_process:
                self.encoder_model.set_input_tensor(input_tensor[0])
            else:
                self.foundation_model.set_input_tensor(input_tensor[0])
        elif self.add_encoder:
            self.encoder_model.set_input_tensor(input_tensor[0])
        elif self.pre_process:
            self.encoder_hidden_state = input_tensor[0]  # TODO: Handle encoder hidden state
        else:
            self.foundation_model.set_input_tensor(input_tensor[0])

    def set_output_embeddings(self, inputs: Dict[str, Any]) -> torch.Tensor:
        """Skip foundation model and use input values directly for decoder model."""
        output_embeddings = inputs.get("output_embeddings")

        if output_embeddings is None:
            raise ValueError("In offline mode, `output_embeddings` must be provided.")

        return output_embeddings

    def get_modality(self):
        """Get input/output modality types of the current model"""
        input_modality = self.encoder.modality
        output_modality = self.decoder.modality
        return {"input": input_modality, "output": output_modality}

    def prepare_inputs_for_generation(
        self, input_ids: Optional[torch.LongTensor] = None
    ):
        """Prepare inputs for generation process"""
        pass

    def generate_multimodal(self, hidden_states):
        """Generate multimodal data"""
        pass

    def preprocess_for_fine_grained_offloading(self):
        """Preprocess for fine-grained activation offloading."""
        self.foundation_model.preprocess_for_fine_grained_offloading()

    def hetero_dp_get_tensor_shape(
        self, group, src, local_rank, forward_group_id=None, tensor_name=None,
        idx=None, local_tensor=None
    ):
        """Broadcast the shape of a tensor from src rank to all ranks in the group.

        If local_tensor is provided it is used directly; otherwise the tensor is
        looked up from vit_contexts[forward_group_id][tensor_name] (with optional
        indexed access via idx).  Non-src ranks only need local_tensor for its
        ndim so that they can allocate a zero-filled shape buffer of the right
        length before the broadcast.
        """
        if local_tensor is None:
            local_tensor = self.vit_contexts[forward_group_id][tensor_name]
            if idx is not None:
                local_tensor = local_tensor[idx]
        if local_rank == src:
            shape = torch.tensor(local_tensor.shape, dtype=torch.long, device=local_tensor.device)
        else:
            shape = torch.zeros(local_tensor.dim(), dtype=torch.long, device=local_tensor.device)

        torch.distributed.broadcast(shape, group=group, src=src)

        return shape

    def hetero_dp_get_tensor(
        self, group, src, local_rank, forward_group_id=None, tensor_name=None,
        shape=None, needs_grad=True, idx=None, local_tensor=None
    ):
        """Broadcast a tensor from src rank to all ranks in the group.

        If local_tensor is provided it is used directly; otherwise the tensor is
        looked up from vit_contexts[forward_group_id][tensor_name] (with optional
        indexed access via idx).  Non-src ranks only need local_tensor for its
        dtype so that they can allocate a correctly-typed zero buffer before the
        broadcast.
        """
        if local_tensor is None:
            local_tensor = self.vit_contexts[forward_group_id][tensor_name]
            if idx is not None:
                local_tensor = local_tensor[idx]
        if local_rank == src:
            tensor = local_tensor.detach()
        else:
            tensor = local_tensor.new_zeros(tuple(shape.tolist()))

        if needs_grad:
            tensor.requires_grad_(needs_grad)

        if tensor.numel():
            torch.distributed.broadcast(tensor, group=group, src=src)

        return tensor

    def forward(
        self,
        image_inputs: Optional[Dict[str, torch.Tensor]] = None,
        video_inputs: Optional[Dict[str, torch.Tensor]] = None,
        audio_inputs: Optional[Dict[str, torch.Tensor]] = None,
        *,
        input_ids: Optional[torch.LongTensor],
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        packed_seq_params=None,
        labels: Optional[torch.LongTensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        inference_params: InferenceParams = None,
        visual_pos_masks: Optional[list[Tensor]] = None,
        deepstack_visual_embeds: Optional[list[Tensor]] = None,
        enable_encoder_hetero_dp: bool = False,
        batch_list: Optional[list] = None,
        forward_group_id: Optional[int] = None,
        inner_group_id: Optional[int] = None,
        enable_full_hetero_dp: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Forward pass supporting multiple execution paths.

        Execution paths:
            1. Full path: encoder -> foundation -> decoder
            2. Offline encoder: use preprocessed inputs_embeds
            3. Offline foundation model: use preprocessed output_embeddings
            4. Decoder only: freeze encoder and foundation
        """
        # Only the per-document loss accepts independent source graphs.
        packed_sources = None
        balance_vit = False
        if (
            batch_list is not None
            and inner_group_id is not None
            and batch_list[inner_group_id].get("step_document_count") is not None
            and self.pre_process and self.post_process
        ):
            # Balance the entire image batch before splitting the decoder.
            # A single-image document cannot benefit from redistribution.
            balance_vit = get_args().use_vit_dp_balance and self.add_encoder
            split_args = dict(
                video_inputs=video_inputs,
                audio_inputs=audio_inputs,
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                packed_seq_params=packed_seq_params,
                labels=labels,
                loss_mask=loss_mask,
                inference_params=inference_params,
                visual_pos_masks=visual_pos_masks,
                deepstack_visual_embeds=deepstack_visual_embeds,
                enable_encoder_hetero_dp=enable_encoder_hetero_dp,
                enable_full_hetero_dp=enable_full_hetero_dp,
                extra_kwargs=kwargs,
            )
            vision = getattr(self.encoder_model, "image_encoder", None) if balance_vit else None
            if (
                hasattr(vision, "encode_individual_images")
                and vision.training and torch.is_grad_enabled()
                and not vision.config.freeze
                and not (get_args().use_torch_fsdp2 or get_args().use_megatron_fsdp)
                and vision.config.recompute_granularity == "full"
                and not (vision.config.hidden_dropout or vision.config.attention_dropout)
                and not (vision.config.fp8 or vision.config.fp4)
            ):
                sources = self._split_packed_sources(image_inputs=image_inputs, **split_args)
                # Every rank must take the same collective path, even with mixed or
                # single-document batches. Only one image per document can be
                # dispatched independently without changing its GEMM shapes.
                eligible = bool(sources) and all(
                    src["image_inputs"] is not None
                    and src["image_inputs"]["image_grid_thw"].size(0) == 1
                    for src in sources
                )
                if all_ranks_have_vit_inputs(input_ids, eligible):
                    self.encoder_model.balance_packed_images(image_inputs, sources)
                    packed_sources = sources
                    balance_vit = False
            if packed_sources is None:
                packed_sources = self._split_packed_sources(
                    image_inputs=None if balance_vit else image_inputs, **split_args
                )
        if packed_sources is not None and not balance_vit:
            outputs = []
            for source in packed_sources:
                output = self.forward(
                    image_inputs=source["image_inputs"],
                    video_inputs=None,
                    audio_inputs=None,
                    input_ids=source["input_ids"],
                    position_ids=source["position_ids"],
                    attention_mask=source["attention_mask"],
                    packed_seq_params=None,
                    labels=source["labels"],
                    loss_mask=source["loss_mask"],
                    inference_params=None,
                    visual_pos_masks=None,
                    deepstack_visual_embeds=None,
                    enable_encoder_hetero_dp=False,
                    batch_list=None,
                    forward_group_id=None,
                    inner_group_id=None,
                    enable_full_hetero_dp=False,
                )
                if hasattr(output, "loss") and output.loss is not None:
                    output = output.loss
                assert torch.is_tensor(output)
                outputs.append(output)
            return outputs

        if self.config.fine_grained_activation_offloading:
            self.preprocess_for_fine_grained_offloading()

        use_inference_kv_cache = (
            inference_params is not None
            and "image_tokens_count" in inference_params.key_value_memory_dict
        )
        if use_inference_kv_cache:
            vision_embeddings = None
        elif self.add_encoder:
            if not enable_encoder_hetero_dp and not enable_full_hetero_dp:
                combined_embeddings, decode_input, visual_pos_masks, deepstack_visual_embeds = self.encoder_model(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    image_inputs=image_inputs,
                    video_inputs=video_inputs,
                    inference_params=inference_params,
                    enable_encoder_hetero_dp=enable_encoder_hetero_dp,
                    packed_seq_params=packed_seq_params,
                )

                if self.config.context_parallel_size > 1:
                    combined_embeddings = get_inputs_on_this_cp_rank(
                        combined_embeddings, packed_seq_params, cp_group=self.pg_collection.cp
                    )

                if self.config.sequence_parallel:
                    combined_embeddings = tensor_parallel.scatter_to_sequence_parallel_region(combined_embeddings, group=self.pg_collection.tp)
                    # `scatter_to_sequence_parallel_region` returns a view into
                    # `combined_embeddings`, which keeps the full-seq tensor (and the
                    # text/vision embeddings merged into it) alive until the view is
                    # freed. Clone to let the full-seq tensor be garbage collected.
                    if self.config.clone_scatter_output_in_embedding:
                        combined_embeddings = combined_embeddings.clone()
            elif enable_encoder_hetero_dp and inner_group_id == 0:
                batch_id = self.pg_collection.tp.rank()

                input_embeds = self.encoder_model.hetero_text_forward(batch_list, self.pg_collection.tp)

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

                combined_embeddings, decode_input, visual_pos_masks, deepstack_visual_embeds = self.encoder_model(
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
                    enable_encoder_hetero_dp=enable_encoder_hetero_dp,
                    packed_seq_params=local_packed_seq_params,
                )

                if getattr(self.encoder_model.config.image_encoder, "deepstack_visual_indexes", None):
                    visual_pos_masks, deepstack_visual_embeds = align_encoder_deepstack(
                        combined_embeddings, visual_pos_masks, deepstack_visual_embeds, self.pg_collection.tp,
                    )
                self.vit_contexts.setdefault(forward_group_id, {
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
        if not self.pre_process:
            combined_embeddings = None

        if self.add_encoder and mpu.is_pipeline_first_stage() and enable_encoder_hetero_dp:
            group = self.pg_collection.tp
            src = torch.distributed.get_global_rank(group, inner_group_id)
            local_rank = torch.distributed.get_rank()

            # combined_embeddings communication
            shape = self.hetero_dp_get_tensor_shape(group, src, local_rank, forward_group_id, "local_embedding")
            combined_embeddings = self.hetero_dp_get_tensor(
                group, src, local_rank, forward_group_id, 
                "local_embedding", shape
            )

            combined_embeddings.register_hook(
                make_encoder_backward_hook(self.vit_contexts, forward_group_id, inner_group_id, group)
            )

            if self.config.context_parallel_size > 1:
                combined_embeddings = get_inputs_on_this_cp_rank(
                        combined_embeddings, packed_seq_params, cp_group=self.pg_collection.cp
                    )

            if self.config.sequence_parallel:
                combined_embeddings = tensor_parallel.scatter_to_sequence_parallel_region(combined_embeddings, group=self.pg_collection.tp)
                # See the comment at the primary-path scatter call above: clone to
                # break the view so the full-seq tensor can be garbage collected.
                if self.config.clone_scatter_output_in_embedding:
                    combined_embeddings = combined_embeddings.clone()

            # visual positional encoding communication
            if self.vit_contexts[forward_group_id]["local_visual_pos_masks"] is not None:
                shape = self.hetero_dp_get_tensor_shape(
                    group, src, local_rank, 
                    forward_group_id, "local_visual_pos_masks"
                )
                visual_pos_masks = self.hetero_dp_get_tensor(
                    group, src, local_rank, forward_group_id, 
                    "local_visual_pos_masks", shape, needs_grad=False
                )

            if self.vit_contexts[forward_group_id]["local_deepstack_visual_embeds"] is not None:
                len_deepstack_visual_embeds = len(self.vit_contexts[forward_group_id]["local_deepstack_visual_embeds"])
                shape = self.hetero_dp_get_tensor_shape(
                    group, src, local_rank, forward_group_id, 
                    "local_deepstack_visual_embeds", idx=0
                )
                deepstack_visual_embeds = []
                for i in range(len_deepstack_visual_embeds):
                    tmp_deepstack_visual_embeds = self.hetero_dp_get_tensor(
                        group, src, local_rank, forward_group_id, 
                        "local_deepstack_visual_embeds", shape, idx=i
                    )
                    
                    def deepstack_visual_embeds_grad_hook_factory(forward_group_id, inner_group_id, vit_contexts, idx):
                        def hook(grad):
                            ctx = vit_contexts[forward_group_id]
                            tp_id = self.pg_collection.tp.rank()
                            if tp_id == inner_group_id:
                                ctx["local_deepstack_visual_embeds_grads"][idx] = grad.clone()
                                
                        return hook

                    tmp_deepstack_visual_embeds.register_hook(
                        deepstack_visual_embeds_grad_hook_factory(forward_group_id, 
                                                                inner_group_id, 
                                                                self.vit_contexts,
                                                                i
                        )
                    )
                    deepstack_visual_embeds.append(tmp_deepstack_visual_embeds)

        if self.add_encoder and mpu.is_pipeline_first_stage() and enable_full_hetero_dp:
            from loongforge.engines.megatron.full_hetero_cpu_offload import get_cpu_offload_manager
            from loongforge.training.vlm.pretrain_vlm import (
                get_grad_list, get_embedding_list,
                get_visual_pos_masks_list, get_deepstack_visual_embeds_list,
                get_deepstack_grad_list,
            )
            from loongforge.engines.megatron.initialize import get_model_size
            group = self.pg_collection.tp
            src_rank = torch.distributed.get_global_rank(group, 0)
            local_rank = torch.distributed.get_rank()

            embedding_list = get_embedding_list()
            visual_pos_masks_list = get_visual_pos_masks_list()
            deepstack_visual_embeds_list = get_deepstack_visual_embeds_list()
            model_size = get_model_size()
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

            # src rank broadcasts its actual embedding; other ranks supply only a
            # dtype/ndim reference so the helpers can allocate the right buffer.
            ref_tensor = self.vit_contexts[round_num]["local_embedding"]
            local_tensor = embedding_list[round_num][inner_num] if local_rank == src_rank else ref_tensor

            shape = self.hetero_dp_get_tensor_shape(
                group, src_rank, local_rank, local_tensor=local_tensor
            )
            combined_embeddings = self.hetero_dp_get_tensor(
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

            if self.config.context_parallel_size > 1:
                combined_embeddings = get_inputs_on_this_cp_rank(
                        combined_embeddings, packed_seq_params, cp_group=self.pg_collection.cp
                    )

            if self.config.sequence_parallel:
                combined_embeddings = tensor_parallel.scatter_to_sequence_parallel_region(combined_embeddings, group=self.pg_collection.tp)
                # See the comment at the primary-path scatter call above: clone to
                # break the view so the full-seq tensor can be garbage collected.
                if self.config.clone_scatter_output_in_embedding:
                    combined_embeddings = combined_embeddings.clone()

            if self.vit_contexts[round_num]["local_visual_pos_masks"] is not None:
                # Reload visual_pos_masks from CPU if offloaded
                if _offload_mgr.enabled and local_rank == src_rank:
                    from loongforge.engines.megatron.full_hetero_cpu_offload import reload_list_item
                    reload_list_item(
                        _offload_mgr, visual_pos_masks_list[round_num], inner_num,
                        f"vpm_r{round_num}"
                    )

                ref_masks = self.vit_contexts[round_num]["local_visual_pos_masks"]
                local_masks = visual_pos_masks_list[round_num][inner_num] if local_rank == src_rank else ref_masks
                shape = self.hetero_dp_get_tensor_shape(
                    group, src_rank, local_rank, local_tensor=local_masks
                )
                visual_pos_masks = self.hetero_dp_get_tensor(
                    group, src_rank, local_rank, shape=shape,
                    local_tensor=local_masks, needs_grad=False,
                )

            if self.vit_contexts[round_num]["local_deepstack_visual_embeds"] is not None:
                ref_embeds = self.vit_contexts[round_num]["local_deepstack_visual_embeds"]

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
                    shape = self.hetero_dp_get_tensor_shape(
                        group, src_rank, local_rank, local_tensor=local_embed
                    )
                    embed = self.hetero_dp_get_tensor(
                        group, src_rank, local_rank, shape=shape, local_tensor=local_embed,
                    )
                    embed.register_hook(
                        full_hetero_dp_deepstack_grad_hook_factory(group, round_num, inner_num, i)
                    )
                    deepstack_visual_embeds.append(embed)

        if packed_sources is not None:
            # All decoder slices share the same encoder graph. Return one loss
            # tensor so the inverse all-to-all runs exactly once in backward.
            return self._decode_balanced_sources(
                packed_sources, combined_embeddings, visual_pos_masks, deepstack_visual_embeds
            )

        extra_kwargs = {
            "visual_pos_masks": visual_pos_masks,
            "deepstack_visual_embeds": deepstack_visual_embeds,
        }
        kwargs.update(extra_kwargs)
        output = self.foundation_model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            decoder_input=combined_embeddings,
            labels=labels,
            loss_mask=loss_mask,
            # rotary_pos_emb=rotary_pos_emb,
            inference_params=inference_params,
            packed_seq_params=packed_seq_params,
            extra_block_kwargs=kwargs,
        )

        return output

    def _decode_balanced_sources(self, sources, embeddings, visual_mask, deepstack):
        """Decode original documents after the balanced ViT has restored image order."""
        lengths = [source["input_ids"].size(1) for source in sources]
        if visual_mask is not None:
            masks = visual_mask.split(lengths)
            counts = torch.stack([mask.sum() for mask in masks]).tolist()
            layers = [features.split(counts) for features in deepstack]
        outputs = []
        for index, (source, hidden) in enumerate(zip(sources, embeddings.split(lengths), strict=True)):
            has_image = visual_mask is not None and counts[index] > 0
            output = self.foundation_model(
                input_ids=source["input_ids"],
                position_ids=source["position_ids"],
                attention_mask=source["attention_mask"],
                decoder_input=hidden,
                labels=source["labels"],
                loss_mask=source["loss_mask"],
                inference_params=None,
                packed_seq_params=None,
                extra_block_kwargs={
                    "visual_pos_masks": masks[index] if has_image else None,
                    "deepstack_visual_embeds": [layer[index] for layer in layers] if has_image else None,
                },
            )
            outputs.append(output.loss if getattr(output, "loss", None) is not None else output)
        return torch.cat(outputs, dim=1)

    def _split_packed_sources(
        self,
        *,
        image_inputs,
        video_inputs,
        audio_inputs,
        input_ids,
        position_ids,
        attention_mask,
        packed_seq_params,
        labels,
        loss_mask,
        inference_params,
        visual_pos_masks,
        deepstack_visual_embeds,
        enable_encoder_hetero_dp,
        enable_full_hetero_dp,
        extra_kwargs,
    ):
        """Split supported packed VLM batches into independent per-source graphs."""
        if (
            packed_seq_params is None
            or getattr(packed_seq_params, "qkv_format", None) != "thd"
            or labels is None
            or not self.pre_process
            or not self.post_process
            or inference_params is not None
            or enable_encoder_hetero_dp
            or enable_full_hetero_dp
            or visual_pos_masks is not None
            or deepstack_visual_embeds
            or video_inputs is not None
            or audio_inputs is not None
            or extra_kwargs
            or self.config.fine_grained_activation_offloading
            or getattr(self.foundation_model.config, "mtp_num_layers", 0)
            or getattr(self.foundation_model.config, "num_moe_experts", 0)
            or getattr(self.foundation_model.config, "calculate_per_token_loss", False)
            or getattr(self.foundation_model.config, "context_parallel_size", 1) != 1
            or getattr(self.foundation_model.config, "sequence_parallel", False)
        ):
            return None

        boundaries = packed_seq_params.cu_seqlens_q
        if boundaries is None or boundaries.numel() <= 2:
            return None
        if (
            input_ids is None
            or input_ids.ndim != 2
            or input_ids.shape[0] != 1
            or labels.shape != input_ids.shape
            or position_ids is None
            or position_ids.shape[-1] != input_ids.shape[-1]
        ):
            return None
        rows = input_ids.shape[-1]
        if loss_mask is not None and loss_mask.shape != input_ids.shape:
            return None
        if attention_mask is not None and attention_mask.shape[-1] != rows:
            return None

        offsets = boundaries.detach().to(dtype=torch.long).cpu().tolist()
        if offsets[0] != 0 or offsets[-1] != rows or any(
            left >= right for left, right in zip(offsets[:-1], offsets[1:])
        ):
            return None

        image_slices = [None] * (len(offsets) - 1)
        if image_inputs is not None:
            if (
                not isinstance(image_inputs, dict)
                or set(image_inputs) != {"images", "image_grid_thw"}
                or self.encoder_model is None
            ):
                return None
            images = image_inputs["images"]
            image_grid_thw = image_inputs["image_grid_thw"]
            if (
                images is None
                or image_grid_thw is None
                or image_grid_thw.ndim != 2
                or image_grid_thw.shape[-1] != 3
            ):
                return None
            vision = getattr(self.encoder_model, "image_encoder", None)
            vision_config = getattr(vision, "config", None)
            image_token_id = getattr(vision_config, "image_token_id", None)
            merge_unit = getattr(vision, "spatial_merge_unit", None)
            if merge_unit is None:
                merge_size = getattr(
                    getattr(self.encoder_model, "config", None),
                    "image_encoder",
                    None,
                )
                merge_size = getattr(merge_size, "spatial_merge_size", None)
                merge_unit = merge_size * merge_size if merge_size is not None else None
            if image_token_id is None or merge_unit is None:
                return None
            patch_counts = image_grid_thw.long().prod(dim=-1).cpu().tolist()
            if sum(patch_counts) != images.shape[0]:
                return None
            feature_counts = [
                count // merge_unit if count % merge_unit == 0 else None
                for count in patch_counts
            ]
            if any(count is None for count in feature_counts):
                return None
            patch_offsets = [0]
            for count in patch_counts:
                patch_offsets.append(patch_offsets[-1] + int(count))
            image_cursor = 0
            for doc_index, (start, stop) in enumerate(
                zip(offsets[:-1], offsets[1:], strict=True)
            ):
                token_count = int(
                    (input_ids[0, start:stop] == image_token_id).sum()
                )
                image_start = image_cursor
                feature_count = 0
                while (
                    image_cursor < len(feature_counts)
                    and feature_count < token_count
                ):
                    feature_count += feature_counts[image_cursor]
                    image_cursor += 1
                if feature_count != token_count:
                    return None
                if image_cursor > image_start:
                    image_slices[doc_index] = {
                        "images": images[
                            patch_offsets[image_start]:patch_offsets[image_cursor]
                        ].clone(),
                        "image_grid_thw": image_grid_thw[
                            image_start:image_cursor
                        ].clone(),
                    }
            if image_cursor != image_grid_thw.shape[0]:
                return None

        sources = []
        for index, (start, stop) in enumerate(
            zip(offsets[:-1], offsets[1:], strict=True)
        ):
            sources.append(
                {
                    "image_inputs": image_slices[index],
                    "input_ids": input_ids[:, start:stop].clone(),
                    "position_ids": position_ids[..., start:stop].clone(),
                    "attention_mask": (
                        attention_mask[..., start:stop].clone()
                        if attention_mask is not None
                        else None
                    ),
                    "labels": labels[:, start:stop].clone(),
                    "loss_mask": (
                        loss_mask[:, start:stop].clone()
                        if loss_mask is not None
                        else None
                    ),
                }
            )
        return sources

    def build_schedule_plan(
        self,
        image_inputs: Optional[Dict[str, torch.Tensor]] = None,
        video_inputs: Optional[Dict[str, torch.Tensor]] = None,
        audio_inputs: Optional[Dict[str, torch.Tensor]] = None,
        *,
        input_ids: Optional[torch.LongTensor],
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        packed_seq_params=None,
        labels: Optional[torch.LongTensor] = None,
        enable_encoder_hetero_dp: bool = False,
        batch_list: Optional[list] = None,
        forward_group_id: Optional[int] = None,
        inner_group_id: Optional[int] = None,
        enable_full_hetero_dp: bool = False,
        **kwargs: Any,
    ):

        if self.config.fine_grained_activation_offloading:
            self.preprocess_for_fine_grained_offloading()

        """Build the schedule plan for the model."""
        from .model_chunk_schedule_plan import TransformerModelChunkSchedulePlan

        return TransformerModelChunkSchedulePlan(
            self,
            image_inputs=image_inputs,
            video_inputs=video_inputs,
            audio_inputs=audio_inputs,
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            labels=labels,
            packed_seq_params=packed_seq_params,
            enable_encoder_hetero_dp=enable_encoder_hetero_dp,
            batch_list=batch_list,
            forward_group_id=forward_group_id,
            inner_group_id=inner_group_id,
            enable_full_hetero_dp=enable_full_hetero_dp,
            **kwargs,
        )
