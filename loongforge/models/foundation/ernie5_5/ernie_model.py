# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""ERNIE 5.5 model for the native LoongForge training path."""

from contextlib import nullcontext

import torch
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.hyper_connection import learned_output_contract
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionLayer
from megatron.core.transformer.transformer_block import TransformerBlock

from loongforge.models.foundation.base import BaseGPTModel
from .ernie_config import Ernie55Config
from .ernie_ops import Ernie55Multimax, Ernie55Norm


def _multimax_output(module, inputs, output):
    logits, bias = output
    return Ernie55Multimax.apply(logits, module.multimax_ranges, module.multimax_ts), bias


def _drop_mtp_aliases(module, state, prefix, metadata):
    for alias in module.mtp_aliases:
        state.pop(prefix + alias, None)


def _prepare_state_dict(module, state, prefix, metadata, strict, missing, unexpected, errors):
    if module.mtp_aliases and metadata.get("assign_to_params_buffers", False):
        raise ValueError("Shared MTP parameters require load_state_dict(assign=False).")
    # BF16 HF checkpoints have no Transformer Engine quantization state.
    for name, value in module.state_dict().items():
        if name.endswith("._extra_state") and (value is None or isinstance(value, torch.Tensor) and value.numel() == 0):
            state.setdefault(prefix + name, value)
    for alias, source in module.mtp_aliases.items():
        if prefix + source in state:
            if prefix + alias in state and not torch.equal(state[prefix + alias], state[prefix + source]):
                errors.append(f"Shared MTP values differ: {alias} and {source}.")
            state[prefix + alias] = state[prefix + source]


def _init_head(module, config):
    n = config.mhc_num_residual_streams
    module.hc_head_fn = torch.nn.Parameter(torch.empty(n, n * config.hidden_size, dtype=torch.float32))
    module.hc_head_base = torch.nn.Parameter(torch.zeros(n, dtype=torch.float32))
    module.hc_head_scale = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))
    torch.nn.init.xavier_uniform_(module.hc_head_fn)
    for param in (module.hc_head_fn, module.hc_head_base, module.hc_head_scale):
        param.keep_in_fp32 = True


class Ernie55Decoder(TransformerBlock):
    """Keep ERNIE's learned output contraction and the uncontracted MTP input."""

    def __init__(self, config, **kwargs):
        super().__init__(config=config, **kwargs)
        if self.final_layernorm is not None:
            # Disable the block's fixed contraction. Run the learned head before
            # the existing norm's BF16 cast, keeping both checkpoint prefixes.
            self.post_layer_norm = False
            self.head_hyper_connection = torch.nn.Module()
            _init_head(self.head_hyper_connection, config)
            self.final_layernorm.register_forward_pre_hook(self._contract, prepend=True)

    def _contract(self, module, args):
        head = self.head_hyper_connection
        return learned_output_contract(
            args[0],
            head.hc_head_fn,
            head.hc_head_base,
            head.hc_head_scale,
            self.config.mhc_num_residual_streams,
            self.config.layernorm_epsilon,
        )

    def forward(self, *args, **kwargs):
        if self.final_layernorm is None or not self.config.mtp_num_layers:
            return super().forward(*args, **kwargs)
        output, (streams,) = super().forward(*args, extract_layer_indices={self.config.num_layers - 1}, **kwargs)
        return output, streams


class Ernie55MTP(MultiTokenPredictionLayer):
    """MCore's multi-stream MTP execution with one ERNIE D layer instead of a HybridStack."""

    def __init__(self, config, submodules, layer_number, vp_stage, pg_collection, name=None, mtp_layer_pattern=None):
        # The native initializer requires a HybridStack for mHC. ERNIE shares the last D layer.
        MegatronModule.__init__(self, config=config)
        self.submodules = submodules
        self.sequence_parallel = config.sequence_parallel
        self.layer_number = layer_number
        self.vp_stage = vp_stage
        self.cp_group = pg_collection.cp
        self.tp_group = pg_collection.tp
        self.mtp_layer_pattern = None
        self.mhc_enabled = True
        self.offload_context = nullcontext()
        self.enorm = Ernie55Norm(config, config.hidden_size, eps=config.layernorm_epsilon)
        self.hnorm = Ernie55Norm(config, config.hidden_size, eps=config.layernorm_epsilon)
        self.eh_proj = None
        for key in ("e_proj", "h_proj"):
            projection = submodules.eh_proj(
                config.hidden_size,
                config.hidden_size,
                config=config,
                init_method=config.init_method,
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_group=self.tp_group,
                pg_collection=pg_collection,
                tp_comm_buffer_name="mtp_" + key,
            )
            setattr(self, key, projection)
        self.transformer_layer = submodules.mtp_model_layer(
            config=config,
            layer_number=layer_number,
            vp_stage=vp_stage,
            pg_collection=pg_collection,
        )
        self.transformer_layer.self_attention.core_attention.layer_number = config.num_layers + layer_number
        self.final_layernorm = Ernie55Norm(config, config.hidden_size, eps=config.layernorm_epsilon)
        _init_head(self, config)

    @property
    def mtp_model_layer(self):
        # Keep the original transformer_layer state-dict prefix.
        return self.transformer_layer


class Ernie55Model(BaseGPTModel):
    config_class = Ernie55Config

    def __init__(
        self,
        config,
        pre_process=True,
        post_process=True,
        parallel_output=True,
        vp_stage=None,
        pg_collection: ProcessGroupCollection = None,
        **kwargs,
    ):
        from .ernie_layer_spec import get_ernie55_layer_spec

        layer_spec, mtp_spec = get_ernie55_layer_spec(config, vp_stage=vp_stage)
        if mtp_spec is not None:
            for spec in mtp_spec.layer_specs:
                spec.module = Ernie55MTP
        super().__init__(
            config=config,
            transformer_layer_spec=layer_spec,
            decoder_cls=Ernie55Decoder,
            mtp_block_spec=mtp_spec,
            vocab_size=config.padded_vocab_size,
            max_sequence_length=config.max_position_embeddings,
            pre_process=pre_process,
            post_process=post_process,
            parallel_output=parallel_output,
            share_embeddings_and_output_weights=False,
            position_embedding_type="none",
            vp_stage=vp_stage,
            pg_collection=pg_collection,
            **kwargs,
        )
        # Parameter order sets the NCCL gradient-buffer layout.
        if hasattr(self.decoder, "head_hyper_connection"):
            self.decoder._modules = {
                "head_hyper_connection": self.decoder.head_hyper_connection,
                **self.decoder._modules,
            }
        for layer in self.decoder.layers:
            modules = {}
            for name, module in layer._modules.items():
                if name in ("self_attention_hyper_connection", "mlp_hyper_connection"):
                    continue
                modules[name] = module
                if name in ("self_attention", "mlp"):
                    modules[name + "_hyper_connection"] = getattr(layer, name + "_hyper_connection")
            layer._modules = modules
        if self.post_process:
            for name in ("multimax_ranges", "multimax_ts"):
                self.output_layer.register_parameter(
                    name,
                    torch.nn.Parameter(torch.zeros(4, dtype=config.params_dtype)),
                )
            self.output_layer.register_forward_hook(_multimax_output)
        self.mtp_aliases = {}
        if self.mtp_process:
            source_prefix = f"decoder.layers.{len(self.decoder.layers) - 1}."
            source_params = dict(self.decoder.layers[-1].named_parameters())
            for index, layer in enumerate(self.mtp.layers):
                body = layer.transformer_layer
                target_params = dict(body.named_parameters())
                if source_params.keys() != target_params.keys():
                    raise ValueError("The MTP body must have the last decoder layer's parameters.")
                for name, parameter in source_params.items():
                    if parameter.shape != target_params[name].shape:
                        raise ValueError(f"MTP parameter shape differs: {name}.")
                    owner, _, leaf = name.rpartition(".")
                    body.get_submodule(owner)._parameters[leaf] = parameter
                    self.mtp_aliases[f"mtp.layers.{index}.transformer_layer.{name}"] = source_prefix + name
            self.register_state_dict_post_hook(_drop_mtp_aliases)
        self.register_load_state_dict_pre_hook(_prepare_state_dict)

    def _apply(self, fn, recurse=True):
        def keep_fp32(tensor):
            converted = fn(tensor)
            if getattr(tensor, "keep_in_fp32", False):
                return tensor.to(device=converted.device, dtype=torch.float32)
            return converted

        result = super()._apply(keep_fp32, recurse=recurse)
        for alias, source in self.mtp_aliases.items():
            owner, _, leaf = alias.rpartition(".")
            self.get_submodule(owner)._parameters[leaf] = self.get_parameter(source)
        return result

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        state = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        for alias in self.mtp_aliases:
            state.pop(prefix + alias, None)
        return state

    def forward(self, input_ids, position_ids, attention_mask, decoder_input=None, **kwargs):
        if decoder_input is None and self.pre_process:
            decoder_input = self.embedding(input_ids=input_ids, position_ids=position_ids).float()
        return super().forward(
            input_ids,
            position_ids,
            attention_mask,
            decoder_input=decoder_input,
            **kwargs,
        )
