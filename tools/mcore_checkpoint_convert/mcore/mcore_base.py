# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Base utilities for converting common checkpoints to and from Megatron Core format."""

from typing import Any, Optional
from mcore_checkpoint_convert.huggingface.huggingface_base import HuggingfaceBase, is_dsv41_config
import torch
import logging
from omegaconf.dictconfig import DictConfig
from dataclasses import dataclass

from mcore_checkpoint_convert.common.common_checkpoint import (
    EMBED_NAMES,
    QUANT_DTYPE_BF16,
    QUANT_DTYPE_FP8,
    QUANT_HF_BF16_AND_MCORE_FP8,
    CommonCheckpoint,
)
from mcore_checkpoint_convert.utils.utils import (
    add_embedding_padding, cut_embedding_padding,
    transpose_shape0,
    convert_fp8_to_bf16,
    convert_bf16_to_fp8,
    is_power_of_two
)

from mcore_checkpoint_convert.utils.utils import (
    get_ep_map,
    get_etp_map,
    get_quantizer_with_weight_scale_inv
)

from mcore_checkpoint_convert.common.common_checkpoint import (
    WEIGHT, BIAS, LAYERNORM_WEIGHT, LAYERNORM_BIAS, LORA_NAME_IN, LORA_NAME_OUT,
    WORD_EMBEDDINGS, WORD_EMBEDDINGS_FOR_HEAD, MTP_SHARED_HEAD_HEAD, MLP_DENSE_H_TO_4H,
    MOE_EXPERT_H_TO_4H, MTP_WORD_EMBEDDING, LAYER_IS_DIRECT_NAME,
    LAYER_PREFIX, MTP_NAME_PREFIX_FOR_LAYER, EXTRA_DATA, LAYER_NAME, LAYER_EXTRA_DATA,
    LAYER_IS_LAYERNORM, LAYER_IS_FP8, LAYER_FP8_IGNORE_TP, LAYER_IGNORE_TP,
    LAYER_DTYPE, LAYER_DEPEND_ON_KEY, POST_ATTENTION_LAYERNORM
)
from mcore_checkpoint_convert.common.common_checkpoint import ENGRAM_EMBED

from mcore_checkpoint_convert.mcore.util.mcore_attn_converter import McoreAttnGateQkvConverter, McoreMixerAttnConverter

logging.basicConfig(level=logging.INFO)


@dataclass
class McorePathInfo:
    """
    Data class for holding mcore path information and metadata.

    This class consolidates the path generation results from build_mcore_paths,
    providing a structured way to access mcore paths and associated metadata.
    """

    name: str
    # Path fields
    mcore_path: str
    mcore_weight_path: str
    mcore_bias_path: str

    # Metadata fields
    has_extra: bool
    is_layernorm: bool
    is_fp8: bool
    fp8_ignore_tp: bool
    is_direct_name: bool
    ignore_tp: bool
    mcore_dtype: Any  # dtype can be None or a string like "fp8", "bf16"

    # LoRA paths (optional, only set when include_lora_paths=True)
    mcore_lora_in_path: Optional[str] = None
    mcore_lora_out_path: Optional[str] = None

    # Additional fields moved from common_to_mcore and mcore_to_common
    common_key: Optional[str] = None  # The common checkpoint key
    need_emb_padding: bool = False  # Whether to cut embedding padding


TENSOR_PARALLEL_DIM = {
    "word_embeddings.weight": 0,
    "attention.query_key_value.weight": 0,
    "attention.query_key_value.bias": 0,
    "attention.q_down.weight": 0,
    "attention.q_up.weight": 0,
    "attention.kv_down.weight": 0,
    "attention.kv_up.weight": 0,
    "attention.q.weight": 0,
    "attention.dense.weight" : 1,
    "attention.query_gate_key_value.weight": 0,
    "mixer_att.log.weight": 0,
    "mixer_att.dt_bias.weight": 0,
    "mixer_att.conv1d.weight": 0,
    "mixer_att.out_proj.weight": 1,
    "mlp.dense_h_to_4h.weight": 0,
    "mlp.dense_h_to_4h.bias": 0,
    "mlp.dense_4h_to_h.weight": 1,
    "moe.expert_h_to_4h.weight": 0,
    "moe.expert_h_to_4h.bias": 0,
    "moe.expert_4h_to_h.weight": 1,
    "word_embeddings_for_head.weight": 0,
    "mtp_word_embeddings.weight": 0,
    "mtp_shared_head_head.weight": 0,
    "mtp_eh_proj.weight": 0,
    "vision_word_embeddings.weight": 0
}


class McoreBase:
    """
        McoreBase
    """

    def __init__(self, c_config, args):
        self.c_config = c_config
        self.args = args
        args.lora_alpha = self.args.lora_alpha
        args.lora_dim = self.args.lora_dim
        args.load_lora_ckpt_path = None
        margs = c_config.get_args("mcore")
        self.cargs = self.c_config.get_args("common")
        self.hf_name_map = self.c_config.get("name_map")["huggingface"]
        self.name_map = self.c_config.get("name_map")["mcore"]
        self.mcore_mixer_attn_converter = McoreMixerAttnConverter(c_config)
        self.mcore_attn_gqkv_converter = McoreAttnGateQkvConverter(c_config)

        self.tp = args.tensor_model_parallel_size
        self.pp = args.pipeline_model_parallel_size
        self.ep = args.expert_parallel_size
        self.etp = args.expert_tensor_parallel_size

        self.save_path = self.args.save_ckpt_path
        self.load_path = self.args.load_ckpt_path
        self.lora_alpha = self.args.lora_alpha
        self.lora_dim = self.args.lora_dim
        self.transpose_mlp_dense = margs.get("transpose_mlp_dense", False)
        self.tensor_parallel_dim = TENSOR_PARALLEL_DIM.copy()
        self.tensor_parallel_dim.update(c_config.get("tensor_parallel_dim", {}))
        self.layer_prefix = self.name_map[LAYER_PREFIX]
        self.name_prefix_for_layer = (
            self.name_map[MTP_NAME_PREFIX_FOR_LAYER]
            if MTP_NAME_PREFIX_FOR_LAYER in self.name_map
            else None
        )
        self.add_embed_padding = margs.get("add_embedding_padding", False)
        self.untie_embeddings_and_output_weights = margs.get("untie_embeddings_and_output_weights", False)

        self.divisible_by = margs.get("make_vocab_size_divisible_by", 128)
        self.vocab_size = self.cargs.get("vocab_size", None)
        self.padded_vocab_size = margs.get("pad_vocab_size_to", None)
        self.convert_to_fp8 = self.args.convert_to_fp8

        num_experts = self.cargs.get("num_experts", None)
        self.dtype = c_config.get_dtype()

        self.expert_local_mapping, _, _ = get_ep_map(num_experts, self.ep)
        self.etp_to_tp_mapping, _ = get_etp_map(self.tp, self.ep, self.etp)

    def _should_materialize_fp8_for_hf(self):
        # --fp8_force_no_requant asks the converter to carry FP8 weights and
        # their scales through unchanged (the GLM-5.2-style fp8->hf_fp8 flow);
        # without it the HF export materializes dequantized BF16 weights.
        if getattr(self.args, "fp8_force_no_requant", False):
            return False
        return getattr(self.args, "save_platform", None) == "huggingface"

    def _get_hf_output_dtype(self):
        return HuggingfaceBase.get_hf_output_dtype(self.c_config, self.args)

    @staticmethod
    def resolve_mtp_name_prefix(name, name_prefix):
        """Resolve category-specific prefixes for hybrid MTP inner layers."""
        if not isinstance(name_prefix, (dict, DictConfig)):
            return name_prefix
        if name.startswith(("moe.", "mlp.")) or name == POST_ATTENTION_LAYERNORM:
            return name_prefix.get("mlp")
        return name_prefix.get("attention")

    @staticmethod
    def get_mcore_name_and_extra(obj):
        if isinstance(obj, dict) or isinstance(obj, DictConfig):
            mcore_name = obj[LAYER_NAME]
            has_extra = obj[LAYER_EXTRA_DATA] if LAYER_EXTRA_DATA in obj else False
            is_layernorm = obj[LAYER_IS_LAYERNORM] if LAYER_IS_LAYERNORM in obj else False
            is_fp8 = obj[LAYER_IS_FP8] if LAYER_IS_FP8 in obj else False
            fp8_ignore_tp = obj[LAYER_FP8_IGNORE_TP] if LAYER_FP8_IGNORE_TP in obj else False
            is_direct_name = obj[LAYER_IS_DIRECT_NAME] if LAYER_IS_DIRECT_NAME in obj else False
            ignore_tp = obj[LAYER_IGNORE_TP] if LAYER_IGNORE_TP in obj else False
            dtype = obj.get(LAYER_DTYPE, None)
        else:
            mcore_name = obj
            has_extra = False
            is_layernorm = False
            is_fp8 = False
            fp8_ignore_tp = False
            is_direct_name = False
            ignore_tp = False
            dtype = None
        return (mcore_name, has_extra, is_layernorm), (is_fp8, fp8_ignore_tp), (is_direct_name, ignore_tp, dtype)

    def build_mcore_paths(self, name, layer_id=None, m_layer_id=None, layer_prefix=None,
                         expert_name=None, name_prefix=None, include_lora_paths=False):
        """
        Build mcore paths (weight_path, bias_path) and metadata for a given name.

        This function consolidates the path generation logic from common_to_mcore
        and mcore_to_common into a single reusable function.

        Args:
            name: The layer name (e.g., "attention.dense", "mlp.dense_h_to_4h")
            layer_id: Layer ID (for layered models)
            m_layer_id: Megatron layer ID (may differ from layer_id)
            layer_prefix: Layer prefix (e.g., "layers")
            expert_name: Expert name (for MoE models)
            name_prefix: Optional name prefix
            include_lora_paths: Whether to include LoRA adapter paths (for mcore_to_common)

        Returns:
            dict: A dictionary containing:
                - mcore_path: The base mcore path
                - mcore_weight_path: Path for the weight tensor
                - mcore_bias_path: Path for the bias tensor
                - metadata: Tuple of metadata from get_mcore_name_and_extra
                - mcore_lora_in_path: LoRA input adapter path (if include_lora_paths)
                - mcore_lora_out_path: LoRA output adapter path (if include_lora_paths)
        """
        if name not in self.name_map:
            return None

        # Hybrid MTP stacks split one logical Transformer layer into an
        # attention layer and an MLP layer under different prefixes.
        name_prefix = self.resolve_mtp_name_prefix(name, name_prefix)
        layer_prefix = self.layer_prefix if layer_prefix is None else layer_prefix
        if name == MTP_WORD_EMBEDDING:
            layer_id = None
            m_layer_id = None
        common_key = CommonCheckpoint.get_key(name, layer_id=layer_id)
        if name == MTP_SHARED_HEAD_HEAD:
            name = WORD_EMBEDDINGS_FOR_HEAD
            layer_id = None
        if name == WORD_EMBEDDINGS_FOR_HEAD and not self.untie_embeddings_and_output_weights and self.pp == 1:
            name = WORD_EMBEDDINGS
        if name not in self.name_map:
            return None
        need_emb_padding = self.add_embed_padding and name in EMBED_NAMES

        # Get metadata from name_map
        (mcore_name, has_extra, is_layernorm), (is_fp8, fp8_ignore_tp), (is_direct_name, ignore_tp, mcore_dtype) = \
                self.get_mcore_name_and_extra(self.name_map[name])

        # Common and MCore layer IDs differ for global weights stored on a layer.
        mcore_layer_id = layer_id if m_layer_id is None else m_layer_id

        # Build mcore_path
        if mcore_layer_id is None:
            mcore_path = mcore_name
        elif expert_name is not None:
            if expert_name not in self.name_map:
                return None
            m_name_prefix = self.name_map[expert_name] if name_prefix is None \
                    else f"{name_prefix}.{self.name_map[expert_name]}"
            mcore_path = f"{layer_prefix}.{mcore_layer_id}.{m_name_prefix}.{mcore_name}"
        else:
            m_name_prefix = mcore_name if name_prefix is None else f"{name_prefix}.{mcore_name}"
            mcore_path = f"{layer_prefix}.{mcore_layer_id}.{m_name_prefix}"

        # Build mcore_weight_path
        if is_direct_name:
            mcore_weight_path = mcore_path
        elif is_layernorm:
            mcore_weight_path = f"{mcore_path}.{LAYERNORM_WEIGHT}"
        else:
            mcore_weight_path = f"{mcore_path}.{WEIGHT}"

        # Build mcore_bias_path
        if is_layernorm:
            mcore_bias_path = f"{mcore_path}.{LAYERNORM_BIAS}"
        else:
            mcore_bias_path = f"{mcore_path}.{BIAS}"

        # Check for custom bias name mapping
        bias_name = f"{name}.{BIAS}"
        if bias_name in self.name_map:
            (mcore_bias_name, _, _), (_, _), (_, _, _) = self.get_mcore_name_and_extra(self.name_map[bias_name])
            m_bias_name = mcore_bias_name if name_prefix is None else f"{name_prefix}.{mcore_bias_name}"
            mcore_bias_path = (
                f"{layer_prefix}.{mcore_layer_id}.{m_bias_name}"
                if mcore_layer_id is not None
                else mcore_bias_name
            )

        # Build LoRA paths if requested
        mcore_lora_in_path = None
        mcore_lora_out_path = None
        if include_lora_paths:
            if is_direct_name:
                mcore_lora_in_path = f"{mcore_path}.{LORA_NAME_IN}"
                mcore_lora_out_path = f"{mcore_path}.{LORA_NAME_OUT}"
            elif is_layernorm:
                mcore_lora_in_path = f"{mcore_path}.{LORA_NAME_IN}.{LAYERNORM_WEIGHT}"
                mcore_lora_out_path = f"{mcore_path}.{LORA_NAME_OUT}.{LAYERNORM_WEIGHT}"
            else:
                mcore_lora_in_path = f"{mcore_path}.{LORA_NAME_IN}.{WEIGHT}"
                mcore_lora_out_path = f"{mcore_path}.{LORA_NAME_OUT}.{WEIGHT}"

        return McorePathInfo(
            name=name,
            mcore_path=mcore_path,
            mcore_weight_path=mcore_weight_path,
            mcore_bias_path=mcore_bias_path,
            has_extra=has_extra,
            is_layernorm=is_layernorm,
            is_fp8=is_fp8,
            fp8_ignore_tp=fp8_ignore_tp,
            is_direct_name=is_direct_name,
            ignore_tp=ignore_tp,
            mcore_dtype=mcore_dtype,
            mcore_lora_in_path=mcore_lora_in_path,
            mcore_lora_out_path=mcore_lora_out_path,
            common_key = common_key,
            need_emb_padding = need_emb_padding,
        )

    #========to mcore===========
    def common_to_mcore(self, name, c_ckpt, m_dict, t_name, layer_id=None, m_layer_id=None,
                        layer_prefix=None, ep_id=None, expert_name=None, name_prefix=None, clear_source=True):
        if name == WORD_EMBEDDINGS_FOR_HEAD and (not self.untie_embeddings_and_output_weights and self.pp == 1):
            return

        # Build mcore paths using the unified function
        path_info = self.build_mcore_paths(name, layer_id, m_layer_id, layer_prefix, expert_name, name_prefix)
        if path_info is None:
            return
        name = path_info.name
        mcore_path = path_info.mcore_path
        mcore_weight_path = path_info.mcore_weight_path
        mcore_bias_path = path_info.mcore_bias_path
        has_extra = path_info.has_extra
        is_fp8 = path_info.is_fp8
        fp8_ignore_tp = path_info.fp8_ignore_tp
        ignore_tp = path_info.ignore_tp
        mcore_dtype = path_info.mcore_dtype
        common_key = path_info.common_key
        need_emb_padding = path_info.need_emb_padding

        # ======weight need quantization when dtype is not equal begin =======
        quant_type = None
        if mcore_dtype is not None:
            _, _, _, _, _, _, hf_dtype = HuggingfaceBase.get_hf_name_and_args(self.hf_name_map[name])
            if hf_dtype is not None and hf_dtype != mcore_dtype:
                quant_type = QUANT_HF_BF16_AND_MCORE_FP8 \
                        if hf_dtype == QUANT_DTYPE_BF16 and mcore_dtype == QUANT_DTYPE_FP8 else None
        # ======weight need quantization when dtype is not equal end =======
        extra_path = f"{mcore_path}.{EXTRA_DATA}"

        weight, bias, weight_scale = c_ckpt.get(common_key)
        if weight is None:
            return
        if need_emb_padding:
            weight = add_embedding_padding(weight, self.divisible_by, self.vocab_size, self.tp, self.padded_vocab_size)
        if name in EMBED_NAMES:
            clear_source = False
        etp_to_tp = self.etp_to_tp_mapping[ep_id] if self.etp is not None and ep_id is not None else None
        tp_ranks = [
            etp_to_tp[rank] if etp_to_tp is not None else rank
            for rank in m_dict
        ]
        weight_list, bias_list = self.get_chunked_weight(
                name, self.tp, mcore_weight_path, mcore_bias_path, weight, bias, weight_scale,
                is_fp8, fp8_ignore_tp, ignore_tp=ignore_tp, quant_type=quant_type,
                clear_source=clear_source, tp_ranks=tp_ranks)
        self.update_mcore_weight(
                m_dict, t_name, mcore_weight_path, mcore_bias_path, extra_path,
                weight_list, bias_list=bias_list, etp_to_tp=etp_to_tp, has_extra=has_extra)

    def update_mcore_weight(self, m_dict, t_name, mcore_weight_path, mcore_bias_path, extra_path,
                            weight_list, bias_list=None, etp_to_tp=None, has_extra=False):
        # m_dict:
        #   no etp: tp -> {layer_name -> weight}
        #   etp: etp -> {layer_name -> weight}
        # weight_list: tp -> [weight]
        if weight_list is None:
            return
        if self.etp is None:
            m_tp = self.tp
        else:
            m_tp = self.etp
        for mt in range(m_tp):
            if self.etp is None or etp_to_tp is None:
                t = mt
            else:
                et = mt
                t = etp_to_tp[et]
            if mt not in m_dict:
                continue
            m_dict[mt][t_name] = {} if t_name not in m_dict[mt] else m_dict[mt][t_name]
            m_dict[mt][t_name][mcore_weight_path] = weight_list[t]
            if mcore_bias_path is not None and bias_list is not None:
                m_dict[mt][t_name][mcore_bias_path] = bias_list[t]
            if has_extra:
                m_dict[mt][t_name][extra_path] = None

    def get_tp_chunk_list(self, name, m_tp, chunk_dim, source, need_transpose=False, clear_source=True):
        if source is None:
            return None
        if chunk_dim is None or m_tp == 1:
            source_list = [source] * m_tp
        else:
            if need_transpose:
                source = transpose_shape0(source, 2, m_tp)
            source_list = torch.chunk(source, m_tp, dim=chunk_dim)
            source_list = [s.clone() for s in source_list]
            if clear_source:
                source.data = torch.empty(0, device=source.device)

        return source_list

    def convert_bf16_to_fp8s(self, name, m_tp, chunk_dim, weight_bf16, fp8_ignore_tp, ignore_tp, need_transpose=False):
        if fp8_ignore_tp or ignore_tp:
            weight_bf16_s = [weight_bf16] * m_tp
        else:
            weight_bf16_s = self.get_tp_chunk_list(name, m_tp, chunk_dim, weight_bf16, need_transpose=need_transpose)
        weight_s = []
        weight_scale_s = []
        for w_bf16 in weight_bf16_s:
            w, w_scale = convert_bf16_to_fp8(
                    w_bf16, method=self.args.quant_method, amax_epsilon=self.args.amax_epsilon,
                    force_pow_2_scales=self.args.force_pow_2_scales)
            weight_s.append(w)
            weight_scale_s.append(w_scale)
        return weight_s, weight_scale_s

    def get_chunked_weight(self, name, m_tp, weight_path, bias_path, weight, bias=None,
                           weight_scale=None, is_fp8=False, fp8_ignore_tp=False, log_flag=True,
                           ignore_tp=False, quant_type=None, clear_source=True, tp_ranks=None):
        if weight is None:
            return None, None
        if name == ENGRAM_EMBED:
            rows, columns = weight.shape
            if weight_scale is not None and (
                weight.dtype != torch.float8_e4m3fn
                or columns % 32
                or weight_scale.shape != (rows, columns // 32)
            ):
                raise ValueError("Engram requires E4M3 weights and [rows, columns // 32] scales")
            if weight.dtype == torch.float8_e4m3fn and weight_scale is None:
                raise ValueError("FP8 Engram checkpoint weight is missing its scale tensor")
            local_rows = (rows + m_tp - 1) // m_tp
            rows_per_chunk = max(1, (4 * 1024 * 1024) // columns)
            weight_list = [None] * m_tp
            for rank in range(m_tp) if tp_ranks is None else tp_ranks:
                local = torch.zeros(
                    (local_rows, columns), dtype=self.dtype, device=weight.device
                )
                start = rank * local_rows
                stop = min(start + local_rows, rows)
                for offset in range(start, stop, rows_per_chunk):
                    end = min(offset + rows_per_chunk, stop)
                    values = weight[offset:end].float()
                    if weight_scale is not None:
                        values = (
                            values.unflatten(-1, (-1, 32))
                            * weight_scale[offset:end].float().unsqueeze(-1)
                        ).flatten(-2)
                    local[offset - start:end - start].copy_(values)
                weight_list[rank] = local
            if clear_source:
                weight.data = torch.empty(0, dtype=weight.dtype, device=weight.device)
                if weight_scale is not None:
                    weight_scale.data = torch.empty(
                        0, dtype=weight_scale.dtype, device=weight_scale.device
                    )
            return weight_list, None
        # Online loading follows the destination model's parameter storage.
        # None keeps the standalone converter's YAML-driven behavior.
        target_uses_fp8_params = getattr(self.args, "fp8_param_gather", None)
        if target_uses_fp8_params is False:
            if weight_scale is not None:
                source_weight = weight
                source_scale = weight_scale
                target_dtype = getattr(self.args, "params_dtype", None) or self.dtype
                weight = convert_fp8_to_bf16(
                    weight, weight_scale, dtype=target_dtype,
                    block_size=32 if is_dsv41_config(self.c_config) else 128,
                )
                if clear_source:
                    source_weight.data = torch.empty(
                        0, dtype=source_weight.dtype, device=source_weight.device
                    )
                    source_scale.data = torch.empty(
                        0, dtype=source_scale.dtype, device=source_scale.device
                    )
                weight_scale = None
            # Keep plain or dequantized tensors in params_dtype.
            quant_type = None
        need_transpose = (m_tp > 1 and self.transpose_mlp_dense and \
                name in [MLP_DENSE_H_TO_4H, MOE_EXPERT_H_TO_4H])
        chunk_dim = self.tensor_parallel_dim.get(f"{name}.{WEIGHT}", None)

        if weight_scale is None and quant_type is None:
            if ignore_tp:
                weight_list = [weight] * m_tp
            else:
                weight_list = self.get_tp_chunk_list(
                    name, m_tp, chunk_dim, weight,
                    need_transpose=need_transpose, clear_source=clear_source
                )
        bias_list = None
        if bias is not None:
            bias_chunk_dim = self.tensor_parallel_dim.get(f"{name}.{BIAS}", None)
            bias_list = self.get_tp_chunk_list(
                name, m_tp, bias_chunk_dim, bias,
                need_transpose=need_transpose, clear_source=clear_source
            )
        if weight_scale is None:
            if quant_type == QUANT_HF_BF16_AND_MCORE_FP8:
                # ======weight need quantization when dtype is not equal =======
                weight_s, weight_scale_s = self.convert_bf16_to_fp8s(
                        name, m_tp, chunk_dim, weight, fp8_ignore_tp, ignore_tp, need_transpose=need_transpose)
                weight_list = []
                for w, w_scale in zip(weight_s, weight_scale_s):
                    weight_list.append(
                        get_quantizer_with_weight_scale_inv(
                            w, w_scale, self.dtype, amax_epsilon=self.args.amax_epsilon
                        )
                    )
        else:
            # fp8 chunk
            if (
                not is_dsv41_config(self.c_config)
                and (
                    self.args.fp8_force_no_requant
                    or is_power_of_two(weight_scale) == self.args.force_pow_2_scales
                )
            ):
                if fp8_ignore_tp or ignore_tp:
                    weight_s = [weight] * m_tp
                    weight_scale_s = [weight_scale] * m_tp
                else:
                    weight_s = self.get_tp_chunk_list(
                        name, m_tp, chunk_dim, weight,
                        need_transpose=need_transpose, clear_source=clear_source
                    )
                    weight_scale_s = self.get_tp_chunk_list(
                            name, m_tp, chunk_dim, weight_scale,
                            need_transpose=need_transpose, clear_source=clear_source
                        )
            else:
                # First do dequantization then re-quantize back to FP8
                weight_bf16 = convert_fp8_to_bf16(
                    weight, weight_scale, dtype=torch.float32,
                    block_size=32 if is_dsv41_config(self.c_config) else 128,
                )
                weight_s, weight_scale_s = self.convert_bf16_to_fp8s(
                        name, m_tp, chunk_dim, weight_bf16, fp8_ignore_tp, ignore_tp, need_transpose=need_transpose)
            weight_list = []
            for w, w_scale in zip(weight_s, weight_scale_s):
                weight_list.append(
                    get_quantizer_with_weight_scale_inv(
                        w, w_scale, self.dtype, amax_epsilon=self.args.amax_epsilon
                    )
                )

        weight_shapes = [obj.shape for obj in weight_list]
        if log_flag:
            logging.info(
                f"Chunk weight({name=}) {weight_path}, {m_tp=}, {chunk_dim=}, "
                f"ori_weight: {weight.shape}, {weight_shapes=}"
            )
        if bias is not None:
            bias_shapes = [obj.shape for obj in bias_list]
            if log_flag:
                logging.info(f"Chunk bias {bias_path}, {m_tp=}, {bias_shapes=}")
        return weight_list, bias_list

    #========from mcore===========
    def mcore_to_common(self, name, c_ckpt, m_dict, t_name, layer_id=None, m_layer_id=None,
                        layer_prefix=None, expert_name=None, name_prefix=None):
        # m_dict: t->dict
        # ep_mcore_state_dict:
        #   etp is None: ep_id->t->dict
        #   etp is not None: ep_id->et->dict
        if m_dict is None:
            return

        # Handle special case for MTP_SHARED_HEAD_HEAD
        path_info = self.build_mcore_paths(
            name, layer_id, m_layer_id, layer_prefix, expert_name, name_prefix,
            include_lora_paths=True,
        )

        if path_info is None:
            return
        mapping = self.name_map[name]
        dependency = mapping.get(LAYER_DEPEND_ON_KEY) if isinstance(mapping, (dict, DictConfig)) else None
        if dependency is not None:
            dependency_path = self.build_mcore_paths(
                dependency, layer_id, m_layer_id, layer_prefix, expert_name, name_prefix,
            )
            if dependency_path is None:
                raise ValueError(f"Unknown checkpoint mapping dependency: {dependency}.")
            weights, _, _ = self.get_mcore_weight_list(
                m_dict, t_name, dependency_path.mcore_weight_path, None,
            )
            if weights is None:
                return
        name = path_info.name
        mcore_weight_path = path_info.mcore_weight_path
        mcore_bias_path = path_info.mcore_bias_path
        is_fp8 = path_info.is_fp8
        fp8_ignore_tp = path_info.fp8_ignore_tp
        ignore_tp = path_info.ignore_tp
        mcore_dtype = path_info.mcore_dtype
        mcore_lora_in_path = path_info.mcore_lora_in_path
        mcore_lora_out_path = path_info.mcore_lora_out_path
        common_key = path_info.common_key
        need_emb_padding = path_info.need_emb_padding

        # ======weight need quantization when dtype is not equal begin =======
        quant_type = None
        if mcore_dtype is not None:
            _, _, _, _, _, _, hf_dtype = HuggingfaceBase.get_hf_name_and_args(self.hf_name_map[name])
            if hf_dtype is not None and hf_dtype != mcore_dtype:
                quant_type = QUANT_HF_BF16_AND_MCORE_FP8 \
                        if hf_dtype == QUANT_DTYPE_BF16 and mcore_dtype == QUANT_DTYPE_FP8 else None
        # ======weight need quantization when dtype is not equal end =======

        weight_list, bias_list, weight_scale_list = self.get_mcore_weight_list(
                m_dict, t_name, mcore_weight_path, mcore_bias_path)
        if mcore_lora_in_path is None:
            lora_in_weight_list = None
        else:
            lora_in_weight_list, _, _ = self.get_mcore_weight_list(m_dict, t_name, mcore_lora_in_path, None)
        if mcore_lora_out_path is None:
            lora_out_weight_list = None
        else:
            lora_out_weight_list, _, _ = self.get_mcore_weight_list(m_dict, t_name, mcore_lora_out_path, None)

        weight, bias, weight_scale = self.get_cat_weight(
            name, self.tp, weight_list, bias_list, weight_scale_list,
            is_fp8, fp8_ignore_tp, ignore_tp=ignore_tp, quant_type=quant_type,
        )
        if name == ENGRAM_EMBED and weight is not None:
            module = self.c_config.get("module")
            table_index = list(module["engram_layer_ids"]).index(layer_id)
            weight = weight[:module["engram_num_embeddings"][table_index]]
        if lora_in_weight_list is not None and lora_out_weight_list is not None:
            # Merge lora weight
            lora_out_weight, _, _ = self.get_cat_weight(
                name, self.tp, lora_out_weight_list, None, None,
                is_fp8, fp8_ignore_tp, ignore_tp=ignore_tp, chunk_dim=0,
            )
            lora_in_weight, _, _ = self.get_cat_weight(
                name, self.tp, lora_in_weight_list, None, None, is_fp8, fp8_ignore_tp, ignore_tp=ignore_tp)
            weight = self.lora_merge(weight, lora_out_weight, lora_in_weight, self.lora_alpha, self.lora_dim)

        if need_emb_padding:
            weight = cut_embedding_padding(weight, self.vocab_size)
        c_ckpt.set(common_key, weight, bias=bias, weight_scale=weight_scale)

    def get_weight_by_tp(self, m_state, t_name, mcore_weight_path, mcore_bias_path):
        # weight
        if mcore_weight_path in m_state[t_name]:
            weight = m_state[t_name][mcore_weight_path]
        else:
            return None, None, None
        # bias
        if mcore_bias_path is not None and mcore_bias_path in m_state[t_name]:
            bias = m_state[t_name][mcore_bias_path]
        else:
            bias = None
        # weight_scale_inv
        weight_scale = None
        try:
            from transformer_engine.pytorch.tensor.float8_blockwise_tensor \
                    import Float8BlockwiseQTensor
            if isinstance(weight, Float8BlockwiseQTensor):
                temp_weight = weight
                weight = temp_weight._rowwise_data.view(torch.float8_e4m3fn)
                weight_scale = temp_weight._rowwise_scale_inv
        except Exception:
            if self.args.pretrain_as_fp8:
                raise Exception("Please install Float8BlockwiseQTensor first when pretrain_as_fp8 is true.")
        return weight, bias, weight_scale

    def get_mcore_weight_list(self, m_dict, t_name, mcore_weight_path, mcore_bias_path):
        # m_dict: t->dict
        weight_list = [None] * self.tp
        bias_list = [None] * self.tp
        weight_scale_list = [None] * self.tp
        for t in range(self.tp):
            assert t in m_dict, f"tp={t} not found in m_dict. {m_dict.keys()=}"
            weight_list[t], bias_list[t], weight_scale_list[t] = \
                    self.get_weight_by_tp(m_dict[t], t_name, mcore_weight_path, mcore_bias_path)
        weight_list = None if all(x is None for x in weight_list) else weight_list
        bias_list = None if all(x is None for x in bias_list) else bias_list
        weight_scale_list = None if all(x is None for x in weight_scale_list) else weight_scale_list
        return weight_list, bias_list, weight_scale_list

    def get_tp_cat_source(self, name, m_tp, chunk_dim, source_list, need_transpose=False):
        if source_list is None:
            return None
        if chunk_dim is None or m_tp == 1:
            source = source_list[0]
        else:
            source = torch.cat(source_list, dim=chunk_dim)
        source = transpose_shape0(source, m_tp, 2) if need_transpose else source
        return source

    def convert_fp8s_to_bf16(self, name, m_tp, chunk_dim, weight_list, weight_scale_list,
                             need_transpose=False, dtype=torch.float32):
        if weight_scale_list is not None:
            # fp8 need quantization.
            weight_bf16_s = []
            for i in range(len(weight_list)):
                weight = weight_list[i]
                weight_scale = weight_scale_list[i]
                weight_bf16 = convert_fp8_to_bf16(weight, weight_scale, dtype=dtype)
                weight_bf16_s.append(weight_bf16)
        else:
            # bf16 convert_to_fp8
            weight_bf16_s = weight_list
        return self.get_tp_cat_source(name, m_tp, chunk_dim, weight_bf16_s, need_transpose=need_transpose)

    def get_cat_weight(self, name, m_tp, weight_list, bias_list, weight_scale_list,
                       is_fp8, fp8_ignore_tp, ignore_tp=False, chunk_dim=None, quant_type=None):
        if name == ENGRAM_EMBED:
            if weight_list is None:
                return None, None, None
            weight = torch.cat(weight_list, dim=0) if m_tp > 1 else weight_list[0]
            return weight, None, None
        need_transpose = (m_tp > 1 and self.transpose_mlp_dense and \
                name in [MLP_DENSE_H_TO_4H, MOE_EXPERT_H_TO_4H])
        chunk_dim = self.tensor_parallel_dim.get(f"{name}.{WEIGHT}", None) if chunk_dim is None else chunk_dim
        if weight_list is not None and weight_scale_list is not None and self._should_materialize_fp8_for_hf():
            dtype = self._get_hf_output_dtype()
            if chunk_dim is None or m_tp == 1 or ignore_tp or (is_fp8 and fp8_ignore_tp):
                weight = convert_fp8_to_bf16(weight_list[0], weight_scale_list[0], dtype=dtype)
            else:
                weight = self.convert_fp8s_to_bf16(
                    name, m_tp, chunk_dim, weight_list, weight_scale_list,
                    need_transpose=need_transpose, dtype=dtype)
            weight_scale = None
        elif chunk_dim is None or m_tp == 1 or ignore_tp:
            # need not chunk
            weight = weight_list[0] if weight_list is not None else None
            weight_scale = weight_scale_list[0] if weight_scale_list is not None else None
            if weight_scale is not None and quant_type == QUANT_HF_BF16_AND_MCORE_FP8:
                # ======weight need quantization when dtype is not equal =======
                weight = convert_fp8_to_bf16(weight, weight_scale, dtype=torch.float32)
                weight_scale = None
        elif weight_scale_list is not None and quant_type == QUANT_HF_BF16_AND_MCORE_FP8:
            # ======weight need cat and need quantization when dtype is not equal =======
            weight = self.convert_fp8s_to_bf16(
                name, m_tp, chunk_dim, weight_list, weight_scale_list,
                need_transpose=need_transpose,
            )
            weight_scale = None
        elif weight_scale_list is None and not (is_fp8 and self.convert_to_fp8):
            # bf16 and not convert to fp8
            weight = self.get_tp_cat_source(name, m_tp, chunk_dim, weight_list, need_transpose=need_transpose)
            weight_scale = None
        elif weight_scale_list is not None and (self.args.fp8_force_no_requant \
                or is_power_of_two(weight_scale_list[0]) == self.args.force_pow_2_scales):
            # fp8 and no quantization
            if (is_fp8 and fp8_ignore_tp) or ignore_tp:
                weight = weight_list[0] if weight_list is not None else None
                weight_scale = weight_scale_list[0] if weight_scale_list is not None else None
            else:
                # TODO: Generalize the currently fixed FP8 quantization block size.
                BLOCK_SIZE = 128
                for i in range(len(weight_list)):
                    _w_dim0, _w_dim1 = weight_list[i].size()
                    _ws_dim0, _ws_dim1 = _w_dim0 // BLOCK_SIZE, _w_dim1 // BLOCK_SIZE
                    weight_scale_list[i] = weight_scale_list[i][:_ws_dim0, :_ws_dim1]
                weight = self.get_tp_cat_source(name, m_tp, chunk_dim, weight_list, need_transpose=need_transpose)
                weight_scale = self.get_tp_cat_source(
                    name, m_tp, chunk_dim, weight_scale_list,
                    need_transpose=need_transpose,
                )
        else:
            # need quantization. fp8 or bf16 convert_to_fp8
            weight_bf16 = self.convert_fp8s_to_bf16(
                name, m_tp, chunk_dim, weight_list, weight_scale_list,
                need_transpose=need_transpose,
            )
            weight, weight_scale = convert_bf16_to_fp8(
                    weight_bf16, method=self.args.quant_method, amax_epsilon=self.args.amax_epsilon,
                    force_pow_2_scales=self.args.force_pow_2_scales)
            weight = weight.view(torch.float8_e4m3fn)

        bias_chunk_dim = self.tensor_parallel_dim.get(f"{name}.{BIAS}", None)
        if bias_chunk_dim is None:
            # Don't chunk bias
            bias = bias_list[0] if bias_list is not None else None
        elif bias_list is not None:
            bias = self.get_tp_cat_source(name, m_tp, bias_chunk_dim, bias_list, need_transpose=need_transpose)
        else:
            bias = None
        
        return weight, bias, weight_scale

    def lora_merge(
        self,
        base_weight: torch.Tensor,
        linear_out: torch.Tensor,
        linear_in: torch.Tensor,
        alpha: int,
        dim: int,
    ) -> torch.Tensor:
        """
        Merges the LoRA adapter weights with the base model weights.

        Args:
            base_weight (torch.Tensor): The base model weights.
            linear_out (torch.Tensor): LoRA's B matrix.
            linear_in (torch.Tensor): LoRA's A matrix.
            alpha (int): Weighting factor for the low-rank projection.
            dim (int): Dimension of the low-rank projection space.

        Returns:
            torch.Tensor: The merged weights.
        """
        lora_weight = alpha / dim * (linear_out @ linear_in)
        return base_weight + lora_weight
