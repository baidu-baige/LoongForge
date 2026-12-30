# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Megatron training arguments and model configuration on CPU."""

import sys
from argparse import Namespace
from pathlib import Path

import pytest
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.attention import SelfAttentionSubmodules
from megatron.core.transformer.identity_op import IdentityOp
from megatron.training import arguments
from omegaconf import OmegaConf
from packaging.version import Version

from loongforge.engines.megatron import parser
from loongforge.engines.megatron.utils import global_vars
from loongforge.models.catalog import get_config_from_model_name, get_config_path
from loongforge.models.common.peft.lora_config import VLMLoraConfig
from loongforge.models.common.vlm_model_config import VLMModelConfig
from loongforge.models.encoder.internvl_vision_models.intern_vision_attention import InternSelfAttention
from loongforge.models.foundation import Qwen2Config
from loongforge.models.foundation.deepseek_v41 import DeepseekV41Config


@pytest.fixture(autouse=True)
def configure_training_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOONGFORGE_PATH", str(Path(__file__).resolve().parents[3]))
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "-1")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "-1")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS_DICT", None)
    monkeypatch.setattr(global_vars, "_GLOBAL_HYDRA_CONFIG", None)
    monkeypatch.setattr(global_vars, "_GLOBAL_MODEL_CONFIG", None)


def parse_training_config(
    monkeypatch: pytest.MonkeyPatch, *flags: str
) -> tuple[Namespace, TransformerConfig | VLMModelConfig]:
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--micro-batch-size", "1", "--seq-length", "128", "--no-rope-fusion", *flags],
    )
    args = parser.parse_train_args()
    parser.parse_args_from_config(args)
    return args, global_vars.get_model_config()


@pytest.mark.parametrize(
    ("flags", "hidden_dropout"),
    [
        (("--hidden-dropout", "0.2"), 0.0),
        (("--hidden-dropout", "0.2", "hidden_dropout=0.15"), 0.15),
        (("~hidden_dropout", "--hidden-dropout", "0.2"), 0.2),
        (("~hidden_dropout",), 0.1),
    ],
)
def test_model_yaml_overrides_parser_values(
    monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...], hidden_dropout: float
) -> None:
    args, config = parse_training_config(
        monkeypatch, "--model-name", "qwen2.5-7b", "--max-position-embeddings", "128", *flags
    )

    assert isinstance(config, Qwen2Config)
    assert config.hidden_dropout == args.hidden_dropout == hidden_dropout


def test_nested_model_yaml_is_applied_before_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Nested model fields must reach Megatron validation with root-level options."""
    model = OmegaConf.load(get_config_path("qwen2.5-7b"))
    filename = tmp_path / "nested.yaml"
    del model.rotary_base
    OmegaConf.save(
        {"model": model, "max_position_embeddings": 256, "hidden_dropout": 0.3, "rotary_base": 20000}, filename
    )

    args, config = parse_training_config(monkeypatch, "--config-file", str(filename), "model.hidden_dropout=0.15")

    assert isinstance(config, Qwen2Config)
    assert config.num_layers == args.num_layers == 28
    assert config.hidden_dropout == args.hidden_dropout == 0.15
    assert args.max_position_embeddings == 256
    assert config.rotary_base == args.rotary_base == 20000


def test_null_ffn_size_preserves_transformer_config_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit null preserves the config class's FFN width under SwiGLU."""
    args, config = parse_training_config(
        monkeypatch, "--model-name", "qwen2.5-7b", "--max-position-embeddings", "128", "ffn_hidden_size=null",
    )

    assert isinstance(config, Qwen2Config)
    assert args.ffn_hidden_size == 9536
    assert config.ffn_hidden_size == 14336


def test_null_moe_ffn_size_uses_model_ffn_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit null expert width follows the FFN width chosen by the config class."""
    args, config = parse_training_config(
        monkeypatch, "--model-name", "qwen3-30b-a3b", "--max-position-embeddings", "128",
        "--moe-token-dispatcher-type", "alltoall", "ffn_hidden_size=null", "moe_ffn_hidden_size=null",
    )

    assert args.ffn_hidden_size == args.moe_ffn_hidden_size == 5440
    assert config.ffn_hidden_size == config.moe_ffn_hidden_size == 8192


def test_deepseek_yaml_does_not_reenable_sequence_parallel(monkeypatch: pytest.MonkeyPatch) -> None:
    """At TP=1 the raw DeepSeek YAML used to undo Megatron's sequence parallel fallback."""
    args, config = parse_training_config(
        monkeypatch, "--model-name", "deepseek-v4.1-flash", "--bf16", "--moe-token-dispatcher-type", "alltoall",
        "vision_config.num_hidden_layers=2",
    )

    assert global_vars.get_hydra_config().sequence_parallel is True
    assert isinstance(config, DeepseekV41Config)
    assert config.vision_config["num_hidden_layers"] == 2
    assert args.sequence_parallel is config.sequence_parallel is False
    assert config.layernorm_epsilon == 1e-20


def test_non_interleaved_pipeline_keeps_p2p_overlap_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """The non-interleaved schedule requires overlap and batched P2P to agree with Megatron validation."""
    args, config = parse_training_config(
        monkeypatch, "--model-name", "qwen2.5-7b", "--max-position-embeddings", "128",
        "--pipeline-model-parallel-size", "2", "+overlap_p2p_comm=true",
    )

    assert args.overlap_p2p_comm is config.overlap_p2p_comm is False
    assert config.batch_p2p_comm is True


def test_interleaved_pipeline_rejects_conflicting_communication(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="batch_p2p_comm and overlap_p2p_comm"):
        parse_training_config(
            monkeypatch, "--model-name", "qwen2.5-7b", "--max-position-embeddings", "128",
            "--pipeline-model-parallel-size", "2", "--num-virtual-stages-per-pipeline-rank", "2",
            "+overlap_p2p_comm=true", "+batch_p2p_comm=true",
        )


def test_disabling_gqa_uses_one_kv_head_per_attention_head(monkeypatch: pytest.MonkeyPatch) -> None:
    _, config = parse_training_config(
        monkeypatch, "--model-name", "qwen2.5-7b", "--max-position-embeddings", "128", "group_query_attention=false",
    )

    assert config.num_query_groups == config.num_attention_heads == 28


def test_model_construction_respects_validated_gqa_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model used the YAML group count after training arguments disabled GQA."""
    monkeypatch.setattr(
        sys, "argv", [
            "train.py", "--model-name", "qwen2.5-7b", "--max-position-embeddings", "128",
            "--micro-batch-size", "1", "--seq-length", "128", "--no-rope-fusion",
        ],
    )
    args = parser.parse_train_args(args_defaults={"group_query_attention": False})
    parser.parse_args_from_config(args)
    config = global_vars.get_model_config()

    assert args.group_query_attention is False
    assert config.num_query_groups == config.num_attention_heads == 28


def test_fp8_config_keeps_fsdp2_parameter_gather_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """The YAML alias must retain Megatron's FSDP2 fallback after validation."""
    monkeypatch.setattr(arguments, "is_te_min_version", lambda version: Version("2.9") >= Version(version))
    args, config = parse_training_config(
        monkeypatch, "--model-name", "qwen2.5-7b", "--max-position-embeddings", "128", "--use-torch-fsdp2",
        "--ckpt-format", "torch_dist", "--no-gradient-accumulation-fusion", "+fp8_param=true", "+fp8=e4m3",
    )

    assert args.fp8_param_gather is config.fp8_param is False
    assert config.fp8 == "e4m3"


def test_absolute_position_embeddings_keep_rope_fusion_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """A YAML override must not reenable RoPE fusion after Megatron disables it."""
    args, config = parse_training_config(
        monkeypatch, "--model-name", "qwen2.5-7b", "--max-position-embeddings", "128", "--bf16",
        "+apply_rope_fusion=true", "position_embedding_type=learned_absolute", "add_position_embedding=true",
    )

    assert global_vars.get_hydra_config().apply_rope_fusion is True
    assert args.apply_rope_fusion is config.apply_rope_fusion is False


def test_composed_vlm_config_loads_lora_and_uses_component_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """VLM Transformer components use separate arguments and LoRA uses its own YAML."""
    args, config = parse_training_config(
        monkeypatch, "--model-name", "qwen2.5-vl-3b-lora", "--max-position-embeddings", "128",
        "+micro_batch_size=2", "+hidden_dropout=0.4", "+add_qkv_bias=false",
        "model.foundation.hidden_dropout=0.15", "model.image_encoder.hidden_dropout=0.25",
        "model.image_encoder.apply_rope_fusion=false", "+model.image_encoder.sequence_parallel=true",
        "model.peft_config.dropout=0.3",
    )

    assert isinstance(config, VLMModelConfig)
    assert all(component.micro_batch_size == 2 for component in global_vars.get_args_dict().values())
    assert config.foundation.hidden_dropout == args.hidden_dropout == 0.15
    assert config.image_encoder.hidden_dropout == 0.25
    assert config.image_projector.hidden_dropout == 0.4
    assert config.image_projector.add_qkv_bias is False
    assert config.image_encoder.add_qkv_bias is True
    assert config.image_encoder.num_query_groups == 16
    assert config.image_encoder.sequence_parallel is False
    assert isinstance(config.peft_config, VLMLoraConfig)
    assert config.peft_config.apply_to_foundation is True
    assert config.peft_config.dropout == 0.3


def test_flat_vlm_inherits_training_options_without_copying_lora(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A flat VLM owns its LoRA config while its components inherit the shared batch size."""
    parser.register_custom_resolvers()
    config_dir, config_name = get_config_from_model_name("qwen2.5-vl-3b-lora")
    model = parser.load_and_merge_config(config_dir, config_name, []).model
    filename = tmp_path / "vlm.yaml"
    OmegaConf.save(model, filename)

    args, config = parse_training_config(
        monkeypatch, "--config-file", str(filename), "--max-position-embeddings", "128", "+micro_batch_size=2",
    )
    assert args.micro_batch_size == 2
    assert isinstance(config.peft_config, VLMLoraConfig)
    assert config.foundation.peft_config is None
    assert config.image_encoder.peft_config is None


def test_decoder_pipeline_split_stays_on_vlm_foundation(monkeypatch: pytest.MonkeyPatch) -> None:
    """A single-stage vision component must not inherit the decoder's first or last stage depth."""
    _, config = parse_training_config(
        monkeypatch, "--model-name", "qwen2.5-vl-3b", "--max-position-embeddings", "128", "--bf16",
        "--pipeline-model-parallel-size", "2", "--decoder-first-pipeline-num-layers", "12",
        "--decoder-last-pipeline-num-layers", "24", "model.image_encoder.apply_rope_fusion=false",
    )

    assert config.foundation.pipeline_model_parallel_size == 2
    assert config.foundation.num_layers_in_first_pipeline_stage == 12
    assert config.foundation.num_layers_in_last_pipeline_stage == 24
    for component in (config.image_encoder, config.image_projector):
        assert component.pipeline_model_parallel_size == 1
        assert component.num_layers_in_first_pipeline_stage is None
        assert component.num_layers_in_last_pipeline_stage is None


def test_image_encoder_keeps_validated_parallel_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The image encoder must use the parallel sizes enforced by component validation."""
    _, config = parse_training_config(
        monkeypatch, "--model-name", "qwen2.5-vl-3b-lora", "--max-position-embeddings", "128", "--bf16",
        "+model.image_encoder.pipeline_model_parallel_size=2", "+model.image_encoder.context_parallel_size=2",
        "model.image_encoder.apply_rope_fusion=false", "model.image_encoder.num_query_groups=null",
    )

    image_encoder_yaml = global_vars.get_hydra_config().model.image_encoder
    assert image_encoder_yaml.pipeline_model_parallel_size == image_encoder_yaml.context_parallel_size == 2
    image_encoder_args = global_vars.get_args_dict()["image_encoder"]
    assert image_encoder_args.pipeline_model_parallel_size == config.image_encoder.pipeline_model_parallel_size == 1
    assert image_encoder_args.context_parallel_size == config.image_encoder.context_parallel_size == 1
    assert image_encoder_args.num_query_groups == 1
    assert config.image_encoder.num_query_groups == config.image_encoder.num_attention_heads == 16


@pytest.mark.parametrize(
    ("flags", "communication"),
    [
        (("+cp_comm_type=[p2p]",), "p2p"),
        (("--cp-comm-type", "p2p", "all_gather"), ["p2p", "all_gather"]),
        (("+cp_comm_type=[p2p,all_gather]",), ["p2p", "all_gather"]),
    ],
)
def test_context_parallel_communication_choices(
    monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...], communication: str | list[str]
) -> None:
    """Single CP choices apply to every layer and lists keep per-layer choices."""
    _, config = parse_training_config(
        monkeypatch, "--model-name", "qwen2.5-7b", "--max-position-embeddings", "128",
        "--context-parallel-size", "2", "num_layers=2", *flags,
    )

    assert config.cp_comm_type == communication
    assert type(config.cp_comm_type) is type(communication)


@pytest.mark.parametrize("model_key", ["fp8_param_gather", "fp8_param"])
def test_nested_fp8_alias_uses_model_scope(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model_key: str) -> None:
    """Either model spelling wins without resolving the shadowed root value."""
    model = OmegaConf.load(get_config_path("qwen2.5-7b"))
    model[model_key] = True
    filename = tmp_path / "nested.yaml"
    OmegaConf.save({"fp8_param_gather": "${unused_root_value}", "fp8_param": False, "model": model}, filename)

    parsed_args, config = parse_training_config(
        monkeypatch, "--config-file", str(filename), "--max-position-embeddings", "128",
        "--use-distributed-optimizer", "+model.fp8=e4m3",
    )

    assert parsed_args.fp8_param_gather is config.fp8_param is True


def test_composed_vlm_keeps_visual_rope_fusion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vision RoPE is applied by the vision layers when text RoPE is disabled."""
    args, config = parse_training_config(
        monkeypatch, "--model-name", "qwen3-vl-30b-a3b", "--max-position-embeddings", "128",
        "--moe-token-dispatcher-type", "alltoall", "+model.foundation.sequence_parallel=true",
    )

    assert config.model_type == "qwen3_vl"
    assert args.sequence_parallel is config.foundation.sequence_parallel is False
    assert config.image_encoder.apply_rope_fusion is True


def test_internvit_6b_qkv_projection_omits_bias(monkeypatch: pytest.MonkeyPatch) -> None:
    from torch import nn

    _, config = parse_training_config(
        monkeypatch, "--model-name", "internvl2.5-26b", "--max-position-embeddings", "128",
        "+model.image_encoder.image_token_id=42",
    )

    class QKVProjection(nn.Linear):
        def __init__(self, in_features, out_features, *, bias, **kwargs):
            super().__init__(in_features, out_features, bias=bias, device="meta")

    groups = ProcessGroupCollection()
    groups.tp = groups.cp = None
    attention = InternSelfAttention(
        config.image_encoder,
        SelfAttentionSubmodules(linear_qkv=QKVProjection, core_attention=IdentityOp, linear_proj=IdentityOp),
        layer_number=1,
        pg_collection=groups,
    )
    assert config.image_encoder.add_bias_linear is True
    assert attention.linear_qkv.bias is None


def test_disabled_moe_expert_alias_keeps_validated_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """A YAML alias cannot restore an expert count that validation disabled."""
    parsed_args, config = parse_training_config(
        monkeypatch, "--model-name", "qwen2.5-7b", "--max-position-embeddings", "128",
        "num_experts=0", "+num_moe_experts=0",
    )

    assert parsed_args.num_experts is config.num_moe_experts is None


@pytest.mark.parametrize("expert_option", ["num_experts=64", "+num_moe_experts=64"])
def test_hydra_expert_count_override(monkeypatch: pytest.MonkeyPatch, expert_option: str) -> None:
    """A requested expert count must take effect or fail before model construction."""
    flags = (
        "--model-name", "qwen3-30b-a3b", "--max-position-embeddings", "128",
        "--moe-token-dispatcher-type", "alltoall",
    )
    if expert_option.startswith("+"):
        with pytest.raises(ValueError, match="Conflicting model options.*Use 'num_experts' only"):
            parse_training_config(monkeypatch, *flags, expert_option)
    else:
        args, config = parse_training_config(monkeypatch, *flags, expert_option)
        assert args.num_experts == config.num_moe_experts == 64
