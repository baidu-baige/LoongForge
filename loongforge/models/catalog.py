# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Model catalog and engine-aware configuration bindings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List


_CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs" / "models"


class _BaseFamilies(object):
    @classmethod
    def names(cls) -> List[str]:
        """Return all string-valued family names defined on the class."""
        return [
            value
            for name, value in vars(cls).items()
            if isinstance(value, str) and not name.startswith("__")
        ]


class LanguageModelFamilies(_BaseFamilies):
    """Language model families"""

    LLAMA = "llama"
    LLAMA2 = "llama2"
    LLAMA3 = "llama3"
    LLAMA3_1 = "llama3.1"
    QWEN = "qwen"
    QWEN1_5 = "qwen1.5"
    QWEN2 = "qwen2"
    QWEN2_5 = "qwen2.5"
    QWEN3 = "qwen3"
    QWEN3_NEXT = "qwen3_next"
    KIMI_K3_LLM = "kimi_k3_llm"
    DEEPSEEK = "deepseek"
    DEEPSEEK_V4 = "deepseek_v4"
    INTERNLM2_5 = "internlm2.5"
    MINIMAX = "minimax"
    MIMO = "mimo"
    GLM = "glm"
    GLM5_NEXT = "glm5_next"
    ERNIE5_5 = "ernie5_5"


class VisionLanguageModelFamilies(_BaseFamilies):
    """Vision language model families"""

    DEEPSEEK_V41 = "deepseek_v41"
    QWEN2_VL = "qwen2_vl"
    QWEN2_5_VL = "qwen2_5_vl"
    QWEN3_VL = "qwen3_vl"
    LLAVA_OV_1_5 = "llava_ov_1_5"
    VLM = "vlm"
    INTERN_VL = "intern_vl"
    ERNIE4_5_VL = "ernie4_5_vl"
    QWEN3_5 = "qwen3_5"
    MINICPM_V_4_6 = "minicpm_v_4_6"
    KIMI_K2_5 = "kimi_k2_5"
    KIMI_K2_6 = "kimi_k2_6"
    KIMI_K3 = "kimi_k3"


class DiffusionModelFamilies(_BaseFamilies):
    """Diffusion model families."""

    WAN2_1_I2V = "wan2_1_i2v"
    WAN2_2_I2V = "wan2_2_i2v"
    QWEN_IMAGE = "qwen_image"


class EmbodiedModelFamilies(_BaseFamilies):
    """Embodied model families."""

    PI05 = "pi05"
    GR00T_N1_6 = "Gr00tN1d6"
    GR00T_N1_7 = "Gr00tN1d7"
    XVLA = "xvla"
    VLDA = "vlda"
    FASTWAM = "fastwam"
    LINGBOT_VA = "lingbot_va"
    LINGBOT_VLA_V2 = "lingbot_vla_v2"
    COSMOS3 = "cosmos3"
    DREAMZERO = "dreamzero"
    WALL_OSS_0_5 = "wall_oss_0_5"
    VPP2 = "vpp2"
    GIGA_BRAIN07 = "giga_brain07"
    INTERNW0_DELTA = "internw0_delta"


def get_all_model_families() -> List[str]:
    """Return all family names defined in the catalog constants."""
    return [
        family
        for family_class in _BaseFamilies.__subclasses__()
        for family in family_class.names()
    ]


@dataclass(frozen=True, kw_only=True)
class ModelSpec:
    """Resolved engine, family, and default YAML for one public model name."""

    engine: str
    model_family: str
    yaml_file: str
    model_config_cls: str | None = None
    data_config_cls: str | None = None
    resolve_model_config: str | None = None


@dataclass(frozen=True, kw_only=True)
class TorchConfigBinding:
    """Torch catalog entry that names its config classes instead of deriving them from the YAML path.

    Class and hook references are ``"module:attribute"`` strings, imported only
    when the entry is parsed, so the catalog stays free of model imports.

    Attributes:
        yaml_file: Default YAML path relative to ``configs/models``.
        model_config_cls: Model config dataclass.
        data_config_cls: Data config dataclass.
        resolve_model_config: Optional ``(training_args, model_cfg, data_cfg) -> model_cfg``
            hook run after the frozen configs are built.
    """

    yaml_file: str
    model_config_cls: str
    data_config_cls: str
    resolve_model_config: str | None = None


@dataclass(frozen=True, kw_only=True)
class ComposableTorchBinding:
    """One public name bound to both a legacy YAML and a composable entry.

    Stored under the model's original family key, so the catalog registers no
    separate family for the composable implementation. ``model_family`` is the
    provider's ``MODEL_TYPE`` returned when the composable entry is selected.

    Attributes:
        model_family: Model family (provider ``MODEL_TYPE``) of the composable implementation.
        legacy_yaml: Legacy default YAML path relative to ``configs/models``.
        composable: Composable config binding.
    """

    model_family: str
    legacy_yaml: str
    composable: TorchConfigBinding


class TrainingEngine:
    """Engine names used by the model catalog and trainer registry."""

    MEGATRON = "megatron"
    TORCH = "torch"


MODEL_CONFIG_REGISTRY = {
    TrainingEngine.MEGATRON: {
        LanguageModelFamilies.DEEPSEEK: {
            "deepseek-v2": "deepseek2/deepseek_v2.yaml",
            "deepseek-v2-lite": "deepseek2/deepseek_v2_lite.yaml",
            "deepseek-v3": "deepseek3/deepseek_v3.yaml",
            "deepseek-v3.2-sparse": "deepseek3/deepseek_v3_2_sparse.yaml",
        },
        LanguageModelFamilies.DEEPSEEK_V4: {
            "deepseek-v4-flash": "deepseek4/deepseek_v4_flash_base.yaml",
            "deepseek-v4-flash-lite": "deepseek4/deepseek_v4_flash_lite.yaml",
            "deepseek-v4-flash-lite-2l": "deepseek4/deepseek_v4_flash_lite_2l.yaml",
            "deepseek-v4-flash-lite-4l": "deepseek4/deepseek_v4_flash_lite_4l.yaml",
            "deepseek-v4-flash-lite-6l": "deepseek4/deepseek_v4_flash_lite_6l.yaml",
            "deepseek-v4-pro": "deepseek4/deepseek_v4_pro_base.yaml",
        },
        LanguageModelFamilies.ERNIE5_5: {
            "ernie-5.5-flash-base": "ernie5_5/ernie5_5_flash_base.yaml",
        },
        LanguageModelFamilies.INTERNLM2_5: {
            "internlm2.5-8b": "internlm2.5/internlm2_5_8b.yaml",
            "internlm2.5-20b": "internlm2.5/internlm2_5_20b.yaml",
        },
        LanguageModelFamilies.LLAMA: {
            "llama2-7b": "llama2/llama2_7b.yaml",
            "llama2-13b": "llama2/llama2_13b.yaml",
            "llama2-70b": "llama2/llama2_70b.yaml",
            "llama3-8b": "llama3/llama3_8b.yaml",
            "llama3-70b": "llama3/llama3_70b.yaml",
            "llama3.1-8b": "llama3/llama3_1_8b.yaml",
            "llama3.1-70b": "llama3/llama3_1_70b.yaml",
            "llama3.1-405b": "llama3/llama3_1_405b.yaml",
        },
        LanguageModelFamilies.QWEN: {
            "qwen-1.8b": "qwen/qwen_1_8b.yaml",
            "qwen-7b": "qwen/qwen_7b.yaml",
            "qwen-14b": "qwen/qwen_14b.yaml",
            "qwen-72b": "qwen/qwen_72b.yaml",
            "qwen1.5-0.5b": "qwen/qwen1_5_0_5b.yaml",
            "qwen1.5-1.8b": "qwen/qwen1_5_1_8b.yaml",
            "qwen1.5-4b": "qwen/qwen1_5_4b.yaml",
            "qwen1.5-7b": "qwen/qwen1_5_7b.yaml",
            "qwen1.5-14b": "qwen/qwen1_5_14b.yaml",
            "qwen1.5-32b": "qwen/qwen1_5_32b.yaml",
            "qwen1.5-72b": "qwen/qwen1_5_72b.yaml",
            "qwen2-0.5b": "qwen2/qwen2_0_5b.yaml",
            "qwen2-1.5b": "qwen2/qwen2_1_5b.yaml",
            "qwen2-7b": "qwen2/qwen2_7b.yaml",
            "qwen2-72b": "qwen2/qwen2_72b.yaml",
            "qwen2.5-0.5b": "qwen2.5/qwen2_5_0_5b.yaml",
            "qwen2.5-1.5b": "qwen2.5/qwen2_5_1_5b.yaml",
            "qwen2.5-3b": "qwen2.5/qwen2_5_3b.yaml",
            "qwen2.5-7b": "qwen2.5/qwen2_5_7b.yaml",
            "qwen2.5-14b": "qwen2.5/qwen2_5_14b.yaml",
            "qwen2.5-32b": "qwen2.5/qwen2_5_32b.yaml",
            "qwen2.5-72b": "qwen2.5/qwen2_5_72b.yaml",
            "qwen3-0.6b": "qwen3/qwen3_0_6b.yaml",
            "qwen3-1.7b": "qwen3/qwen3_1_7b.yaml",
            "qwen3-4b": "qwen3/qwen3_4b.yaml",
            "qwen3-8b": "qwen3/qwen3_8b.yaml",
            "qwen3-14b": "qwen3/qwen3_14b.yaml",
            "qwen3-30b-a3b": "qwen3/qwen3_30b_a3b.yaml",
            "qwen3-32b": "qwen3/qwen3_32b.yaml",
            "qwen3-235b-a22b": "qwen3/qwen3_235b_a22b.yaml",
            "qwen3-480b-a35b": "qwen3/qwen3_480b_a35b.yaml",
            "qwen3-coder-30b-a3b": "qwen3/qwen3_coder_30b_a3b.yaml",
        },
        LanguageModelFamilies.QWEN3_NEXT: {
            "qwen3-next-80b-a3b": "qwen3_next/qwen3_next_80b_a3b.yaml",
        },
        LanguageModelFamilies.MIMO: {
            "mimo": "mimo/mimo_7b.yaml",
        },
        LanguageModelFamilies.MINIMAX: {
            "minimax2.1-230b": "minimax/minimax_m2_1.yaml",
            "minimax2.5-230b": "minimax/minimax_m2_5.yaml",
            "minimax2.7-230b": "minimax/minimax_m2_7.yaml",
        },
        LanguageModelFamilies.GLM: {
            "glm5": "glm5/glm5.yaml",
            "glm5.2": "glm5.2/glm5_2.yaml",
        },
        LanguageModelFamilies.GLM5_NEXT: {
            "glm5.3-flash": "glm5_next/glm5.3_flash.yaml",
        },
        VisionLanguageModelFamilies.DEEPSEEK_V41: {
            "deepseek-v4.1-flash": "deepseek4.1/deepseek_v41_flash.yaml",
        },
        VisionLanguageModelFamilies.KIMI_K3: {
            "kimi-k3": "kimi_k3/kimi_k3.yaml",
        },
        VisionLanguageModelFamilies.QWEN3_5: {
            "qwen3.5-0.8b": "qwen3.5/qwen3_5_0_8b.yaml",
            "qwen3.5-2b": "qwen3.5/qwen3_5_2b.yaml",
            "qwen3.5-4b": "qwen3.5/qwen3_5_4b.yaml",
            "qwen3.5-9b": "qwen3.5/qwen3_5_9b.yaml",
            "qwen3.5-27b": "qwen3.5/qwen3_5_27b.yaml",
            "qwen3.5-35b-a3b": "qwen3.5/qwen3_5_35b_a3b.yaml",
            "qwen3.5-122b-a10b": "qwen3.5/qwen3_5_122b_a10b.yaml",
            "qwen3.5-397b-a17b": "qwen3.5/qwen3_5_397b_a17b.yaml",
            "qwen3.6-27b": "qwen3.6/qwen3_6_27b.yaml",
            "qwen3.6-35b-a3b": "qwen3.6/qwen3_6_35b_a3b.yaml",
            "qwen3.8-27b": "qwen3.8/qwen3_8_27b.yaml",
        },
        VisionLanguageModelFamilies.KIMI_K2_5: {
            "kimi-k2.5": "kimi_k2.5/kimi_k2_5.yaml",
        },
        VisionLanguageModelFamilies.KIMI_K2_6: {
            "kimi-k2.6": "kimi_k2.6/kimi_k2_6.yaml",
        },
        VisionLanguageModelFamilies.QWEN2_5_VL: {
            "qwen2.5-vl-3b": "qwen2.5vl/qwen2_5_vl_3b.yaml",
            "qwen2.5-vl-3b-lora": "qwen2.5vl/qwen2_5_vl_3b_lora.yaml",
            "qwen2.5-vl-7b": "qwen2.5vl/qwen2_5_vl_7b.yaml",
            "qwen2.5-vl-32b": "qwen2.5vl/qwen2_5_vl_32b.yaml",
            "qwen2.5-vl-72b": "qwen2.5vl/qwen2_5_vl_72b.yaml",
        },
        VisionLanguageModelFamilies.INTERN_VL: {
            "internvl2.5-8b": "internvl2.5/internvl2_5_8b.yaml",
            "internvl2.5-26b": "internvl2.5/internvl2_5_26b.yaml",
            "internvl2.5-38b": "internvl2.5/internvl2_5_38b.yaml",
            "internvl2.5-78b": "internvl2.5/internvl2_5_78b.yaml",
            "internvl3.5-8b": "internvl3.5/internvl3_5_8b.yaml",
            "internvl3.5-14b": "internvl3.5/internvl3_5_14b.yaml",
            "internvl3.5-30b-a3b": "internvl3.5/internvl3_5_30b_a3b.yaml",
            "internvl3.5-38b": "internvl3.5/internvl3_5_38b.yaml",
            "internvl3.5-241b-a28b": "internvl3.5/internvl3_5_241b_a28b.yaml",
        },
        VisionLanguageModelFamilies.LLAVA_OV_1_5: {
            "llava-onevision-1.5-4b": "llava_onevision/llava_onevision_1_5_4b.yaml",
        },
        VisionLanguageModelFamilies.QWEN3_VL: {
            "qwen3-vl-30b-a3b": "qwen3_vl/qwen3_vl_30b_a3b.yaml",
            "qwen3-vl-235b-a22b": "qwen3_vl/qwen3_vl_235b_a22b.yaml",
        },
        VisionLanguageModelFamilies.MINICPM_V_4_6: {
            "minicpm-v-4.6": "minicpm_v_4_6/minicpm_v_4_6.yaml",
        },
        DiffusionModelFamilies.WAN2_1_I2V: {
            "wan2-1-i2v": "wan/wan2_1_i2v.yaml",
        },
        DiffusionModelFamilies.WAN2_2_I2V: {
            "wan2-2-i2v": "wan/wan2_2_i2v.yaml",
        },
        DiffusionModelFamilies.QWEN_IMAGE: {
            "qwen-image-edit-2511": "qwen_image/qwen_image_edit_2511.yaml",
        },
    },
    TrainingEngine.TORCH: {
        EmbodiedModelFamilies.LINGBOT_VA: {
            "lingbot_va_robotwin": ComposableTorchBinding(
                model_family="lingbot_va_composable",
                legacy_yaml="lingbot_va/lingbot_va_robotwin.yaml",
                composable=TorchConfigBinding(
                    yaml_file="lingbot_va/composable/lingbot_va_robotwin.yaml",
                    model_config_cls=(
                        "loongforge.models.embodied.composable.factory.lingbot_va.config:LingBotVAConfig"
                    ),
                    data_config_cls=(
                        "loongforge.data.embodied.lingbot_va.transforms.data_configuration_lingbot_va:"
                        "LingBotVADataConfig"
                    ),
                    resolve_model_config=(
                        "loongforge.data.embodied.lingbot_va.transforms.data_configuration_lingbot_va:"
                        "resolve_lingbot_va_composable_model_config"
                    ),
                ),
            ),
            "lingbot_va_libero": ComposableTorchBinding(
                model_family="lingbot_va_composable",
                legacy_yaml="lingbot_va/lingbot_va_libero.yaml",
                composable=TorchConfigBinding(
                    yaml_file="lingbot_va/composable/lingbot_va_libero.yaml",
                    model_config_cls=(
                        "loongforge.models.embodied.composable.factory.lingbot_va.config:LingBotVAConfig"
                    ),
                    data_config_cls=(
                        "loongforge.data.embodied.lingbot_va.transforms.data_configuration_lingbot_va:"
                        "LingBotVADataConfig"
                    ),
                    resolve_model_config=(
                        "loongforge.data.embodied.lingbot_va.transforms.data_configuration_lingbot_va:"
                        "resolve_lingbot_va_composable_model_config"
                    ),
                ),
            ),
        },
        EmbodiedModelFamilies.LINGBOT_VLA_V2: {
            "lingbot_vla_v2": "lingbot_vla_v2/lingbot_vla_v2.yaml",
        },
        EmbodiedModelFamilies.PI05: {
            "pi05": ComposableTorchBinding(
                model_family="pi05_composable",
                legacy_yaml="pi05/pi05.yaml",
                composable=TorchConfigBinding(
                    yaml_file="pi05/composable/pi05.yaml",
                    model_config_cls="loongforge.models.embodied.composable.factory.pi05.config:Pi05ArchConfig",
                    data_config_cls=(
                        "loongforge.data.embodied.pi05.transforms.data_configuration_pi05:Pi05DataConfig"
                    ),
                    resolve_model_config=(
                        "loongforge.data.embodied.pi05.transforms.data_configuration_pi05:"
                        "resolve_pi05_composable_model_config"
                    ),
                ),
            ),
        },
        EmbodiedModelFamilies.VLDA: {
            "vlda": "vlda/vlda.yaml",
        },
        EmbodiedModelFamilies.GR00T_N1_6: {
            "gr00t_n1_6": "gr00t_n1_6/gr00t_n1_6.yaml",
        },
        EmbodiedModelFamilies.XVLA: {
            "xvla": "xvla/xvla.yaml",
        },
        EmbodiedModelFamilies.FASTWAM: {
            "fastwam": ComposableTorchBinding(
                model_family="fastwam_composable",
                legacy_yaml="fastwam/fastwam.yaml",
                composable=TorchConfigBinding(
                    yaml_file="fastwam/composable/fastwam.yaml",
                    model_config_cls=(
                        "loongforge.models.embodied.composable.factory.fastwam.config:FastwamConfig"
                    ),
                    data_config_cls=(
                        "loongforge.data.embodied.fastwam.transforms.data_configuration_fastwam:FastWAMDataConfig"
                    ),
                ),
            ),
        },
        EmbodiedModelFamilies.GR00T_N1_7: {
            "gr00t_n1_7": ComposableTorchBinding(
                model_family="gr00t_n1_7_composable",
                legacy_yaml="gr00t_n1_7/gr00t_n1_7.yaml",
                composable=TorchConfigBinding(
                    yaml_file="gr00t_n1_7/composable/gr00t_n1_7.yaml",
                    model_config_cls=(
                        "loongforge.models.embodied.composable.factory.gr00t_n1_7.config:Gr00tN1d7ArchConfig"
                    ),
                    data_config_cls=(
                        "loongforge.data.embodied.gr00t_n1_7.transforms.data_configuration_gr00t_n1_7:"
                        "GrootN1d7DataConfig"
                    ),
                ),
            ),
        },
        EmbodiedModelFamilies.COSMOS3: {
            "cosmos3_nano": "cosmos3/nano.yaml",
        },
        EmbodiedModelFamilies.DREAMZERO: {
            "dreamzero_lora_wan22_5b": "dreamzero/dreamzero_wan22_5b.yaml",
            "dreamzero_full_wan22_5b": "dreamzero/dreamzero_wan22_5b.yaml",
            "dreamzero_lora_wan21_14b": "dreamzero/dreamzero_wan21_14b.yaml",
            "dreamzero_full_wan21_14b": "dreamzero/dreamzero_wan21_14b.yaml",
            "dreamzero_libero_wan22_5b": "dreamzero/dreamzero_libero_wan22_5b.yaml",
            "dreamzero_agibot_wan21_14b": "dreamzero/dreamzero_agibot_wan21_14b.yaml",
            "dreamzero_yam_wan21_14b": "dreamzero/dreamzero_yam_wan21_14b.yaml",
        },
        EmbodiedModelFamilies.WALL_OSS_0_5: {
            "wall_oss_0_5": "wall_oss_0_5/wall_oss_0_5.yaml",
        },
        EmbodiedModelFamilies.VPP2: {
            "vpp2": ComposableTorchBinding(
                model_family="vpp2_composable",
                legacy_yaml="vpp2/vpp2.yaml",
                composable=TorchConfigBinding(
                    yaml_file="vpp2/composable/vpp2.yaml",
                    model_config_cls=(
                        "loongforge.models.embodied.composable.factory.vpp2.config:Vpp2Config"
                    ),
                    data_config_cls=(
                        "loongforge.data.embodied.vpp2.transforms.data_configuration_vpp2:VPP2DataConfig"
                    ),
                ),
            ),
        },
        EmbodiedModelFamilies.GIGA_BRAIN07: {
            "giga_brain07": "giga_brain07/giga_brain07.yaml",
        },
        # Composable-only model (``models/embodied/composable``). The YAML layout
        # says nothing about the config classes, so the entry names them
        # explicitly.
        EmbodiedModelFamilies.INTERNW0_DELTA: {
            "internw0_delta": TorchConfigBinding(
                yaml_file="internw0_delta/composable/internw0_delta.yaml",
                model_config_cls=(
                    "loongforge.models.embodied.composable.factory.internw0_delta.config:InternW0DeltaConfig"
                ),
                data_config_cls=(
                    "loongforge.data.embodied.internw0_delta.transforms."
                    "data_configuration_internw0_delta:InternW0DataConfig"
                ),
                resolve_model_config=(
                    "loongforge.data.embodied.internw0_delta.transforms."
                    "data_configuration_internw0_delta:resolve_internw0_model_config"
                ),
            ),
        },
    },
}


_COMPOSABLE_DIR = "composable"


def _is_composable(config_file: str | Path) -> bool:
    """Return whether a config path lies under a directory named ``composable``."""
    return _COMPOSABLE_DIR in Path(config_file).parent.parts


def get_composable_model_families() -> List[str]:
    """Return the model families selected by the composable bindings in the catalog."""
    families = []
    for models in MODEL_CONFIG_REGISTRY[TrainingEngine.TORCH].values():
        for entry in models.values():
            if isinstance(entry, ComposableTorchBinding) and entry.model_family not in families:
                families.append(entry.model_family)
    return families


def get_model_spec(model_name: str, config_file: str | None = None) -> ModelSpec:
    """Resolve a public model name to its engine, family, and default YAML.

    A Torch name may hold a legacy YAML and a composable binding under its
    original family key. ``config_file`` under a directory named
    ``composable`` selects the composable binding and its model family; any
    other path, or none, selects the legacy YAML. A name with a single binding
    ignores ``config_file``.

    Raises:
        KeyError: The name is not registered.
        ValueError: The name is registered in more than one family.
    """
    name = model_name.lower()
    for engine, families in MODEL_CONFIG_REGISTRY.items():
        lookup_name = name.replace("-", "_") if engine == TrainingEngine.TORCH else name
        matches = [(family, models[lookup_name]) for family, models in families.items() if lookup_name in models]
        if not matches:
            continue
        if len(matches) > 1:
            raise ValueError(
                f"model_name {model_name!r} is registered in families "
                f"{[family for family, _ in matches]}; expected exactly one."
            )
        model_family, entry = matches[0]
        if isinstance(entry, ComposableTorchBinding):
            if config_file is not None and _is_composable(config_file):
                model_family = entry.model_family
                entry = entry.composable
            else:
                entry = entry.legacy_yaml
        if isinstance(entry, TorchConfigBinding):
            return ModelSpec(
                engine=engine,
                model_family=model_family,
                yaml_file=entry.yaml_file,
                model_config_cls=entry.model_config_cls,
                data_config_cls=entry.data_config_cls,
                resolve_model_config=entry.resolve_model_config,
            )
        return ModelSpec(engine=engine, model_family=model_family, yaml_file=entry)
    available = sorted(
        {name for families in MODEL_CONFIG_REGISTRY.values() for models in families.values() for name in models}
    )
    raise KeyError(
        f"Unknown model_name {model_name!r}. Register it in "
        f"{__name__}.MODEL_CONFIG_REGISTRY. Available: {available}"
    )


def get_config_from_model_name(model_name: str):
    """Return the Hydra config directory and name for a Megatron model."""
    spec = get_model_spec(model_name)
    if spec.engine != TrainingEngine.MEGATRON:
        raise ValueError(f"Model {model_name!r} does not use Megatron configs")
    config_file = _CONFIGS_DIR / spec.yaml_file
    return str(config_file.parent), config_file.stem


def get_config_path(model_name: str | ModelSpec) -> str:
    """Return the existing default YAML path for a model name or spec."""
    spec = get_model_spec(model_name) if isinstance(model_name, str) else model_name
    config_file = _CONFIGS_DIR / spec.yaml_file
    if not config_file.is_file():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    return str(config_file)
