# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""model-name → (YAML path, ModelConfig class, DataConfig class) routing.

MODEL_SCHEMA is the single place that binds a model name to:
  - its shared YAML file (with ``model:`` / ``data:`` sections), and
  - the two typed config classes that the YAML sections are merged into.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Type

from loongforge.embodied.model.pi05.model_configuration_pi05 import Pi05ModelConfig
from loongforge.embodied.model.vlda.model_configuration_vlda import VLDAModelConfig
from loongforge.embodied.data.datasets.vlda.transforms.data_configuration_vlda import VLDADataConfig
from loongforge.embodied.data.datasets.pi05.transforms.data_configuration_pi05 import Pi05DataConfig
from loongforge.embodied.model.gr00t_n1_6.model_configuration_gr00t_n1_6 import GrootN1d6ModelConfig
from loongforge.embodied.data.datasets.gr00t_n1_6.transforms.data_configuration_gr00t_n1_6 import GrootN1d6DataConfig
from loongforge.embodied.model.xvla.model_configuration_xvla import XvlaModelConfig
from loongforge.embodied.data.datasets.xvla.transforms.data_configuration_xvla import XvlaDataConfig
from loongforge.embodied.model.fastwam.modeling_configuration_fastwam import FastWAMModelConfig
from loongforge.embodied.data.datasets.fastwam.transforms.data_configuration_fastwam import FastWAMDataConfig
from loongforge.embodied.model.gr00t_n1_7.model_configuration_gr00t_n1_7 import GrootN1d7Config
from loongforge.embodied.data.datasets.gr00t_n1_7.transforms.data_configuration_gr00t_n1_7 import (
    GrootN1d7DataConfig,
)
from loongforge.embodied.model.cosmos3.modeling_configuration_cosmos3 import Cosmos3ModelConfig
from loongforge.embodied.data.datasets.cosmos3.data_configuration_cosmos3 import Cosmos3DroidConfig
from loongforge.embodied.model.dreamzero.model_configuration_dreamzero import DreamZeroConfig
from loongforge.embodied.data.datasets.dreamzero.transforms.data_configuration_dreamzero import DreamZeroDataConfig
from loongforge.embodied.model.lingbot_va.model_configuration_lingbot_va import LingBotVAModelConfig
from loongforge.embodied.data.datasets.lingbot_va.transforms.data_configuration_lingbot_va import LingBotVADataConfig
from loongforge.embodied.model.wall_oss_0_5.model_configuration_wall_oss_0_5 import WallOss05ModelConfig
from loongforge.embodied.data.datasets.wall_oss_0_5.transforms.data_configuration_wall_oss_0_5 import (
    WallOss05DataConfig,
)
from loongforge.embodied.model.giga_brain07.model_configuration_giga_brain07 import (
    GigaBrain07ModelConfig,
)
from loongforge.embodied.data.datasets.giga_brain07.transforms.data_configuration_giga_brain07 import (
    GigaBrain07DataConfig,
)
from loongforge.embodied.model.lingbot_vla_v2.model_configuration_lingbot_vla_v2 import (
    LingbotVLAV2ModelConfig,
)
from loongforge.embodied.data.datasets.lingbot_vla_v2.transforms.data_configuration_lingbot_vla_v2 import (
    LingbotVLAV2DataConfig,
)

from loongforge.embodied.data.datasets.vpp2.transforms.data_configuration_vpp2 import (
    VPP2DataConfig,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.data_configuration_internw0_delta import (
    InternW0DataConfig,
    resolve_internw0_model_config,
)

from loongforge.embodied.model.arch.factory import (
    FastwamConfig,
    InternW0DeltaConfig,
    LingbotVaConfig,
    Vpp2Config,
)

from loongforge.embodied.train.training_args import TrainingArgs

_CONFIGS_DIR = (
    Path(__file__).resolve().parent.parent.parent.parent
    / "configs" / "models" / "embodied"
)


@dataclass(frozen=True)
class ModelSchema:
    """Binding of a model name to its YAML file, typed configs, and optional model config resolver."""

    yaml_file: str
    model_config_cls: Type
    data_config_cls: Type
    # Some recipes choose frozen encoders from the data configuration before model construction.
    resolve_model_config: Callable[[TrainingArgs, Any, Any], Any] | None = None


MODEL_SCHEMA = {
    "lingbot_va_robotwin": ModelSchema(
        "lingbot_va_robotwin.yaml", LingBotVAModelConfig, LingBotVADataConfig
    ),
    "lingbot_va_libero": ModelSchema(
        "lingbot_va_libero.yaml", LingBotVAModelConfig, LingBotVADataConfig
    ),
    "lingbot_vla_v2": ModelSchema(
        "lingbot_vla_v2.yaml", LingbotVLAV2ModelConfig, LingbotVLAV2DataConfig
    ),
    "pi05": ModelSchema("pi05.yaml", Pi05ModelConfig, Pi05DataConfig),
    "vlda": ModelSchema("vlda.yaml", VLDAModelConfig, VLDADataConfig),
    "gr00t_n1_6": ModelSchema("gr00t_n1_6.yaml", GrootN1d6ModelConfig, GrootN1d6DataConfig),
    "xvla": ModelSchema("xvla.yaml", XvlaModelConfig, XvlaDataConfig),
    # The legacy FastWAM implementation, reachable under its own key since
    # ``fastwam`` now selects the arch model below.
    "legacy_fastwam": ModelSchema("fastwam.yaml", FastWAMModelConfig, FastWAMDataConfig),
    "gr00t_n1_7": ModelSchema("gr00t_n1_7.yaml", GrootN1d7Config, GrootN1d7DataConfig),
    "cosmos3_nano": ModelSchema("cosmos3/nano.yaml", Cosmos3ModelConfig, Cosmos3DroidConfig),
    "dreamzero_lora_wan22_5b": ModelSchema(
        "dreamzero_wan22_5b.yaml", DreamZeroConfig, DreamZeroDataConfig
    ),
    "dreamzero_full_wan22_5b": ModelSchema(
        "dreamzero_wan22_5b.yaml", DreamZeroConfig, DreamZeroDataConfig
    ),
    "dreamzero_lora_wan21_14b": ModelSchema(
        "dreamzero_wan21_14b.yaml", DreamZeroConfig, DreamZeroDataConfig
    ),
    "dreamzero_full_wan21_14b": ModelSchema(
        "dreamzero_wan21_14b.yaml", DreamZeroConfig, DreamZeroDataConfig
    ),
    "dreamzero_libero_wan22_5b": ModelSchema(
        "dreamzero_libero_wan22_5b.yaml", DreamZeroConfig, DreamZeroDataConfig
    ),
    "dreamzero_agibot_wan21_14b": ModelSchema(
        "dreamzero_agibot_wan21_14b.yaml", DreamZeroConfig, DreamZeroDataConfig
    ),
    "dreamzero_yam_wan21_14b": ModelSchema(
        "dreamzero_yam_wan21_14b.yaml", DreamZeroConfig, DreamZeroDataConfig
    ),
    "wall_oss_0_5": ModelSchema("wall_oss_0_5.yaml", WallOss05ModelConfig, WallOss05DataConfig),
    "giga_brain07": ModelSchema(
        "giga_brain07.yaml", GigaBrain07ModelConfig, GigaBrain07DataConfig
    ),
    # Five-layer ``arch`` world models. Each model owns the data contract that
    # produces its stream inputs and condition caches.
    "vpp2": ModelSchema("arch/vpp2.yaml", Vpp2Config, VPP2DataConfig),
    # FastWAM's arch entry owns the ``fastwam`` key; the legacy implementation
    # is ``legacy_fastwam`` above. It consumes the same pixel-space batch, so it
    # reuses FastWAMDataConfig; the video visibility matches legacy cell for cell.
    "fastwam": ModelSchema(
        "arch/fastwam.yaml", FastwamConfig, FastWAMDataConfig
    ),
    "internw0_delta": ModelSchema(
        "arch/internw0_delta.yaml",
        InternW0DeltaConfig,
        InternW0DataConfig,
        resolve_model_config=resolve_internw0_model_config,
    ),
    # LingBot-VA on arch, next to the legacy ``lingbot_va_*`` entries above. It
    # reads the same cached-latent batches, so it reuses LingBotVADataConfig.
    "arch_lingbot_va_robotwin": ModelSchema(
        "arch/lingbot_va_robotwin.yaml", LingbotVaConfig, LingBotVADataConfig
    ),
    "arch_lingbot_va_libero": ModelSchema(
        "arch/lingbot_va_libero.yaml", LingbotVaConfig, LingBotVADataConfig
    ),
}


def get_model_schema(model_name: str) -> ModelSchema:
    """Look up the ModelSchema for a model name."""
    key = model_name.lower().replace("-", "_")
    if key not in MODEL_SCHEMA:
        available = ", ".join(sorted(MODEL_SCHEMA.keys()))
        raise ValueError(f"Unknown model-name '{model_name}'. Available: [{available}]")
    return MODEL_SCHEMA[key]


def get_config_path(model_name: str) -> str:
    """Look up config YAML path by model name."""
    schema = get_model_schema(model_name)
    path = _CONFIGS_DIR / schema.yaml_file
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    return str(path)
