# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Resolve foundation models and their Transformers registrations on demand."""

from functools import cache
from importlib import import_module

from transformers import AutoModel, PretrainedConfig


_MODELS = (
    ("qwen2", "Qwen2Config", "Qwen2Model"),
    ("qwen3", "Qwen3Config", "Qwen3Model"),
    ("qwen3_5", "Qwen35Config", "Qwen35Model"),
    ("qwen3_next", "Qwen3NextConfig", "Qwen3NextModel"),
    ("kimi_k3", "KimiK3Config", "KimiK3Model"),
    ("deepseek", "DeepseekConfig", "DeepseekModelWithMTP"),
    ("deepseek_v4", "DeepseekV4Config", "DeepseekV4Model"),
    ("deepseek_v41", "DeepseekV41Config", "DeepseekV41Model"),
    ("mimo", "MimoConfig", "MimoModelWithMTP"),
    ("minimax", "MinimaxConfig", "MinimaxModelWithMTP"),
    ("llama", "LLaMAConfig", "LLaMAModel"),
    ("internlm", "InternLMConfig", "InternLMModel"),
    ("ernie4_5_vl", "ErnieMoeConfig", "ErnieMoeModel"),
    ("ernie5_5", "Ernie55Config", "Ernie55Model"),
    ("glm", "GlmConfig", "GlmModelWithMTP"),
    ("glm5_next", "Glm5NextConfig", "Glm5NextModel"),
)


@cache
def _register(module_name: str, config_name: str, model_name: str):
    module = import_module(f".{module_name}", __name__)
    config_class = getattr(module, config_name)
    model_class = getattr(module, model_name)
    AutoModel.register(config_class, model_class, exist_ok=True)
    return config_class, model_class


def register_foundation_model(config: PretrainedConfig) -> type | None:
    """Register and return the foundation model for a Hydra-built configuration."""
    for module_name, config_name, model_name in _MODELS:
        if type(config).__name__ == config_name:
            _, model_class = _register(module_name, config_name, model_name)
            return model_class
    return None


def __getattr__(name):
    for module_name, config_name, model_name in _MODELS:
        if name == config_name or name == model_name:
            config, model = _register(module_name, config_name, model_name)
            return config if name == config_name else model
    raise AttributeError(name)
