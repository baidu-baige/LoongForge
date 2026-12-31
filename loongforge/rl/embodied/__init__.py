# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Optional model builders for RLinf's out-of-tree extension loader."""


def _build_openpi(cfg, torch_dtype):
    if cfg.get("implementation") == "loongforge":
        from .pi05_rl import build_policy

        return build_policy(cfg, torch_dtype)
    from rlinf.models.embodiment.openpi import get_model

    return get_model(cfg, torch_dtype)


def _build_gr00t(cfg, torch_dtype):
    if cfg.get("implementation") == "loongforge":
        from .gr00t_n1_7_rl import build_policy

        return build_policy(cfg, torch_dtype)
    from rlinf.models.embodiment.gr00t import get_model

    return get_model(cfg, torch_dtype)


def _build_lingbotvlav2(cfg, torch_dtype):
    if cfg.get("implementation") == "loongforge":
        from .lingbot_vla_v2_rl import build_policy

        return build_policy(cfg, torch_dtype)
    from rlinf.models.embodiment.lingbotvlav2 import get_model

    return get_model(cfg, torch_dtype)


def _validate_openpi_env(model_cfg, env_name, env_model_cfg):
    from rlinf.models.embodiment.openpi import validate_env_cfg

    validate_env_cfg(model_cfg, env_name, env_model_cfg)


def register() -> None:
    """Select LoongForge per run while preserving the built-in builders."""
    from rlinf.models import register_model

    register_model("openpi", _build_openpi, force=True, validate_env_cfg=_validate_openpi_env)
    register_model("gr00t_n1d7", _build_gr00t, force=True)
    register_model("lingbotvlav2", _build_lingbotvlav2, force=True)
