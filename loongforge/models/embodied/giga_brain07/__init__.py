# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""GigaBrain07 VLA model package: configuration (GigaBrain07ModelConfig) and
model (GigaBrain07Policy).

Layer-A reshell: this package __init__ exposes the xvla/pi05-style names
(``GigaBrain07ModelConfig``, ``GigaBrain07Policy``) as a naming-alignment
surface, mirroring how ``models/embodied/xvla`` and ``models/embodied/pi05`` present their
config/model. The names are resolved **lazily** (PEP 562 ``__getattr__``) so
that importing the slim config does not load the policy implementation in
``modeling_giga_brain07``.
"""

from __future__ import annotations

__all__ = ["GigaBrain07ModelConfig", "GigaBrain07Policy", "from_pretrained"]


def __getattr__(name):
    # Lightweight, dependency-free dataclass -- safe to resolve anywhere.
    if name == "GigaBrain07ModelConfig":
        from loongforge.models.embodied.giga_brain07.model_configuration_giga_brain07 import (
            GigaBrain07ModelConfig,
        )

        return GigaBrain07ModelConfig
    if name in ("GigaBrain07Policy", "from_pretrained"):
        from loongforge.models.embodied.giga_brain07.modeling_giga_brain07 import (
            GigaBrain07Policy,
            from_pretrained,
        )

        return {"GigaBrain07Policy": GigaBrain07Policy, "from_pretrained": from_pretrained}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
