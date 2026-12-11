# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared ``model:`` config section for the ``single_stream`` family."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from ....spec.core import get_provider
from ...base import ArchModelConfig
from .spec import SingleStreamSpec


@dataclass(frozen=True)
class SingleStreamConfig(ArchModelConfig):
    """Shared ``model:`` section for single-trunk offline-latent models."""

    requires_tokenizer: bool = False
    pretrained_checkpoint_path: Optional[str] = None

    def build_spec(self) -> SingleStreamSpec:
        """Build the ``SingleStreamSpec`` via the provider registry."""
        from ... import fastwam, internw0_delta, lingbot_va, vpp2  # noqa: F401

        if not self.model_type:
            raise ValueError("SingleStreamConfig.model_type must be set")
        provider = get_provider(self.model_type)
        kwargs: Dict[str, Any] = dict(self.provider_kwargs())
        if self.attention_backend is not None:
            kwargs["attention_backend"] = self.attention_backend
        spec = provider(**kwargs)
        if not isinstance(spec, SingleStreamSpec):
            raise TypeError(
                f"provider({self.model_type!r}) returned "
                f"{type(spec).__name__}, expected SingleStreamSpec"
            )
        return spec
