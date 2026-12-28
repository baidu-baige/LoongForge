# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Batch-first projections for DeepSeek-V4.1 attention and Engram."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from functools import partial

from typing import TYPE_CHECKING

from torch import Tensor, nn

if TYPE_CHECKING:
    from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
    from megatron.core.models.backends import LocalSpecProvider
    from megatron.core.transformer.transformer_config import TransformerConfig
    from torch.distributed import ProcessGroup


def linear_output(value: Tensor | tuple[Tensor, Tensor | None]) -> Tensor:
    return value[0] if isinstance(value, tuple) else value


def local_linear(
    input_size: int, output_size: int, *, config: TransformerConfig, init_method: Callable[[Tensor], object]
) -> nn.Linear:
    layer = nn.Linear(
        input_size, output_size, bias=False, device=getattr(config, "device", None), dtype=config.params_dtype
    )
    init_method(layer.weight)
    return layer


def projection_builders(
    config: TransformerConfig, backend: TESpecProvider | LocalSpecProvider, tp_group: ProcessGroup | None
) -> tuple[partial, partial, partial]:
    if config.transformer_impl != "transformer_engine":
        if config.tensor_model_parallel_size != 1:
            raise ValueError("DeepSeek-V4.1 local linear fallback only supports tensor-model-parallel-size=1")
        linear = partial(local_linear, config=config, init_method=config.init_method)
        return linear, linear, linear

    # The decoder gathers the sequence before batch-first attention and Engram.
    # TE must not gather the batch dimension a second time.
    batch_config = copy(config)
    batch_config.sequence_parallel = False
    common = dict(config=batch_config, init_method=config.init_method, bias=False, skip_bias_add=False)
    parallel = dict(tp_group=tp_group, is_expert=False, **common)
    return (
        partial(backend.linear(), parallel_mode="duplicated", skip_weight_param_allocation=False, **common),
        partial(backend.column_parallel_linear(), gather_output=False, **parallel),
        partial(backend.row_parallel_linear(), input_is_parallel=True, **parallel),
    )
