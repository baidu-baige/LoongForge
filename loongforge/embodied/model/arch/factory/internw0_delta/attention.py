# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Compiled GPU FlexAttention for the InternW0 community configuration."""

from dataclasses import replace
from typing import Any

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from ...streams.engine import JointAttentionEngine, _joint_attention
from ...streams.state import QKV
from ...visibility.mask import AttentionPlan


class InternW0DeltaJointAttentionEngine(JointAttentionEngine):
    """Keep the joint topology and bind the source's compiled CUDA kernel."""

    def __init__(self, *, backend: str = "dense",
                 block_size: int | None = None):
        super().__init__(backend=backend, block_size=block_size)
        self.checkpoint_mixed_attn = False
        self._compiled_flex = None
        if backend == "flex":
            from torch.nn.attention.flex_attention import flex_attention

            # Match the upstream compilation mode. Static specialization can
            # select different kernels and change BF16 rounding.
            self._compiled_flex = torch.compile(
                flex_attention, dynamic=True, fullgraph=True,
            )

    def _materialize_attention_mask(self, plan: AttentionPlan) -> Any:
        if self.backend == "flex" and plan.key_valid is not None:
            # Upstream routes any padded key (including spatial query padding)
            # through SDPA, and uses a structural BlockMask for all-valid rows.
            if not bool(plan.key_valid.all()):
                return plan.dense_bool()
            plan = replace(plan, key_valid=None)
        return super()._materialize_attention_mask(plan)

    def _joint_attention(self, packed: QKV, mask: Any) -> Tensor:
        if self.checkpoint_mixed_attn and torch.is_grad_enabled():
            return checkpoint(self._execute_attention, packed, mask, use_reentrant=False)
        return self._execute_attention(packed, mask)

    def _execute_attention(self, packed: QKV, mask: Any) -> Tensor:
        if self.backend == "flex" and isinstance(mask, Tensor):
            return _joint_attention(packed, mask, backend="dense")
        if self._compiled_flex is None or packed.q.device.type != "cuda":
            return super()._joint_attention(packed, mask)
        out = self._compiled_flex(
            packed.q.transpose(1, 2),
            packed.k.transpose(1, 2),
            packed.v.transpose(1, 2),
            block_mask=mask,
        )
        return out.transpose(1, 2)

    def _post_attn(self, module, state, attention, *, local_layer_id):
        if self.checkpoint_mixed_attn and torch.is_grad_enabled():
            return checkpoint(module.post_attn, state, attention, local_layer_id=local_layer_id, use_reentrant=False)
        return super()._post_attn(module, state, attention, local_layer_id=local_layer_id)
