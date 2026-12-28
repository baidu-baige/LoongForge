# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Fused kernels a spec passes to blocks and engines as constructor callables.

``te_rms_norm`` is a ``qk_norm_cls``, ``triton_rope_pair`` a ``rope_apply_fn``
and ``block64_flex`` / ``tiled_block64_flex`` are ``WorldModelSpec.flex_kernel``
callables. Transformer Engine and Triton are imported on first call, so
building a spec needs neither.
"""

from .flex import block64_flex, tiled_block64_flex
from .norm import te_rms_norm
from .rope import triton_rope_pair

__all__ = ["block64_flex", "te_rms_norm", "tiled_block64_flex", "triton_rope_pair"]
