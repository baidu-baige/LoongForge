# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``block64_flex``: compiled self FlexAttention with a fixed 64-token tile config.

Ported from ``loongforge/models/embodied/lingbot_va/modules/wan_model.py``
(``_self_flex_kernel_options``, ``_self_flex_block64_install_patch`` and the
compiled ``_SELF_FLEX_DIVISIBLE_COMPILED_SELF_FLEX``) with the tile configs of
``lingbot_va/features.py``, so that composable does not depend on the upstream model
package. The kernel options, the Inductor default-config hook and the compile
flags are unchanged (``test_composable_kernels.py`` compares the two kernels).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import Tensor
from torch.nn.attention.flex_attention import flex_attention

__all__ = ["BWD_TILE", "FWD_TILE", "TILED64_KERNEL_OPTIONS", "block64_flex", "tiled_block64_flex"]

FWD_TILE = (64, 64, 4, 1)
"""Forward ``(BLOCK_M, BLOCK_N, num_warps, num_stages)``."""
BWD_TILE = (32, 32, 4, 1)
"""Backward ``(BLOCK_M, BLOCK_N, num_warps, num_stages)``, used for both backward passes."""

_KERNEL_OPTIONS = {
    "fwd_BLOCK_M": FWD_TILE[0], "fwd_BLOCK_N": FWD_TILE[1],
    "fwd_num_warps": FWD_TILE[2], "fwd_num_stages": FWD_TILE[3],
    "bwd_BLOCK_M1": BWD_TILE[0], "bwd_BLOCK_N1": BWD_TILE[1],
    "bwd_BLOCK_M2": BWD_TILE[0], "bwd_BLOCK_N2": BWD_TILE[1],
    "bwd_num_warps": BWD_TILE[2], "bwd_num_stages": BWD_TILE[3],
    "IS_DIVISIBLE": True,
}


def _divisible_flex(q: Tensor, k: Tensor, v: Tensor, block_mask: object) -> Tensor:
    return flex_attention(q, k, v, block_mask=block_mask, kernel_options=_KERNEL_OPTIONS)


_COMPILED_FLEX = torch.compile(_divisible_flex, dynamic=True)

# Inductor asks a module-level function for its default tile config, so the hook
# below reads module state: the config applies only while a block64_flex call is
# being lowered, and other FlexAttention callers keep Inductor's defaults.
_SCOPE_DEPTH = 0
_HOOK_INSTALLED = False


def _install_default_config_hook() -> None:
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return
    import torch._inductor.lowering  # noqa: F401  (must load before the kernel module)

    try:
        from torch._inductor.kernel.flex_attention import _get_default_config_bwd, _get_default_config_fwd
    except ImportError:
        # Inductor versions without these hooks take the tiles from kernel_options alone, as upstream assumes.
        _HOOK_INSTALLED = True
        return
    from torch._inductor.kernel import flex_attention as inductor_flex

    def default_fwd(query: Tensor) -> tuple[int, int, int, int]:
        return FWD_TILE if _SCOPE_DEPTH else _get_default_config_fwd(query)

    def default_bwd(query: Tensor) -> tuple[int, int, int, int]:
        return BWD_TILE if _SCOPE_DEPTH else _get_default_config_bwd(query)

    inductor_flex._get_default_config_fwd = default_fwd
    inductor_flex._get_default_config_bwd = default_bwd
    _HOOK_INSTALLED = True


@contextmanager
def _tile_scope() -> Iterator[None]:
    global _SCOPE_DEPTH
    _SCOPE_DEPTH += 1
    try:
        yield
    finally:
        _SCOPE_DEPTH -= 1


def block64_flex(q: Tensor, k: Tensor, v: Tensor, *, block_mask: object) -> Tensor:
    """A ``WorldModelSpec.flex_kernel``: compiled FlexAttention with 64-token tiles.

    Args:
        q: Queries ``[B, H, L, D]``; ``L`` must be a multiple of 128.
        k: Keys, shaped like ``q``.
        v: Values, shaped like ``q``.
        block_mask: The step's ``BlockMask``.

    Returns:
        Attention output ``[B, H, L, D]``.

    Raises:
        ValueError: A sequence length is not a multiple of 128.
    """
    if q.shape[-2] % 128 or k.shape[-2] % 128:
        raise ValueError(f"block64_flex needs sequence lengths divisible by 128, got {q.shape[-2]} and {k.shape[-2]}")
    _install_default_config_hook()
    with _tile_scope():
        return _COMPILED_FLEX(q, k, v, block_mask)


TILED64_KERNEL_OPTIONS: dict[str, int] = {
    "BLOCK_M": 64, "BLOCK_N": 64,
    "BLOCK_M1": 32, "BLOCK_N1": 64,
    "BLOCK_M2": 64, "BLOCK_N2": 32,
    "num_stages": 1,
}

_COMPILED_TILED64_FLEX: Callable[..., Tensor] | None = None


def _get_compiled_tiled64_flex() -> Callable[..., Tensor]:
    """Lazily compile one reusable ``flex_attention`` kernel for tiled calls."""
    global _COMPILED_TILED64_FLEX
    if _COMPILED_TILED64_FLEX is None:
        _COMPILED_TILED64_FLEX = torch.compile(flex_attention, dynamic=True, fullgraph=True)
    return _COMPILED_TILED64_FLEX


def tiled_block64_flex(q: Tensor, k: Tensor, v: Tensor, *, block_mask: object,
                       score_mod: Callable | None = None) -> Tensor:
    """A ``WorldModelSpec.flex_kernel``: compiled FlexAttention with 64-token tiles.

    Unlike ``block64_flex``, this kernel does not require sequence lengths
    divisible by 128 and forwards an optional per-forward ``score_mod``.
    """
    options: dict[str, Any] = {"kernel_options": TILED64_KERNEL_OPTIONS}
    if score_mod is not None:
        options["score_mod"] = score_mod
    return _get_compiled_tiled64_flex()(q, k, v, block_mask=block_mask, **options)
