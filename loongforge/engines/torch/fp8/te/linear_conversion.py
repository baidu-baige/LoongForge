# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Select and replace standard Linear layers for TransformerEngine FP8.

The conversion is structural rather than a monkey-patch: each eligible
``nn.Linear`` is replaced in the model tree by a newly constructed
``te.Linear`` carrying the same dimensions, parameter values, dtype, bias
layout, and gradient flags. TransformerEngine performs the actual FP8 casting
only when the trainer enters ``te.fp8_autocast``.
"""

from __future__ import annotations

import functools
import logging
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import fp8_recipe_name
from ..selection import FP8_GEMM_ALIGNMENT, resolve_linear_selection

logger = logging.getLogger(__name__)


def _fp8_model_init_ctx(fp8_weight_args):
    """Allocate primary weights with the same recipe used for FP8 autocast."""
    if fp8_weight_args is None:
        return nullcontext()
    from transformer_engine.pytorch import fp8_model_init

    from .recipe import build_fp8_recipe

    recipe = build_fp8_recipe(
        fp8_recipe_name(fp8_weight_args), recipe_args=fp8_weight_args
    )
    return fp8_model_init(
        enabled=True,
        recipe=recipe,
        preserve_high_precision_init_val=False,
    )


def convert_linear_to_te(
    model: nn.Module,
    raw_module_patterns: str | list[str] | None,
    raw_skip_modules: str | list[str] | None,
    min_dim: int,
    device: torch.device,
    fp8_weight_args=None,
) -> int:
    """Replace ``nn.Linear`` under the selected subtrees with ``te.Linear``.

    A module pattern names a *subtree root*. For example, ``model.blocks``
    selects standard Linear descendants such as
    ``model.blocks.7.mlp.up_proj``. This intentionally differs from activation
    checkpoint patterns, which name the exact modules to wrap: FP8 intent is
    normally expressed at Transformer/DiT-block granularity rather than by
    enumerating every projection.

    Only modules whose exact type is ``nn.Linear`` are considered. Custom
    Linear subclasses and domain/category-aware projections keep their own
    implementation. Selected modules are then filtered by ``min_dim`` and
    16-alignment: small GEMMs may lose performance to FP8 setup overhead, while
    unaligned GEMMs are unsupported. Both cases are counted and left unchanged.

    Replacements are created directly on the training ``device`` because this
    pass runs before DDP/FSDP moves or shards the original model and TE modules
    require CUDA. Meta parameters cannot be copied and are rejected explicitly.

    Returns:
        Number of ``nn.Linear`` modules replaced with ``te.Linear``.
    """
    selected_keys, skipped_keys = resolve_linear_selection(
        model,
        raw_module_patterns,
        raw_skip_modules,
    )
    if not selected_keys:
        return 0

    te_linear_cls = _import_te_linear()
    converted = 0
    converted_keys = []
    below_min_dim = 0
    unaligned = 0
    # te.Linear runs its own reset_parameters, which draws from the global RNG.
    # The drawn values are irrelevant (they are overwritten by the weight copy),
    # but the advanced RNG stream is not: models that sample noise per training
    # step -- flow matching, diffusion -- would then see a different noise
    # sequence than the same run without --fp8, and the resulting loss gap looks
    # like quantization error while being pure RNG misalignment. Forking keeps
    # the conversion invisible to the RNG stream so an FP8/bf16 A/B stays
    # comparable without a reseed workaround.
    #
    # fork_rng(devices=[cuda]) only protects the CUDA generator. Flow-matching
    # models draw their diffusion timestep from the CPU RNG (Beta.sample), so a
    # conversion path that also touches the CPU RNG (e.g. TE primary-weight init)
    # would desynchronise the timestep sequence while leaving the CUDA noise
    # sequence intact. Restore the CPU RNG explicitly so conversion is invisible
    # to both streams.
    fork_devices = [device] if device.type == "cuda" else []
    cpu_rng_state = torch.random.get_rng_state()
    with torch.random.fork_rng(devices=fork_devices):
        for module_key in selected_keys:
            if module_key in skipped_keys:
                continue
            linear = model.get_submodule(module_key)
            in_features, out_features = linear.in_features, linear.out_features
            if in_features % FP8_GEMM_ALIGNMENT or out_features % FP8_GEMM_ALIGNMENT:
                unaligned += 1
                continue
            if max(in_features, out_features) < min_dim:
                below_min_dim += 1
                continue
            # Replace at the qualified path so ordinary attributes, ModuleList,
            # and ModuleDict descendants all preserve the model's public shape.
            model.set_submodule(
                module_key,
                _build_te_linear(te_linear_cls, linear, device, fp8_weight_args),
            )
            if type(model.get_submodule(module_key)) is nn.Linear:
                raise RuntimeError(
                    "FP8 conversion did not replace nn.Linear at "
                    f"{module_key} with te.Linear."
                )
            converted_keys.append(module_key)
            converted += 1

    torch.random.set_rng_state(cpu_rng_state)
    logger.info(
        "Converted nn.Linear to te.Linear: converted=%d skipped_by_pattern=%d "
        "below_min_dim=%d unaligned=%d (min_dim=%d, alignment=%d)",
        converted,
        len(skipped_keys),
        below_min_dim,
        unaligned,
        min_dim,
        FP8_GEMM_ALIGNMENT,
    )
    if converted_keys:
        logger.info("TE FP8 converted modules: %s", ", ".join(converted_keys))
    else:
        logger.warning(
            "TE FP8 conversion converted no modules; selected=%d skipped=%d.",
            len(selected_keys),
            len(skipped_keys),
        )
    return converted


def _build_te_linear(
    te_linear_cls,
    linear: nn.Linear,
    device: torch.device,
    fp8_weight_args=None,
) -> nn.Module:
    """Build the replacement while preserving the original parameter contract.

    Online mode retains high-precision storage. Primary mode allocates FP8
    weights and preserves the exact source separately for master initialization.
    """
    weight = linear.weight
    on_meta = weight.device.type == "meta"
    if on_meta and fp8_weight_args is not None:
        raise RuntimeError(
            "FP8 primary weights cannot be allocated from a meta Linear; "
            "--fp8-param still requires materialized weights before conversion."
        )
    build_device = weight.device if on_meta else device

    # Without primary storage this is a no-op: preserve online FP8 behavior.
    with _fp8_model_init_ctx(fp8_weight_args):
        te_linear = te_linear_cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            device=build_device,
            params_dtype=weight.dtype,
        )
    if on_meta:
        # The source has no storage yet. Keep the replacement on meta so FSDP
        # can shard it and the model's materialize()/checkpoint load fills it.
        te_linear.weight.requires_grad_(weight.requires_grad)
        if linear.bias is not None:
            te_linear.bias.requires_grad_(linear.bias.requires_grad)
        return te_linear
    # te.Linear's random initialization is immediately overwritten. The caller
    # wraps construction in fork_rng so even the discarded initialization cannot
    # perturb diffusion/flow-matching noise sequences.
    with torch.no_grad():
        te_linear.weight.copy_(weight)
        if linear.bias is not None:
            te_linear.bias.copy_(linear.bias)
    # Preserve the exact source, not dequantized FP8 or TE's discarded random
    # initialization. The master optimizer consumes and frees this stash.
    if fp8_weight_args is not None and weight.requires_grad:
        te_linear.weight._pretrained_hp = (
            weight.detach().to(device=te_linear.weight.device).clone()
        )
    # Preserve the freeze decisions made by _freeze_modules / the model itself,
    # which already ran by the time wrap_model gets here.
    te_linear.weight.requires_grad_(weight.requires_grad)
    if linear.bias is not None:
        te_linear.bias.requires_grad_(linear.bias.requires_grad)
    return te_linear


# TE FP8 GEMMs need the flattened token count to be a multiple of 8 in the
# forward pass and of 16 in the weight-gradient GEMM, where it becomes the
# leading dimension. Batch-dependent lengths (action chunks, image context
# tokens, per-frame video tokens) routinely violate this.
FP8_TOKEN_ALIGNMENT = 16


def _token_aligned_linear_cls(te_linear_cls):
    """Return a ``te.Linear`` subclass that zero-pads the token dimension.

    Padding rows are independent GEMM rows: zero inputs leave block and tensor
    amax values unchanged, their outputs are cropped before returning, and
    their output gradients are zero. Results equal the unpadded computation,
    so models need no FP8-specific shape handling.
    """

    class TokenAlignedLinear(te_linear_cls):
        """``te.Linear`` that accepts any number of input tokens."""

        def forward(self, inp, *args, **kwargs):
            """Pad flattened tokens to the FP8 alignment, then crop the output."""
            features = inp.shape[-1]
            tokens = inp.numel() // features if features else 0
            pad = (-tokens) % FP8_TOKEN_ALIGNMENT
            if not pad:
                return super().forward(inp, *args, **kwargs)
            flat = F.pad(inp.reshape(tokens, features), (0, 0, 0, pad))
            out = super().forward(flat, *args, **kwargs)
            return out[:tokens].reshape(*inp.shape[:-1], out.shape[-1])

    return TokenAlignedLinear


@functools.lru_cache(maxsize=None)
def _import_te_linear():
    """Return the token-aligned ``te.Linear``; a missing TE gives a clear error."""
    try:
        from transformer_engine.pytorch import Linear as TELinear
    except ImportError as exc:
        raise RuntimeError(
            "--fp8 requires the TransformerEngine PyTorch extension "
            "(transformer_engine.pytorch)."
        ) from exc
    return _token_aligned_linear_cls(TELinear)
