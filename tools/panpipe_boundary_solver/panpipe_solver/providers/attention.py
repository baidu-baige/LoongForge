# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

from ..errors import ConfigError

# Keys of an attention spec that select providers; every other key is a
# per-layer-type option and must be listed in ``ATTENTION_OPTIONS``.
_SELECTOR_KEYS = frozenset({"projection", "core", "indexer"})
ATTENTION_OPTIONS = frozenset({
    "compress_ratio", "compress_overlap", "output_gate", "gate_rank", "key_pool",
})


@dataclass(frozen=True)
class AttentionContext:
    """Normalized model context passed to one attention capability provider."""

    model: dict[str, Any]
    parallel: dict[str, Any]
    execution: dict[str, Any]
    workload: dict[str, Any]
    hidden_size: int
    heads: int
    query_groups: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_head_dim: int
    rope_dim: int
    value_dim: int
    index_heads: int
    index_dim: int
    index_topk: int
    topk_alignment: int
    # Per-layer-type options of the attention spec (see ``ATTENTION_OPTIONS``).
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AttentionTerms:
    projection_linear: float = 0.0
    index_projection: float = 0.0
    index_backward: float = 0.0
    owner_pair: float = 0.0
    sparse_linear: float = 0.0
    core_pair: float = 0.0
    # Forward part of each merged term above; the backward part is the
    # difference. ``owner_pair`` (Indexer scores) is forward-only and
    # ``index_backward`` is backward-only, so neither has a separate field.
    projection_linear_forward: float = 0.0
    index_projection_forward: float = 0.0
    sparse_linear_forward: float = 0.0
    core_pair_forward: float = 0.0
    metadata: dict[str, Any] | None = None


Provider = Callable[[AttentionContext], AttentionTerms]
_PROJECTION_PROVIDERS: dict[str, Provider] = {}
_CORE_PROVIDERS: dict[str, Provider] = {}
_INDEXER_PROVIDERS: dict[str, Provider] = {}


def register_attention_projection(name: str, provider: Provider) -> None:
    _register(_PROJECTION_PROVIDERS, name, provider, "projection")


def register_attention_core(name: str, provider: Provider) -> None:
    _register(_CORE_PROVIDERS, name, provider, "core")


def register_attention_indexer(name: str, provider: Provider) -> None:
    _register(_INDEXER_PROVIDERS, name, provider, "indexer")


def resolve_attention_terms(
    model: dict[str, Any],
    parallel: dict[str, Any],
    execution: dict[str, Any],
    workload: dict[str, Any],
    architecture: dict[str, Any] | None = None,
) -> tuple[AttentionTerms, dict[str, str]]:
    attention = (architecture or {}).get("attention", {})
    if not isinstance(attention, dict):
        raise ConfigError("architecture.attention must be a mapping")
    unknown = sorted(set(attention) - _SELECTOR_KEYS - ATTENTION_OPTIONS)
    if unknown:
        raise ConfigError(
            f"unknown attention option(s) {unknown}; allowed options: {sorted(ATTENTION_OPTIONS)}"
        )
    options = {key: value for key, value in attention.items() if key in ATTENTION_OPTIONS}
    context = _context(model, parallel, execution, workload, options)
    projection = str(attention.get("projection") or _infer_projection(model))
    core = str(attention.get("core") or _infer_core(model))
    indexer = str(attention.get("indexer") or _infer_indexer(model))
    projection_terms = _lookup(_PROJECTION_PROVIDERS, projection, "projection", model)
    core_terms = _lookup(_CORE_PROVIDERS, core, "core", model)
    indexer_terms = _lookup(_INDEXER_PROVIDERS, indexer, "indexer", model)
    return _combine(
        projection_terms(context), core_terms(context), indexer_terms(context)
    ), {"projection": projection, "core": core, "indexer": indexer}


def _context(
    model: dict[str, Any], parallel: dict[str, Any], execution: dict[str, Any], workload: dict[str, Any],
    options: dict[str, Any] | None = None,
) -> AttentionContext:
    # Head dims fall back to ``kv_channels`` (Megatron's per-head width) when a
    # config such as Qwen3.6 or DeepSeek-V4 does not spell them out.
    head_dim = model.get("kv_channels", 0)
    return AttentionContext(
        model=model,
        parallel=parallel,
        execution=execution,
        workload=workload,
        hidden_size=_integer(model, "hidden_size"),
        heads=_integer(model, "num_attention_heads"),
        query_groups=_integer(model, "num_query_groups", model.get("num_attention_heads", 0)),
        q_lora_rank=_integer(model, "q_lora_rank"),
        kv_lora_rank=_integer(model, "kv_lora_rank"),
        qk_head_dim=_integer(model, "qk_head_dim", head_dim),
        rope_dim=_integer(model, "qk_pos_emb_head_dim"),
        value_dim=_integer(model, "v_head_dim", head_dim),
        index_heads=_integer(model, "dsa_indexer_n_heads"),
        index_dim=_integer(model, "dsa_indexer_head_dim"),
        index_topk=_integer(model, "dsa_indexer_topk"),
        topk_alignment=int(execution.get("dsa", {}).get("topk_alignment", 128)),
        options=dict(options or {}),
    )


def _require_rope_key(ctx: AttentionContext, label: str) -> None:
    # NoPE variants (GLM-5.3-Flash) declare qk_pos_emb_head_dim: 0 explicitly; a
    # missing key is still treated as a configuration error.
    if "qk_pos_emb_head_dim" not in ctx.model:
        raise ConfigError(f"{label} provider requires model parameter qk_pos_emb_head_dim (0 for NoPE)")


def _mla(ctx: AttentionContext) -> AttentionTerms:
    _require_positive_context(ctx, "MLA", "q_lora_rank", "kv_lora_rank", "qk_head_dim", "value_dim")
    _require_rope_key(ctx, "MLA")
    forward = 2 * (
        ctx.hidden_size * ctx.q_lora_rank
        + ctx.q_lora_rank * ctx.heads * (ctx.qk_head_dim + ctx.rope_dim)
        + ctx.hidden_size * (ctx.kv_lora_rank + ctx.rope_dim)
        + ctx.heads * ctx.qk_head_dim * ctx.kv_lora_rank
        + ctx.heads * ctx.value_dim * ctx.kv_lora_rank
        + ctx.heads * ctx.value_dim * ctx.hidden_size
    ) + _output_gate_forward(ctx)
    return _projection_terms("mla", forward)


def _mha(ctx: AttentionContext) -> AttentionTerms:
    _require_positive_context(ctx, "MHA", "qk_head_dim", "value_dim")
    return _head_projection(ctx, "mha", ctx.heads)


def _gqa(ctx: AttentionContext) -> AttentionTerms:
    _require_positive_context(ctx, "GQA", "qk_head_dim", "value_dim")
    return _head_projection(ctx, "gqa", ctx.query_groups or ctx.heads)


def _head_projection(ctx: AttentionContext, label: str, groups: int) -> AttentionTerms:
    q = ctx.heads * ctx.qk_head_dim
    k = groups * ctx.qk_head_dim
    v = groups * ctx.value_dim
    # q/k/v projections plus the output projection (heads*value_dim -> hidden).
    forward = 2 * ctx.hidden_size * (q + k + v + ctx.heads * ctx.value_dim)
    return _projection_terms(label, forward + _output_gate_forward(ctx))


def _output_gate_forward(ctx: AttentionContext) -> int:
    """Sigmoid output gate (Qwen3.5+ Gated Attention, Kimi K3 Gated MLA):
    one extra ``hidden -> heads*value_dim`` projection per token."""
    if not _flag(ctx.options, "output_gate"):
        return 0
    return 2 * ctx.hidden_size * ctx.heads * ctx.value_dim


def _shared_kv_mqa(ctx: AttentionContext) -> AttentionTerms:
    """DeepSeek-V4 backbone: low-rank query, one shared K=V head, grouped
    low-rank output projection (``o_groups`` blocks into ``o_lora_rank``)."""
    _require_positive_context(ctx, "shared K=V MQA", "q_lora_rank", "qk_head_dim")
    width = ctx.qk_head_dim
    o_groups = _positive_model(ctx.model, "o_groups", "shared K=V MQA")
    o_rank = _positive_model(ctx.model, "o_lora_rank", "shared K=V MQA")
    forward = 2 * (
        ctx.hidden_size * ctx.q_lora_rank
        + ctx.q_lora_rank * ctx.heads * width
        + ctx.hidden_size * width
        + ctx.heads * width * o_rank
        + o_groups * o_rank * ctx.hidden_size
    ) + _output_gate_forward(ctx)
    return _projection_terms("shared_kv_mqa", forward)


def _gated_deltanet(ctx: AttentionContext) -> AttentionTerms:
    """Qwen3-Next / Qwen3.5+ Gated DeltaNet projections: fused q/k/v/z, the
    beta/alpha gates, the depthwise short convolution over q/k/v, and out_proj."""
    key_heads, key_dim, value_heads, value_dim, kernel = _linear_dims(ctx, "Gated DeltaNet")
    hidden = ctx.hidden_size
    keys = key_heads * key_dim
    values = value_heads * value_dim
    forward = (
        2 * hidden * (2 * keys + 2 * values)
        + 2 * hidden * 2 * value_heads
        + 2 * kernel * (2 * keys + values)
        + 2 * values * hidden
    )
    return _projection_terms("gated_deltanet", forward)


def _kda(ctx: AttentionContext) -> AttentionTerms:
    """Kimi Delta Attention projections: q/k/v with short convolution, the
    low-rank decay gate (``f_a``/``f_b``), beta, the output gate and o_proj.

    ``gate_rank > 0`` selects a low-rank output gate (GLM-5.3-Flash); the
    default is Kimi's full-rank ``hidden -> heads*head_dim`` gate."""
    heads, key_dim, _, _, kernel = _linear_dims(ctx, "KDA")
    hidden = ctx.hidden_size
    width = heads * key_dim
    rank = _option_integer(ctx.options, "gate_rank", 0)
    gate = 2 * hidden * width if rank == 0 else 2 * hidden * rank + 2 * rank * width
    forward = (
        3 * 2 * hidden * width
        + 3 * 2 * kernel * width
        + 2 * hidden * key_dim + 2 * key_dim * width
        + 2 * hidden * heads
        + gate
        + 2 * width * hidden
    )
    return _projection_terms("kda", forward)


def _projection_terms(label: str, forward: float) -> AttentionTerms:
    projection = 3 * forward
    return AttentionTerms(
        projection_linear=projection,
        projection_linear_forward=forward,
        metadata={label: float(projection), f"{label}_forward": float(forward)},
    )


def _dense(ctx: AttentionContext) -> AttentionTerms:
    _require_positive_context(ctx, "dense attention", "qk_head_dim", "value_dim")
    # Forward attention core is two GEMMs per query: score (QK^T, 2*qk_head_dim)
    # and context (PV, 2*value_dim). The merged ``core_pair`` charges fwd+bwd.
    forward_pair = 2 * ctx.heads * (ctx.qk_head_dim + ctx.value_dim)
    pair = 3.5 * forward_pair
    return AttentionTerms(
        core_pair=pair,
        core_pair_forward=forward_pair,
        metadata={"dense_attention_pair": float(pair), "dense_attention_pair_forward": float(forward_pair)},
    )


def _sparse_topk(ctx: AttentionContext) -> AttentionTerms:
    _require_positive_context(ctx, "sparse top-k attention", "index_topk")
    if ctx.topk_alignment <= 0:
        raise ConfigError("attention topk_alignment must be positive")
    if ctx.kv_lora_rank > 0:
        _require_rope_key(ctx, "latent sparse top-k attention")
        key_value_width = 2 * ctx.kv_lora_rank + ctx.rope_dim
    else:
        _require_positive_context(ctx, "head-based sparse top-k attention", "qk_head_dim", "value_dim")
        key_value_width = ctx.query_groups * (ctx.qk_head_dim + ctx.value_dim)
    # Forward per selected KV is score + context, two GEMMs of ``key_value_width``.
    forward_pair = 2 * max(ctx.heads, 128) * key_value_width
    sparse_pair = 3.5 * forward_pair
    effective_topk = _aligned_topk(ctx)
    return AttentionTerms(
        sparse_linear=sparse_pair * effective_topk,
        sparse_linear_forward=forward_pair * effective_topk,
        metadata={
            "sparse_attention": float(sparse_pair * effective_topk),
            "sparse_attention_forward": float(forward_pair * effective_topk),
            "effective_topk": float(effective_topk),
        },
    )


def _aligned_topk(ctx: AttentionContext) -> int:
    if ctx.topk_alignment <= 0:
        raise ConfigError("attention topk_alignment must be positive")
    return math.ceil(ctx.index_topk / ctx.topk_alignment) * ctx.topk_alignment


def _shared_kv_key_forward(ctx: AttentionContext, label: str) -> int:
    """Forward FLOPs per (query, key) of the DeepSeek-V4 sparse kernel: score and
    context each read one ``qk_head_dim``-wide shared K=V entry. Heads are
    padded like ``_sparse_topk``."""
    _require_positive_context(ctx, label, "qk_head_dim")
    return 2 * max(ctx.heads, 128) * 2 * ctx.qk_head_dim


def _csa(ctx: AttentionContext) -> AttentionTerms:
    """DeepSeek-V4 CSA core: sliding window plus top-k over the compressed
    prefix, a constant per-token cost (``sparse_linear``). The KV compressor
    (wkv/wgate) is a per-token projection."""
    _require_positive_context(ctx, "CSA", "index_topk")
    ratio = _compress_ratio(ctx, "CSA")
    window = _window(ctx, "CSA")
    effective_topk = _aligned_topk(ctx)
    forward = _shared_kv_key_forward(ctx, "CSA") * (effective_topk + window)
    compressor = _compressor_forward(ctx, ratio, ctx.qk_head_dim)
    return AttentionTerms(
        projection_linear=3 * compressor,
        projection_linear_forward=compressor,
        sparse_linear=3.5 * forward,
        sparse_linear_forward=forward,
        metadata={
            "csa_compressor": float(3 * compressor),
            "sparse_attention": float(3.5 * forward),
            "sparse_attention_forward": float(forward),
            "effective_topk": float(effective_topk),
            "compress_ratio": float(ratio),
        },
    )


def _hca(ctx: AttentionContext) -> AttentionTerms:
    """DeepSeek-V4 HCA core: dense attention over every ``ratio``-compressed
    prefix entry (``pair / ratio``) plus the sliding window (``sparse_linear``).
    Compressed entries become visible stepwise; ``t / ratio`` is the
    within-one-entry approximation."""
    ratio = _compress_ratio(ctx, "HCA")
    window = _window(ctx, "HCA")
    per_key = _shared_kv_key_forward(ctx, "HCA")
    forward_pair = per_key / ratio
    forward_linear = per_key * window
    compressor = _compressor_forward(ctx, ratio, ctx.qk_head_dim)
    return AttentionTerms(
        projection_linear=3 * compressor,
        projection_linear_forward=compressor,
        sparse_linear=3.5 * forward_linear,
        sparse_linear_forward=forward_linear,
        core_pair=3.5 * forward_pair,
        core_pair_forward=forward_pair,
        metadata={
            "hca_compressor": float(3 * compressor),
            "hca_pair": float(3.5 * forward_pair),
            "sliding_window_attention": float(3.5 * forward_linear),
            "compress_ratio": float(ratio),
        },
    )


def _swa(ctx: AttentionContext) -> AttentionTerms:
    """Sliding-window-only core (DeepSeek-V4 ratio-0 layers). Positions before the
    window see fewer keys; with a window far below the chunk length this is
    charged as the full ``window`` per token."""
    window = _window(ctx, "sliding window attention")
    forward = _shared_kv_key_forward(ctx, "sliding window attention") * window
    return AttentionTerms(
        sparse_linear=3.5 * forward,
        sparse_linear_forward=forward,
        metadata={
            "sliding_window_attention": float(3.5 * forward),
            "sliding_window_attention_forward": float(forward),
        },
    )


def _linear_recurrent(ctx: AttentionContext) -> AttentionTerms:
    """Chunked delta-rule recurrence (Gated DeltaNet, KDA), per token and value
    head: state read, correction and update ``3*dk*dv`` plus the intra-chunk
    products ``C*(3*dk + 2*dv)`` for chunk size ``C``. There is no prefix term;
    the fwd+bwd multiplier matches the softmax cores (backward recomputes the
    intra-chunk products). The C^3 triangular solve is left out."""
    _, key_dim, value_heads, value_dim, _ = _linear_dims(ctx, "linear recurrent")
    linear_attention = ctx.execution.get("linear_attention", {})
    if not isinstance(linear_attention, dict):
        raise ConfigError("execution_semantics.linear_attention must be a mapping")
    chunk = linear_attention.get("chunk_size", 64)
    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk <= 0:
        raise ConfigError("execution_semantics.linear_attention.chunk_size must be a positive integer")
    forward = 2 * value_heads * (
        3 * key_dim * value_dim + chunk * (3 * key_dim + 2 * value_dim)
    )
    return AttentionTerms(
        sparse_linear=3.5 * forward,
        sparse_linear_forward=forward,
        metadata={
            "linear_recurrence": float(3.5 * forward),
            "linear_recurrence_forward": float(forward),
        },
    )


def _dsa_indexer(ctx: AttentionContext) -> AttentionTerms:
    _require_positive_context(ctx, "DSA Indexer", "q_lora_rank", "index_heads", "index_dim", "index_topk")
    # K-pool (GLM-5.3): keys are softmax-pooled in groups of ``pool`` behind an
    # extra ``hidden -> index_dim`` gate, and the indexer scores pools.
    pool = _option_integer(ctx.options, "key_pool", _integer(ctx.model, "index_kpool", 1))
    if pool < 1:
        raise ConfigError("DSA Indexer key_pool must be a positive integer")
    projection_forward = (
        2 * ctx.q_lora_rank * ctx.index_heads * ctx.index_dim
        + 2 * ctx.hidden_size * ctx.index_dim
        + 2 * ctx.hidden_size * ctx.index_heads
        + (2 * ctx.hidden_size * ctx.index_dim if pool > 1 else 0)
    )
    projection = 2 * projection_forward
    backward = 4 * math.ceil(ctx.index_topk / pool) * ctx.index_heads * ctx.index_dim
    owner_pair = 2 * ctx.index_heads * ctx.index_dim / pool
    metadata: dict[str, Any] = {"indexer_projection": float(projection), "indexer_backward": float(backward)}
    if pool > 1:
        metadata["indexer_key_pool"] = float(pool)
    return AttentionTerms(
        index_projection=projection,
        index_projection_forward=projection_forward,
        index_backward=backward,
        owner_pair=owner_pair,
        metadata=metadata,
    )


def _csa_indexer(ctx: AttentionContext) -> AttentionTerms:
    """DeepSeek-V4 CSA Lightning Indexer: queries from the q low-rank latent,
    per-head weights from hidden, and keys from its own compressor, so it
    scores ``t / ratio`` compressed keys (``pair / ratio``)."""
    _require_positive_context(ctx, "CSA Indexer", "q_lora_rank", "index_heads", "index_dim", "index_topk")
    ratio = _compress_ratio(ctx, "CSA Indexer")
    projection_forward = (
        2 * ctx.q_lora_rank * ctx.index_heads * ctx.index_dim
        + 2 * ctx.hidden_size * ctx.index_heads
        + _compressor_forward(ctx, ratio, ctx.index_dim)
    )
    projection = 2 * projection_forward
    backward = 4 * ctx.index_topk * ctx.index_heads * ctx.index_dim
    owner_pair = 2 * ctx.index_heads * ctx.index_dim / ratio
    return AttentionTerms(
        index_projection=projection,
        index_projection_forward=projection_forward,
        index_backward=backward,
        owner_pair=owner_pair,
        metadata={"indexer_projection": float(projection), "indexer_backward": float(backward)},
    )


def _combine(*terms: AttentionTerms) -> AttentionTerms:
    metadata: dict[str, Any] = {}
    for term in terms:
        metadata.update(term.metadata or {})
    return AttentionTerms(
        projection_linear=sum(term.projection_linear for term in terms),
        index_projection=sum(term.index_projection for term in terms),
        index_backward=sum(term.index_backward for term in terms),
        owner_pair=sum(term.owner_pair for term in terms),
        sparse_linear=sum(term.sparse_linear for term in terms),
        core_pair=sum(term.core_pair for term in terms),
        projection_linear_forward=sum(term.projection_linear_forward for term in terms),
        index_projection_forward=sum(term.index_projection_forward for term in terms),
        sparse_linear_forward=sum(term.sparse_linear_forward for term in terms),
        core_pair_forward=sum(term.core_pair_forward for term in terms),
        metadata=metadata,
    )


def _infer_projection(model: dict[str, Any]) -> str:
    if model.get("multi_latent_attention", False) or "q_lora_rank" in model:
        return "mla"
    if int(model.get("num_query_groups", model.get("num_attention_heads", 0))) != int(
        model.get("num_attention_heads", 0)
    ):
        return "gqa"
    return "mha"


def _infer_core(model: dict[str, Any]) -> str:
    return "sparse_topk" if model.get("experimental_attention_variant") == "dsa" else "dense"


def _infer_indexer(model: dict[str, Any]) -> str:
    return "dsa_indexer" if "dsa_indexer_topk" in model else "none"


def _register(registry: dict[str, Provider], name: str, provider: Provider, kind: str) -> None:
    if not name:
        raise ValueError(f"attention {kind} provider name cannot be empty")
    registry[name] = provider


def _lookup(registry: dict[str, Provider], name: str, kind: str, model: dict[str, Any]) -> Provider:
    try:
        return registry[name]
    except KeyError as error:
        family = model.get("model_type", model.get("family", "unknown"))
        choices = ", ".join(sorted(registry))
        raise ConfigError(
            f"no {kind} attention provider {name!r} for model family {family!r}; "
            f"registered providers: {choices or 'none'}"
        ) from error


def _integer(model: dict[str, Any], key: str, default: Any = 0) -> int:
    value = model.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"model parameter {key} must be a nonnegative integer")
    return value


def _require_positive_context(ctx: AttentionContext, label: str, *names: str) -> None:
    for name in names:
        if getattr(ctx, name) <= 0:
            raise ConfigError(f"{label} provider requires positive model parameter {name}")


def _positive_model(model: dict[str, Any], key: str, label: str) -> int:
    value = _integer(model, key)
    if value <= 0:
        raise ConfigError(f"{label} provider requires positive model parameter {key}")
    return value


def _first_integer(model: dict[str, Any], keys: tuple[str, ...], default: int = 0) -> int:
    """First present key among framework aliases (Qwen, GLM and Kimi spell the
    linear-attention dims differently)."""
    for key in keys:
        if key in model:
            return _integer(model, key)
    return default


def _linear_dims(ctx: AttentionContext, label: str) -> tuple[int, int, int, int, int]:
    """``(key_heads, key_dim, value_heads, value_dim, conv_kernel)`` of a linear-attention layer."""
    model = ctx.model
    key_heads = _first_integer(model, ("linear_num_key_heads", "linear_num_heads", "kimi_linear_num_heads"))
    key_dim = _first_integer(model, ("linear_key_head_dim", "linear_head_dim", "kimi_linear_head_dim"))
    if key_heads <= 0 or key_dim <= 0:
        raise ConfigError(
            f"{label} provider requires positive linear-attention head count and head dim "
            "(linear_num_key_heads/linear_num_heads/kimi_linear_num_heads and "
            "linear_key_head_dim/linear_head_dim/kimi_linear_head_dim)"
        )
    value_heads = _first_integer(model, ("linear_num_value_heads",), key_heads) or key_heads
    value_dim = _first_integer(model, ("linear_value_head_dim",), key_dim) or key_dim
    kernel = _first_integer(
        model, ("linear_conv_kernel_dim", "linear_conv_kernel_size", "kimi_linear_conv_kernel_size")
    )
    return key_heads, key_dim, value_heads, value_dim, kernel


def _compress_ratio(ctx: AttentionContext, label: str) -> int:
    ratio = _option_integer(ctx.options, "compress_ratio", 0)
    if ratio <= 1:
        raise ConfigError(f"{label} provider requires attention option compress_ratio > 1")
    return ratio


def _compressor_forward(ctx: AttentionContext, ratio: int, width: int) -> int:
    """DeepSeek-V4 compressor: ``wkv`` and ``wgate`` each map hidden to
    ``coff*width``; overlapping windows (``coff = 2``) are the default at ratio 4."""
    overlap = ctx.options.get("compress_overlap", ratio == 4)
    if not isinstance(overlap, bool):
        raise ConfigError("attention option compress_overlap must be a boolean")
    coff = 2 if overlap else 1
    return 2 * 2 * ctx.hidden_size * coff * width


def _window(ctx: AttentionContext, label: str) -> int:
    window = _first_integer(ctx.model, ("csa_window_size", "sliding_window"))
    if window <= 0:
        raise ConfigError(f"{label} provider requires positive model parameter csa_window_size")
    return window


def _flag(options: dict[str, Any], key: str) -> bool:
    value = options.get(key, False)
    if not isinstance(value, bool):
        raise ConfigError(f"attention option {key} must be a boolean")
    return value


def _option_integer(options: dict[str, Any], key: str, default: int) -> int:
    value = options.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"attention option {key} must be a nonnegative integer")
    return value


register_attention_projection("mla", _mla)
register_attention_projection("mha", _mha)
register_attention_projection("gqa", _gqa)
register_attention_projection("shared_kv_mqa", _shared_kv_mqa)
register_attention_projection("gated_deltanet", _gated_deltanet)
register_attention_projection("kda", _kda)
register_attention_core("dense", _dense)
register_attention_core("sparse_topk", _sparse_topk)
register_attention_core("dsa_sparse", _sparse_topk)
register_attention_core("csa", _csa)
register_attention_core("hca", _hca)
register_attention_core("swa", _swa)
register_attention_core("linear_recurrent", _linear_recurrent)
register_attention_indexer("dsa_indexer", _dsa_indexer)
register_attention_indexer("dense_prefix", _dsa_indexer)
register_attention_indexer("csa_indexer", _csa_indexer)
register_attention_indexer("none", lambda _ctx: AttentionTerms())
