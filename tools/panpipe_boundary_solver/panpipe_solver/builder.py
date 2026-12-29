# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import re
from typing import Any

from .adapters import create_model_adapter
from .coefficients import LayerCoefficients, build_layer_coefficients, build_layer_type_coefficients
from .config import InputConfig
from .domain import ChunkConstraints, RecomputePolicy, StageCost, WorkloadProblem
from .errors import ConfigError
from .layout import VirtualStage, build_virtual_stages_from_layout


_PREDECLARED_SOURCES = {"predeclared", "predeclared_override"}

# ``${moe_freq:"[0]*3+[1]*75"}`` -> ``[0]*3+[1]*75``
_MOE_TEMPLATE_RE = re.compile(r"^\$\{[^:{}]*:\s*[\"']?(.*?)[\"']?\s*\}$", re.DOTALL)
# ``[0]*3`` or ``[0,1]`` -> (values, repeat)
_MOE_TERM_RE = re.compile(r"^\[([\d\s,]*)\](?:\s*\*\s*(\d+))?$")


def build_static_problem(config: InputConfig) -> WorkloadProblem:
    # Pull each config section out for independent reads below.
    training = config.section("training")
    parallel = config.section("parallel")
    workload = config.section("workload_model")
    chunking = config.section("chunking")
    # execution_semantics is optional; default to an empty mapping when absent.
    execution = config.raw.get("execution_semantics", {})
    if not isinstance(execution, dict):
        raise ConfigError("execution_semantics must be a mapping")

    # The current analytic model supports the pretrain phase only.
    if training.get("phase") != "pretrain":
        raise ConfigError("the current analytic model supports training.phase: pretrain only")
    # The boolean activation-recomputation flag is no longer supported; use
    # training.keep_activations_chunks instead.
    if training.get("activation_recomputation") is True:
        raise ConfigError(
            "boolean activation_recomputation is unsupported; set "
            "training.keep_activations_chunks instead (chunk_count keeps every activation, "
            "0 recomputes every chunk)"
        )
    # Objective unit; only flops or equivalent_flops are allowed.
    objective_unit = str(workload.get("objective_unit", "flops"))
    if objective_unit not in {"flops", "equivalent_flops"}:
        raise ConfigError("workload_model.objective_unit must be flops or equivalent_flops")
    # The objective is fixed to max F + max B; an explicit value must match it.
    objective = workload.get("objective", "forward_backward_minimax")
    if objective != "forward_backward_minimax":
        raise ConfigError("workload_model.objective must be forward_backward_minimax")

    # The coefficient source decides whether stage data is computed from the
    # static graph or read from predeclared overrides.
    coefficient_source = str(
        workload.get("accounting", {}).get("coefficient_source", "static_graph")
    )
    # Seed defaults so fields left unassigned in either branch stay valid.
    model: dict[str, Any] = {}
    layer_terms: dict[str, Any] = {}
    capabilities: dict[str, Any] = {}
    pipeline_meta: dict[str, Any] | None = None
    adapter = None
    if coefficient_source == "static_graph":
        # The static-graph path loads the model via a loader and resolves it through the adapter.
        model_section = config.section("model")
        loader = model_section.get("loader")
        if not isinstance(loader, str) or not loader:
            raise ConfigError(
                "static_graph requires model.loader and a registered model adapter"
            )
        adapter = create_model_adapter(loader)
        model = adapter.load_model(config)
        # Split virtual stages from the parallel config and derive decoder-layer boundaries.
        virtual_stages, layout_spec = _resolve_virtual_stages(parallel, model)
        boundaries = _decoder_boundaries_of(virtual_stages)
        # Validate that the partition boundaries are compatible with the model structure.
        adapter.validate_partition(boundaries, model)
        architecture = config.raw.get("architecture", {})
        if not isinstance(architecture, dict):
            raise ConfigError("architecture must be a mapping")
        # Compute per-layer coefficients to estimate each stage's workload.
        layer_coefficients, mtp_coefficients, labels, table = _resolve_layer_coefficients(
            architecture, model, adapter, parallel, execution, workload
        )
        stages = _build_stages(
            virtual_stages, model, layer_coefficients, adapter, workload, parallel,
            mtp_coefficients, labels,
        )
        # Keep coefficient detail and attention-capability info for metadata output.
        # Hybrid models report both per layer type.
        if table is None:
            layer_terms = mtp_coefficients.terms
            capabilities = mtp_coefficients.attention_capabilities
        else:
            layer_terms = {label: entry.terms for label, entry in table.items()}
            capabilities = {label: entry.attention_capabilities for label, entry in table.items()}
        pipeline_meta = _pipeline_metadata(parallel, virtual_stages, layout_spec)
    elif coefficient_source in _PREDECLARED_SOURCES:
        # The override path uses predeclared stage values directly, skipping model loading.
        stages = _override_stages(workload, coefficient_source)
        pp = int(parallel.get("pipeline_parallel", len(stages)))
        # The number of overridden stages must match the pipeline parallelism degree.
        if len(stages) != pp:
            raise ConfigError("coefficient override stage count must equal pipeline_parallel")
        boundaries = _optional_pipeline_boundaries(parallel, pp)
    else:
        raise ConfigError(f"unsupported coefficient source: {coefficient_source!r}")

    # Collect chunking constraints and metadata, writing to metadata only when present.
    constraints = _constraints(chunking, training, model, parallel)
    # Parse the PanPipe activation-recompute policy (None means no recompute).
    recompute = _recompute_policy(training, constraints.chunk_count)
    metadata: dict[str, Any] = {
        "model_source": model.get("_source_path"),
        "objective_unit": objective_unit,
        "coefficient_source": coefficient_source,
        "layer_terms": layer_terms,
    }
    if coefficient_source == "static_graph":
        metadata["tensor_parallel"] = _tensor_parallel(parallel)
    if boundaries is not None:
        metadata["pipeline_decoder_boundaries"] = boundaries
    if capabilities:
        metadata["attention_capabilities"] = capabilities
    if pipeline_meta is not None:
        metadata["pipeline"] = pipeline_meta
    # Build the problem object, self-check it, and return.
    problem = WorkloadProblem(
        constraints=constraints,
        stages=tuple(stages),
        metadata=metadata,
        recompute=recompute,
    )
    problem.validate()
    return problem


def _recompute_policy(training: dict[str, Any], chunk_count: int) -> RecomputePolicy | None:
    """Parse ``training.keep_activations_chunks`` into a recompute policy.

    ``None`` means no recomputation. ``keep_activations_chunks == chunk_count``
    keeps every activation and is normalized to ``None``; ``0`` recomputes every
    chunk.
    """
    value = training.get("keep_activations_chunks")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError("training.keep_activations_chunks must be a nonnegative integer")
    if value > chunk_count:
        raise ConfigError(
            f"training.keep_activations_chunks ({value}) exceeds chunk_count ({chunk_count})"
        )
    if value == chunk_count:
        return None
    return RecomputePolicy(keep_activations_chunks=value)


def _resolve_virtual_stages(
    parallel: dict[str, Any], model: dict[str, Any]
) -> tuple[list[VirtualStage], str | None]:
    """Resolve the virtual pipeline stages from layout / VPP / PP config.

    Three inputs are supported, in priority order:

    1. an explicit Megatron ``pipeline-model-parallel-layout`` string;
    2. a default VPP split when ``virtual_pipeline_parallel > 1`` (uniform, or
       explicit ``decoder_layer_boundaries`` of length ``PP*VPP+1``);
    3. the plain ``PP`` partition (``VPP = 1``).
    """
    pp = int(parallel.get("pipeline_parallel", 1))
    vpp = int(parallel.get("virtual_pipeline_parallel", 1))
    if pp <= 0 or vpp <= 0:
        raise ConfigError("pipeline_parallel and virtual_pipeline_parallel must be positive")
    num_layers = int(model["num_layers"])

    partition = parallel.get("pipeline_partition", {})
    if not isinstance(partition, dict):
        raise ConfigError("parallel.pipeline_partition must be a mapping")
    layout_spec = partition.get("layout") or parallel.get("pipeline_model_parallel_layout")
    mode = partition.get("mode", "explicit")

    if layout_spec or mode == "layout":
        if not layout_spec:
            raise ConfigError("pipeline_partition.mode: layout requires a layout string")
        stages = build_virtual_stages_from_layout(str(layout_spec), pp, vpp)
        total = sum(stage.num_decoder_layers for stage in stages)
        if total != num_layers:
            raise ConfigError(
                f"pipeline layout covers {total} decoder layers, but the model has {num_layers}"
            )
        return _apply_mtp_layers(stages, model), str(layout_spec)

    num_virtual = pp * vpp
    boundaries = _decoder_boundaries(partition, mode, num_layers, num_virtual, pp, vpp)
    placement = _module_placement(partition, num_virtual)
    mtp_layers = int(model.get("mtp_num_layers", 0))
    stages = []
    for index in range(num_virtual):
        stages.append(VirtualStage(
            index=index,
            pp_rank=index % pp,
            vpp_rank=index // pp,
            decoder_start=boundaries[index],
            decoder_end=boundaries[index + 1],
            embedding=index == placement["embedding_stage"],
            loss=index == placement["output_logits_stage"],
            mtp_layers=mtp_layers if index == placement["mtp_stage"] else 0,
        ))
    return stages, None


def _decoder_boundaries(
    partition: dict[str, Any], mode: str, num_layers: int, num_virtual: int,
    pp: int, vpp: int,
) -> list[int]:
    """Contiguous decoder-layer boundaries for ``num_virtual`` virtual stages."""
    if mode == "explicit":
        values = partition.get("decoder_layer_boundaries")
        if not isinstance(values, list) or any(not isinstance(value, int) for value in values):
            raise ConfigError("explicit pipeline partition requires integer decoder_layer_boundaries")
        boundaries = list(values)
        if len(boundaries) != num_virtual + 1:
            if vpp > 1 and len(boundaries) == pp + 1:
                raise ConfigError(
                    "virtual_pipeline_parallel > 1 needs decoder_layer_boundaries of length "
                    f"pipeline_parallel*virtual_pipeline_parallel+1 ({num_virtual + 1}); provide "
                    "them or use a pipeline layout string"
                )
            raise ConfigError(
                f"decoder_layer_boundaries must have {num_virtual + 1} entries "
                "(pipeline_parallel*virtual_pipeline_parallel + 1)"
            )
    elif mode == "uniform":
        if num_layers % num_virtual:
            raise ConfigError(
                "uniform pipeline partition requires num_layers divisible by "
                "pipeline_parallel*virtual_pipeline_parallel"
            )
        boundaries = [index * num_layers // num_virtual for index in range(num_virtual + 1)]
    else:
        raise ConfigError(f"unsupported pipeline partition mode: {mode!r}")
    return boundaries


def _module_placement(partition: dict[str, Any], num_virtual: int) -> dict[str, int]:
    placement = partition.get("module_placement", {})
    if not isinstance(placement, dict):
        raise ConfigError("pipeline_partition.module_placement must be a mapping")
    resolved = {
        "embedding_stage": int(placement.get("embedding_stage", 0)),
        "output_logits_stage": int(placement.get("output_logits_stage", num_virtual - 1)),
        "mtp_stage": int(placement.get("mtp_stage", num_virtual - 1)),
    }
    for key, value in resolved.items():
        if not 0 <= value < num_virtual:
            raise ConfigError(f"module_placement.{key} must be within [0, {num_virtual})")
    return resolved


def _apply_mtp_layers(
    stages: list[VirtualStage], model: dict[str, Any]
) -> list[VirtualStage]:
    """Reconcile layout MTP items with the model's declared MTP layer count."""
    declared = int(model.get("mtp_num_layers", 0))
    from_layout = sum(stage.mtp_layers for stage in stages)
    if declared and from_layout and declared != from_layout:
        raise ConfigError(
            f"pipeline layout places {from_layout} MTP layers but the model declares {declared}"
        )
    return stages


def _decoder_boundaries_of(stages: list[VirtualStage]) -> list[int]:
    return [stages[0].decoder_start] + [stage.decoder_end for stage in stages]


def _pipeline_metadata(
    parallel: dict[str, Any], stages: list[VirtualStage], layout_spec: str | None,
) -> dict[str, Any]:
    pp = int(parallel.get("pipeline_parallel", 1))
    vpp = int(parallel.get("virtual_pipeline_parallel", 1))
    return {
        "pipeline_parallel": pp,
        "virtual_pipeline_parallel": vpp,
        "layout": layout_spec,
        "stages": [
            {
                "name": _stage_name(stage, vpp),
                "pp_rank": stage.pp_rank,
                "vpp_rank": stage.vpp_rank,
                "decoder_range": [stage.decoder_start, stage.decoder_end],
                "num_decoder_layers": stage.num_decoder_layers,
                "modules": stage.module_labels(),
            }
            for stage in stages
        ],
    }


def _stage_name(stage: VirtualStage, vpp: int) -> str:
    if vpp <= 1:
        return f"stage_{stage.pp_rank}"
    return f"stage_p{stage.pp_rank}_v{stage.vpp_rank}"


def _optional_pipeline_boundaries(
    parallel: dict[str, Any], pp: int
) -> list[int] | None:
    partition = parallel.get("pipeline_partition")
    if partition is None:
        return None
    if not isinstance(partition, dict):
        raise ConfigError("parallel.pipeline_partition must be a mapping")
    mode = partition.get("mode", "explicit")
    if mode != "explicit":
        raise ConfigError(
            "framework-independent coefficient input requires explicit pipeline metadata"
        )
    values = partition.get("decoder_layer_boundaries")
    if not isinstance(values, list) or any(not isinstance(value, int) for value in values):
        raise ConfigError("explicit pipeline partition requires integer decoder_layer_boundaries")
    if len(values) != pp + 1 or any(left >= right for left, right in zip(values, values[1:])):
        raise ConfigError("pipeline decoder metadata must contain strictly increasing PP boundaries")
    return list(values)


def _resolve_layer_coefficients(
    architecture: dict[str, Any], model: dict[str, Any], adapter: Any,
    parallel: dict[str, Any], execution: dict[str, Any], workload: dict[str, Any],
) -> tuple[
    list[LayerCoefficients], LayerCoefficients, list[str] | None, dict[str, LayerCoefficients] | None
]:
    """Coefficients of every decoder layer and of the MTP block.

    Returns ``(per_layer, mtp, labels, table)``. A model with one attention type
    uses ``architecture.attention`` for every layer (``labels`` and ``table`` are
    ``None``). A hybrid model declares ``architecture.layer_types`` (label ->
    attention spec); the per-layer labels come from ``architecture.layer_pattern``
    or, failing that, from the adapter's ``layer_types(model)``.
    """
    layers = int(model["num_layers"])
    specs = architecture.get("layer_types")
    pattern = architecture.get("layer_pattern")
    derive = getattr(adapter, "layer_types", None)
    derived = derive(model) if callable(derive) else None
    if specs is None:
        if pattern is not None or architecture.get("mtp_layer_type") is not None:
            raise ConfigError("architecture.layer_pattern / mtp_layer_type require architecture.layer_types")
        if derived is not None and len(set(derived)) > 1:
            kinds = sorted(set(derived))
            raise ConfigError(
                f"the model mixes attention layer types {kinds}; declare architecture.layer_types "
                "with one attention spec per label"
            )
        single = build_layer_coefficients(model, parallel, execution, workload, architecture)
        return [single] * layers, single, None, None

    if architecture.get("attention"):
        raise ConfigError("declare either architecture.attention or architecture.layer_types, not both")
    table = build_layer_type_coefficients(model, parallel, execution, workload, specs)
    if pattern is not None:
        if not isinstance(pattern, list) or any(not isinstance(label, str) for label in pattern):
            raise ConfigError("architecture.layer_pattern must be a list of layer-type labels")
        labels = list(pattern)
    elif derived is not None:
        labels = list(derived)
    elif len(table) == 1:
        labels = [next(iter(table))] * layers
    else:
        raise ConfigError(
            "the model config does not describe per-layer attention types; "
            "declare architecture.layer_pattern"
        )
    if len(labels) != layers:
        raise ConfigError(f"layer type pattern has {len(labels)} entries, but the model has {layers} layers")
    mtp_label = architecture.get("mtp_layer_type")
    if mtp_label is None:
        derive_mtp = getattr(adapter, "mtp_layer_type", None)
        mtp_label = derive_mtp(model) if callable(derive_mtp) and pattern is None else None
    if mtp_label is None:
        # An MTP block mirrors the last decoder layer.
        mtp_label = labels[-1]
    for label in set(labels) | {mtp_label}:
        if label not in table:
            raise ConfigError(
                f"layer type {label!r} has no entry in architecture.layer_types "
                f"(declared: {sorted(table)})"
            )
    _check_compress_ratios(model, specs, labels, mtp_label)
    return [table[label] for label in labels], table[mtp_label], labels, table


def _check_compress_ratios(
    model: dict[str, Any], specs: dict[str, Any], labels: list[str], mtp_label: str,
) -> None:
    """Each layer's declared ``compress_ratio`` must match the model's ratio list."""
    ratios = model.get("csa_compress_ratios")
    if not isinstance(ratios, list) or not ratios:
        return
    positions = list(enumerate(labels)) + [(len(labels), mtp_label)]
    for index, label in positions:
        actual = ratios[min(index, len(ratios) - 1)]
        declared = specs[label].get("compress_ratio", 0)
        if declared != actual:
            where = "the MTP block" if index == len(labels) else f"decoder layer {index}"
            raise ConfigError(
                f"{where} has csa_compress_ratio {actual}, but layer type {label!r} "
                f"declares compress_ratio {declared}"
            )


def _build_stages(
    virtual_stages: list[VirtualStage], model: dict[str, Any],
    layer_coefficients: list[LayerCoefficients], adapter: Any, workload: dict[str, Any],
    parallel: dict[str, Any], mtp_coefficients: LayerCoefficients,
    layer_labels: list[str] | None = None,
) -> list[StageCost]:
    moe_pattern = _moe_pattern(model)
    routing = workload.get("moe_routing", {})
    skew = routing.get("systematic_skew", {})
    if skew.get("mode", "uniform") != "uniform":
        raise ConfigError("static builder currently supports uniform systematic MoE skew only")
    fixed_mode = workload.get("accounting", {}).get("per_chunk_fixed_cost", {}).get("mode", "zero")
    if fixed_mode != "zero":
        raise ConfigError("runtime fixed costs are forbidden; use per_chunk_fixed_cost.mode: zero")
    vpp = int(parallel.get("virtual_pipeline_parallel", 1))
    skew = _indexer_tp_skew(parallel)
    stages: list[StageCost] = []
    for vstage in virtual_stages:
        linear = pair = routing_delta = 0.0
        forward_linear = forward_pair = forward_routing = 0.0
        indexer_pair = indexer_pair_forward = 0.0
        owners = moe_layers = 0
        type_counts: dict[str, int] = {}
        for layer in range(vstage.decoder_start, vstage.decoder_end):
            coefficients = layer_coefficients[layer]
            has_indexer = _has_indexer(coefficients)
            owner = adapter.indexer_owner(layer, model) if has_indexer else False
            is_moe = moe_pattern[layer]
            owners += int(owner)
            moe_layers += int(is_moe)
            if layer_labels is not None:
                type_counts[layer_labels[layer]] = type_counts.get(layer_labels[layer], 0) + 1
            if is_moe:
                linear += coefficients.moe_owner_linear if owner else coefficients.moe_skip_linear
                routing_delta += coefficients.moe_routing_delta
                forward_linear += (
                    coefficients.moe_owner_linear_forward
                    if owner else coefficients.moe_skip_linear_forward
                )
                forward_routing += coefficients.moe_routing_delta_forward
            else:
                if has_indexer and not owner:
                    raise ConfigError("dense DSA layer without an IndexShare owner is unsupported")
                linear += coefficients.dense_owner_linear if owner else coefficients.dense_linear
                forward_linear += (
                    coefficients.dense_owner_linear_forward
                    if owner else coefficients.dense_linear_forward
                )
            pair += coefficients.core_pair
            forward_pair += coefficients.core_pair_forward
            if owner:
                pair += coefficients.owner_pair
                forward_pair += coefficients.owner_pair_forward
                indexer_pair += coefficients.owner_pair
                indexer_pair_forward += coefficients.owner_pair_forward
        metadata: dict[str, Any] = {
            "decoder_range": [vstage.decoder_start, vstage.decoder_end],
            "pp_rank": vstage.pp_rank,
            "vpp_rank": vstage.vpp_rank,
            "indexer_layers": owners,
            "moe_layers": moe_layers,
            "modules": vstage.module_labels(),
        }
        if layer_labels is not None:
            metadata["layer_types"] = type_counts
        stages.append(StageCost(
            name=_stage_name(vstage, vpp), fixed=0.0, linear=linear, pair=pair,
            routing=routing_delta,
            forward_linear=forward_linear, forward_pair=forward_pair,
            forward_routing=forward_routing,
            length_square=skew * indexer_pair,
            forward_length_square=skew * indexer_pair_forward,
            metadata=metadata,
        ))
    _add_stage_modules(
        stages, virtual_stages, model, workload, mtp_coefficients, moe_pattern,
        _has_indexer(mtp_coefficients), skew,
    )
    return stages


def _has_indexer(coefficients: LayerCoefficients) -> bool:
    return coefficients.attention_capabilities.get("indexer") != "none"


def _tensor_parallel(parallel: dict[str, Any]) -> int:
    tp = parallel.get("tensor_parallel", 1)
    if isinstance(tp, bool) or not isinstance(tp, int) or tp < 1:
        raise ConfigError("parallel.tensor_parallel must be a positive integer")
    return tp


def _indexer_tp_skew(parallel: dict[str, Any]) -> float:
    """``length_square`` weight per unit of Indexer ``pair`` coefficient.

    The fused DSA Indexer splits a chunk's query rows across TP ranks in
    contiguous blocks, so the last rank scores the longest prefixes and the chunk
    waits for it. Charged as TP times the last rank's work, a chunk of length
    ``s`` costs ``(1 - 1/TP) s^2 / 2`` pairs more than the TP-mean.
    """
    tp = _tensor_parallel(parallel)
    return (1.0 - 1.0 / tp) / 2.0


def _moe_pattern(model: dict[str, Any]) -> list[bool]:
    """Per-decoder-layer MoE flags, read from the model config rather than guessed."""
    layers = int(model["num_layers"])
    if int(model.get("num_experts", 0)) <= 0:
        return [False] * layers
    declared = model.get("moe_layer_freq")
    if isinstance(declared, list):
        flags = [bool(value) for value in declared]
    elif isinstance(declared, str):
        flags = _expand_moe_layer_freq(declared)
    elif isinstance(declared, int) and not isinstance(declared, bool):
        flags = _periodic_moe_pattern(model, layers, declared)
    elif declared is None:
        if "first_k_dense_replace" not in model:
            raise ConfigError(
                "the model declares num_experts but neither moe_layer_freq nor "
                "first_k_dense_replace; the dense prefix cannot be inferred"
            )
        flags = _periodic_moe_pattern(model, layers, 1)
    else:
        raise ConfigError(f"unsupported moe_layer_freq value: {declared!r}")
    if len(flags) != layers:
        raise ConfigError(
            f"moe_layer_freq describes {len(flags)} layers, but the model has {layers}"
        )
    return flags


def _expand_moe_layer_freq(declared: str) -> list[bool]:
    """Expand a ``[0]*3+[1]*75`` pattern, including a ``${resolver:"..."}`` wrapper.

    LoongForge model YAML stores the authoritative per-layer pattern inside an
    OmegaConf interpolation, so it is parsed here instead of being re-derived
    from ``first_k_dense_replace``.
    """
    text = declared.strip()
    wrapper = _MOE_TEMPLATE_RE.match(text)
    if wrapper:
        text = wrapper.group(1).strip()
    flags: list[bool] = []
    for term in text.split("+"):
        parsed = _MOE_TERM_RE.match(term.strip())
        if not parsed:
            raise ConfigError(
                f"cannot read moe_layer_freq {declared!r}; declare an explicit per-layer "
                "list, an integer frequency, or a [0]*k+[1]*n expression"
            )
        values = [bool(int(item)) for item in parsed.group(1).split(",") if item.strip()]
        flags.extend(values * int(parsed.group(2) or 1))
    if not flags:
        raise ConfigError(f"moe_layer_freq {declared!r} expands to an empty pattern")
    return flags


def _periodic_moe_pattern(model: dict[str, Any], layers: int, frequency: int) -> list[bool]:
    """Megatron / DeepSeek integer frequency: layer ``i`` is MoE iff ``i % f == 0``."""
    if frequency <= 0:
        raise ConfigError("moe_layer_freq must be a positive integer frequency")
    dense = int(model.get("first_k_dense_replace", 0))
    if not 0 <= dense <= layers:
        raise ConfigError("first_k_dense_replace must lie within [0, num_layers]")
    return [index >= dense and index % frequency == 0 for index in range(layers)]


def _add_stage_modules(
    stages: list[StageCost], virtual_stages: list[VirtualStage],
    model: dict[str, Any], workload: dict[str, Any], coefficients: LayerCoefficients,
    moe_pattern: list[bool], has_indexer: bool, tp_indexer_skew: float = 0.0,
) -> None:
    """Fold output-logits and MTP work into the stages that own those modules."""
    accounting = workload.get("accounting", {})
    include_logits = bool(accounting.get("include_output_logits", False))
    include_mtp = bool(accounting.get("include_mtp", False))
    if not include_logits and not include_mtp:
        return
    hidden = int(model["hidden_size"])
    vocab = _padded_vocab(model)
    total_mtp = int(model.get("mtp_num_layers", 0)) or sum(
        vstage.mtp_layers for vstage in virtual_stages
    )
    for position, vstage in enumerate(virtual_stages):
        linear = pair = routing = 0.0
        forward_linear = forward_pair = forward_routing = 0.0
        square = forward_square = 0.0
        audit: dict[str, float] = {}
        if include_logits and vstage.loss:
            # Output logits: fwd+bwd is 6*H*V, forward is the bare GEMM 2*H*V.
            linear += 6 * hidden * vocab * (total_mtp + 1)
            forward_linear += 2 * hidden * vocab * (total_mtp + 1)
        # Stages without MTP blocks are left untouched; MTP is never assumed.
        if include_mtp and vstage.mtp_layers:
            (
                block_linear, block_pair, block_routing,
                block_forward_linear, block_forward_pair, block_forward_routing,
            ) = _mtp_block_cost(vstage.mtp_layers, hidden, coefficients, moe_pattern, has_indexer)
            linear += block_linear
            pair += block_pair
            routing += block_routing
            forward_linear += block_forward_linear
            forward_pair += block_forward_pair
            forward_routing += block_forward_routing
            if has_indexer:
                square += tp_indexer_skew * vstage.mtp_layers * coefficients.owner_pair
                forward_square += tp_indexer_skew * vstage.mtp_layers * coefficients.owner_pair_forward
            audit["stage_mtp_linear"] = block_linear
            audit["stage_mtp_pair"] = block_pair
        if not (linear or pair or routing):
            continue
        old = stages[position]
        stages[position] = StageCost(
            name=old.name, fixed=old.fixed, linear=old.linear + linear,
            pair=old.pair + pair, routing=old.routing + routing,
            forward_fixed=old.forward_fixed,
            forward_linear=old.forward_linear + forward_linear,
            forward_pair=old.forward_pair + forward_pair,
            forward_routing=old.forward_routing + forward_routing,
            length_square=old.length_square + square,
            forward_length_square=old.forward_length_square + forward_square,
            metadata={**old.metadata, "stage_module_linear": linear, **audit},
        )


def _mtp_block_cost(
    count: int, hidden: int, coefficients: LayerCoefficients,
    moe_pattern: list[bool], has_indexer: bool,
) -> tuple[float, float, float, float, float, float]:
    """Interval cost of ``count`` MTP blocks as ``(linear, pair, routing,
    forward_linear, forward_pair, forward_routing)``.

    An MTP block is a decoder layer plus the MTP-specific projection of the
    concatenated previous hidden state and next embedding, so it carries the same
    position-dependent ``pair`` term as any other layer. Two structural
    assumptions are made explicit here:

    - the FFN type follows the last decoder layer, which an MTP block mirrors;
    - the block owns an indexer whenever its layer type has one, because it
      attends over its own shifted positions and cannot reuse an IndexShare
      index computed by the decoder stack.
    """
    is_moe = bool(moe_pattern and moe_pattern[-1])
    if is_moe:
        layer_linear = (
            coefficients.moe_owner_linear if has_indexer else coefficients.moe_skip_linear
        )
        layer_forward_linear = (
            coefficients.moe_owner_linear_forward
            if has_indexer else coefficients.moe_skip_linear_forward
        )
        routing = coefficients.moe_routing_delta
        forward_routing = coefficients.moe_routing_delta_forward
    else:
        layer_linear = (
            coefficients.dense_owner_linear if has_indexer else coefficients.dense_linear
        )
        layer_forward_linear = (
            coefficients.dense_owner_linear_forward
            if has_indexer else coefficients.dense_linear_forward
        )
        routing = 0.0
        forward_routing = 0.0
    pair = coefficients.core_pair + (coefficients.owner_pair if has_indexer else 0.0)
    forward_pair = coefficients.core_pair_forward + (
        coefficients.owner_pair_forward if has_indexer else 0.0
    )
    # MTP concatenation projection: fwd+bwd is 12*hidden^2 (3 * 4*hidden^2), forward is the bare 4*hidden^2.
    concat_merged = 12 * hidden ** 2
    concat_forward = 4 * hidden ** 2
    return (
        count * (layer_linear + concat_merged),
        count * pair,
        count * routing,
        count * (layer_forward_linear + concat_forward),
        count * forward_pair,
        count * forward_routing,
    )


def _padded_vocab(model: dict[str, Any]) -> int:
    vocab = int(model["vocab_size_in_config_file"])
    padding = model.get("padded_vocab", {})
    divisor = int(padding.get("make_vocab_size_divisible_by", 128))
    tp = int(model.get("tensor_parallel_for_vocab", 8))
    multiple = divisor * tp
    return ((vocab + multiple - 1) // multiple) * multiple


def _override_stages(workload: dict[str, Any], source: str) -> list[StageCost]:
    values = workload.get("coefficient_overrides", {}).get("stages")
    if not isinstance(values, list) or not values:
        raise ConfigError("predeclared coefficients require coefficient_overrides.stages")
    result: list[StageCost] = []
    for index, value in enumerate(values):
        if not isinstance(value, dict):
            raise ConfigError("each coefficient override stage must be a mapping")
        result.append(StageCost(
            name=str(value.get("name", f"stage_{index}")), fixed=float(value.get("fixed", 0)),
            linear=float(value["linear"]), pair=float(value["pair"]),
            routing=float(value.get("routing", 0)),
            forward_fixed=float(value.get("forward_fixed", 0)),
            forward_linear=float(value.get("forward_linear", 0)),
            forward_pair=float(value.get("forward_pair", 0)),
            forward_routing=float(value.get("forward_routing", 0)),
            length_square=float(value.get("length_square", 0)),
            forward_length_square=float(value.get("forward_length_square", 0)),
            metadata={"source": source},
        ))
    return result


def _constraints(
    chunking: dict[str, Any], training: dict[str, Any], model: dict[str, Any], parallel: dict[str, Any],
) -> ChunkConstraints:
    count = chunking.get("chunk_count", {})
    if count.get("mode") != "fixed":
        raise ConfigError("v1 supports fixed chunk_count only")
    rules = chunking.get("constraints", {})
    minimum = rules.get("min_chunk_tokens", {})
    if minimum.get("mode") == "derive_grouped_gemm":
        if "num_experts" not in model or "moe_router_topk" not in model:
            raise ConfigError(
                "derive_grouped_gemm requires model num_experts and moe_router_topk; "
                "use an explicit min_chunk_tokens for framework-independent input"
            )
        experts = int(model["num_experts"])
        topk = int(model["moe_router_topk"])
        tile = int(minimum.get("tile_size", 128))
        min_tokens = math.ceil(experts * tile / topk)
        fallback = int(minimum.get("fallback", min_tokens))
        min_tokens = max(min_tokens, fallback)
    elif minimum.get("mode") == "explicit":
        min_tokens = int(minimum["value"])
    else:
        raise ConfigError("unsupported min_chunk_tokens mode")
    maximum = rules.get("max_chunk_tokens", {})
    max_tokens = int(maximum["value"]) if maximum.get("mode") == "explicit" else int(training["sequence_length"])
    return ChunkConstraints(
        sequence_length=int(training["sequence_length"]), chunk_count=int(count["value"]),
        alignment=int(rules.get("alignment", 1)), min_chunk_tokens=min_tokens,
        max_chunk_tokens=max_tokens,
    )
