# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Optimizer construction."""

import logging
from collections.abc import MutableMapping

import torch
import torch.nn as nn
from torch.distributed.optim import ZeroRedundancyOptimizer
from loongforge.engines.torch.fp8.config import fp8_weight_enabled
from loongforge.engines.torch.distributed.utils import is_rank_zero, unwrap_model
from loongforge.engines.torch.optimizer.lr_scheduler import build_param_groups
from loongforge.engines.torch.optimizer.dmuon import DMuonOptimizerAdapter, build_dmuon_optimizer
from loongforge.engines.torch.optimizer.muon_builder import build_muon_optimizer_from_args, muon_route

try:
    from transformer_engine.pytorch.optimizers import FusedAdam as _TEFusedAdam
except ImportError:
    _TEFusedAdam = None

try:
    from apex.optimizers import FusedAdam as _ApexFusedAdam
except ImportError:
    _ApexFusedAdam = None

try:
    from loongforge.engines.torch.optimizer.coat_adamw import CoatAdamW as _CoatAdamW
except ImportError:  # triton missing
    _CoatAdamW = None

logger = logging.getLogger(__name__)

OPTIMIZER_REGISTRY = {
    "AdamW": torch.optim.AdamW,
    "TorchFusedAdamW": torch.optim.AdamW,
    "TEFusedAdamW": _TEFusedAdam,
    "ApexFusedAdamW": _ApexFusedAdam,
    "COATAdamW": _CoatAdamW,
    "Adam": torch.optim.Adam,
    "SGD": torch.optim.SGD,
}


class _MultiDtypeZeroOptimizer(torch.optim.Optimizer):
    """Wraps multiple ZeroRedundancyOptimizers (one per dtype) as a single Optimizer."""

    _is_multi_dtype_zero_optimizer = True

    def __init__(self, optimizers):
        """Compose multiple ZeRO optimizers without a flat params list.

        torch.optim.Optimizer.__init__ requires a flat params iterable,
        which we cannot provide here (params are split by dtype across child
        optimizers). Initialise the required attributes manually instead.
        """
        self._optimizers = optimizers
        # Attributes expected by torch.optim.Optimizer and LR schedulers.
        self._refresh_public_optimizer_state()
        self.state = {}
        self._hook_for_profile = None  # expected by some PyTorch internals

    def _refresh_public_optimizer_state(self):
        """Refresh Optimizer-like public attributes from child optimizers."""
        self.param_groups = []
        for opt in self._optimizers:
            self.param_groups.extend(opt.param_groups)
        # ``defaults`` is read by some schedulers, e.g. Transformers'
        # cosine_with_min_lr computes ``min_lr / optimizer.defaults["lr"]``.
        # The scheduler still updates every entry in the merged ``param_groups``
        # above, so inheriting defaults from the first child optimizer does not
        # limit LR decay to the first child optimizer.
        #
        # TODO: Support explicit per-param-group LR scheduler settings so
        # min-lr floors can be configured per group instead of deriving one
        # global ratio from ``defaults["lr"]``.
        self.defaults = dict(self._optimizers[0].defaults) if self._optimizers else {}

    def zero_grad(self, set_to_none=True):
        """Clear gradients of all child optimizers."""
        for opt in self._optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        """Copy model gradients to FP32 masters, step, then sync updated weights back."""
        if closure is not None:
            raise NotImplementedError(
                "_MultiDtypeZeroOptimizer does not support closure-based optimizers."
            )
        for opt in self._optimizers:
            opt.step()
        return None

    def state_dict(self):
        """Return a list of state_dicts, one per child optimizer (order matches __init__)."""
        return [opt.state_dict() for opt in self._optimizers]

    def load_state_dict(self, state_dict):
        """Restore each child optimizer from the corresponding state_dict, then refresh param_groups."""
        if len(state_dict) != len(self._optimizers):
            raise ValueError(
                f"Expected {len(self._optimizers)} optimizer state dicts, got {len(state_dict)}."
            )
        for opt, opt_state_dict in zip(self._optimizers, state_dict):
            opt.load_state_dict(opt_state_dict)
        self._refresh_public_optimizer_state()

    def consolidate_state_dict(self, to=0):
        """Consolidate each child ZeRO optimizer state dict."""
        for opt in self._optimizers:
            opt.consolidate_state_dict(to=to)


class _FP32MasterStateProxy(MutableMapping):
    """Expose fp32 master optimizer state using the corresponding model params."""

    def __init__(self, master_state, model_to_master):
        self._master_state = master_state
        self._model_to_master = model_to_master
        self._master_to_model = {master: model for model, master in model_to_master.items()}

    def _translate_key(self, key):
        return self._model_to_master.get(key, key)

    def __getitem__(self, key):
        return self._master_state[self._translate_key(key)]

    def __setitem__(self, key, value):
        self._master_state[self._translate_key(key)] = value

    def __delitem__(self, key):
        del self._master_state[self._translate_key(key)]

    def __iter__(self):
        for key in self._master_state:
            yield self._master_to_model.get(key, key)

    def __len__(self):
        return len(self._master_state)


def _master_init_from(param, native_master=False, *, native_dtype=None):
    """Seed masters from the exact source, never the rounded FP8 grid.

    Native dtype is resolved from training configuration, not checkpoint dtype.
    The conversion-time stash is consumed and freed after initialization.
    """
    stash = getattr(param, "_pretrained_hp", None)
    src = stash if stash is not None else param.detach()
    if native_master:
        dtype = native_dtype if native_dtype is not None else param.dtype
    else:
        dtype = torch.float32
    if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError(f"Master weights require a high-precision floating dtype, got {dtype}.")
    master = src.detach().to(dtype=dtype).clone()
    if stash is not None:
        del param._pretrained_hp
    return master


def _is_fp8_param(param) -> bool:
    """Recognize TE quantized tensors as well as native float8 storage."""
    return "Float8" in type(param).__name__ or "float8" in str(getattr(param, "dtype", ""))


def _cast_masters_to_fp8(pairs) -> None:
    """Batch TE master writeback when available; otherwise quantize by copy."""
    if not pairs:
        return
    cast = None
    if torch.distributed.is_available() and torch.distributed.is_initialized() and all(
        hasattr(p, "_get_quantizer") for p, _ in pairs
    ):
        try:
            from transformer_engine.pytorch.tensor.utils import cast_master_weights_to_fp8 as cast
        except ImportError:
            cast = None
    if cast is None:
        for param, master in pairs:
            param.copy_(master.to(dtype=param.dtype))
        return
    cast(
        [p for p, _ in pairs],
        [m.detach().view(-1) for _, m in pairs],
        [0] * len(pairs),
        torch.distributed.group.WORLD,
    )


class _FP32MasterOptimizerAdapter(torch.optim.Optimizer):
    """Local optimizer adapter that updates a ZeRO shard through fp32 masters."""

    _base_optimizer_cls = None
    _native_master = False
    _native_dtype = None
    _fp8_only = False

    def __init__(self, params, **kwargs):
        if self._base_optimizer_cls is None:
            raise TypeError("_FP32MasterOptimizerAdapter requires a base optimizer class.")

        self._owned_pairs: list[tuple[nn.Parameter, nn.Parameter]] = []
        self._model_to_master: dict[nn.Parameter, nn.Parameter] = {}
        master_groups = [self._make_master_group(group) for group in _normalize_param_groups(params)]

        self._optimizer = self._base_optimizer_cls(master_groups, **kwargs)
        self._hook_for_profile = None
        self._refresh_public_optimizer_state()

    def _make_master_group(self, group: dict) -> dict:
        master_group = {key: value for key, value in group.items() if key != "params"}
        master_params = []
        for param in _as_param_list(group["params"]):
            if self._fp8_only and not _is_fp8_param(param):
                master_params.append(param)
                continue
            master = nn.Parameter(
                _master_init_from(param, self._native_master, native_dtype=self._native_dtype),
                requires_grad=param.requires_grad,
            )
            master_params.append(master)
            self._owned_pairs.append((param, master))
            self._model_to_master[param] = master
        master_group["params"] = master_params
        return master_group

    def _refresh_public_optimizer_state(self):
        """Refresh Optimizer-like public attributes from the wrapped optimizer."""
        self.param_groups = self._optimizer.param_groups
        self.defaults = dict(self._optimizer.defaults)
        self.state = _FP32MasterStateProxy(self._optimizer.state, self._model_to_master)

    def zero_grad(self, set_to_none=True):
        """Clear gradients of the owned model/master parameter pairs."""
        for param, master in self._owned_pairs:
            if param.grad is not None:
                if set_to_none:
                    param.grad = None
                else:
                    param.grad.detach_()
                    param.grad.zero_()
            if master.grad is not None:
                if set_to_none:
                    master.grad = None
                else:
                    master.grad.detach_()
                    master.grad.zero_()
        self._optimizer.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        """Apply one optimizer step after copying model gradients to FP32 master weights."""
        if closure is not None:
            raise NotImplementedError(
                "_FP32MasterOptimizerAdapter does not support closure-based optimizers."
            )

        for param, master in self._owned_pairs:
            grad = param.grad
            if grad is None:
                master.grad = None
                continue
            if self._fp8_only and grad.dtype == master.dtype:
                master.grad = grad.detach()
                continue
            if master.grad is None:
                master.grad = torch.empty_like(master)
            master.grad.copy_(grad.detach().to(dtype=master.dtype))

        result = self._optimizer.step()
        with torch.no_grad():
            self._write_back_params()
        return result

    def _write_back_params(self):
        """Derive live parameters from updated masters."""
        if self._fp8_only:
            _cast_masters_to_fp8(self._owned_pairs)
        else:
            for param, master in self._owned_pairs:
                param.copy_(master.to(dtype=param.dtype))

    def add_param_group(self, param_group):
        """Add a new parameter group, mirrored into the fp32 master optimizer."""
        master_group = self._make_master_group(param_group)
        self._optimizer.add_param_group(master_group)
        self._refresh_public_optimizer_state()

    def state_dict(self):
        """Return the underlying fp32 master optimizer's state dict."""
        return self._optimizer.state_dict()

    def load_state_dict(self, state_dict):
        """Load a state dict into the underlying fp32 master optimizer."""
        self._optimizer.load_state_dict(state_dict)
        self._refresh_public_optimizer_state()

    def local_checkpoint_state_dict(self):
        """Return rank-local optimizer state, including fp32 master weights."""
        return {
            "optimizer": self._optimizer.state_dict(),
            "master_params": [
                master.detach() for _, master in self._owned_pairs
            ],
        }

    def load_local_checkpoint_state_dict(self, state_dict, sync_params=False):
        """Restore optimizer and masters, optionally re-deriving live weights."""
        master_params = state_dict["master_params"]
        if len(master_params) != len(self._owned_pairs):
            raise ValueError(
                f"Expected {len(self._owned_pairs)} master parameters, got "
                f"{len(master_params)}. Checkpoints written before masters were "
                "limited to FP8 parameters hold one master per parameter and "
                "cannot be resumed with this layout."
            )

        self._optimizer.load_state_dict(state_dict["optimizer"])
        migrated_dtypes = {
            (str(saved.dtype), str(master.dtype))
            for saved, (_, master) in zip(master_params, self._owned_pairs)
            if saved.dtype != master.dtype
        }
        if migrated_dtypes:
            logger.warning(
                "Restoring master weights with dtype conversion %s. This is a "
                "precision migration, not a bitwise continuation; native follows --dtype.",
                sorted(migrated_dtypes),
            )
        with torch.no_grad():
            for saved_master, (_, master) in zip(master_params, self._owned_pairs):
                if saved_master.shape != master.shape:
                    raise ValueError(
                        "FP32 master parameter shape mismatch: "
                        f"expected {tuple(master.shape)}, got {tuple(saved_master.shape)}."
                    )
                master.copy_(saved_master)
            if sync_params:
                self._write_back_params()
        self._refresh_public_optimizer_state()


def _make_fp32_master_optimizer_class(
    optimizer_cls, native_master=False, fp8_only=False, *, native_dtype=None
):
    """Build a local optimizer class for ZeroRedundancyOptimizer."""

    class _FP32MasterOptimizer(_FP32MasterOptimizerAdapter):
        _base_optimizer_cls = optimizer_cls
        _native_master = native_master
        _native_dtype = native_dtype
        _fp8_only = fp8_only

    name = getattr(optimizer_cls, "__name__", optimizer_cls.__class__.__name__)
    _FP32MasterOptimizer.__name__ = f"FP32Master{name}"
    _FP32MasterOptimizer.__qualname__ = _FP32MasterOptimizer.__name__
    return _FP32MasterOptimizer


def _build_plain_muon_optimizer(model: nn.Module, training_args) -> torch.optim.Optimizer:
    """Muon over the model's own parameters, for a plain (non tensor_wise) DDP run.

    Every rank runs the same update on the full DDP-reduced gradients, so the
    replicas stay equal without a collective; Newton-Schulz and the momentum are
    replicated, not sharded, and there is no fp32 master.
    """
    muon_parameters, adamw_parameters = [], []
    for name, parameter in unwrap_model(model).named_parameters():
        if not parameter.requires_grad:
            continue
        route = muon_parameters if muon_route(name, parameter) == "muon" else adamw_parameters
        route.append((name, parameter))

    stacked = [name for name, parameter in adamw_parameters if parameter.ndim == 3]
    if stacked and is_rank_zero():
        logger.info(
            "--optimizer muon: %d 3-D parameters stay on AdamW (e.g. %s); 3-D "
            "expert stacks on Muon require TensorWise and a model policy that selects them.",
            len(stacked), stacked[0],
        )

    dtypes = {parameter.dtype for _, parameter in muon_parameters + adamw_parameters}
    if dtypes != {torch.float32} and is_rank_zero():
        logger.warning(
            "--optimizer muon updates the model parameters in place and keeps its "
            "state in their dtype (%s); there is no fp32 master on this path.",
            ", ".join(sorted(str(dtype) for dtype in dtypes)),
        )
    return build_muon_optimizer_from_args(muon_parameters, adamw_parameters, training_args)


def add_clip_metrics(optimizer: torch.optim.Optimizer, metrics: dict) -> None:
    """Append group norms from this clipping pass, preserving existing model metrics."""
    if isinstance(optimizer, DMuonOptimizerAdapter):
        for key, value in optimizer.last_clip_metrics.items():
            metrics.setdefault(key, value)


def build_optimizer(model: nn.Module, training_args) -> torch.optim.Optimizer:
    """Build the training optimizer.

    - Build per-module LR parameter groups via ``build_param_groups``.
    - Select AdamW/Adam/SGD from ``training_args.optimizer``.
    - Use ZeRO-1 to shard optimizer states when ``--zero-optimizer`` is enabled with DDP.
    - Split mixed-dtype parameters into per-dtype ZeRO optimizers to satisfy ZeroRedundancyOptimizer dtype constraints.
    - ``muon`` builds LoongForge Muon over the model parameters; the tensor_wise
      trainers build their own over fp32 masters and do not come through here.
    """

    optimizer_name = training_args.optimizer
    # Guard before Muon/DMuon early returns, even if callers skip validation.
    if optimizer_name.lower() in ("muon", "dmuon") and (
        fp8_weight_enabled(training_args)
        or any(_is_fp8_param(p) for p in model.parameters() if p.requires_grad)
    ):
        raise ValueError(
            f"FP8 primary weights do not support stock --optimizer {optimizer_name.lower()}: "
            "this path has no shared master-weight guard."
        )
    if optimizer_name.lower() == "muon":
        return _build_plain_muon_optimizer(model, training_args)
    if optimizer_name.lower() == "dmuon":
        groups = build_param_groups(model, training_args) if training_args.lr_group else None
        return build_dmuon_optimizer(model, training_args, param_groups=groups)

    groups = build_param_groups(model, training_args)
    if optimizer_name not in OPTIMIZER_REGISTRY:
        supported = ", ".join(OPTIMIZER_REGISTRY)
        raise ValueError(f"Unknown optimizer '{training_args.optimizer}'. Supported optimizers: {supported}.")
    optimizer_cls = OPTIMIZER_REGISTRY[optimizer_name]
    if optimizer_cls is None:
        raise ImportError(
            f"Optimizer '{optimizer_name}' is not available: "
            "the corresponding backend (TransformerEngine or Apex) is not installed."
        )

    kwargs = {"lr": training_args.lr_base, "weight_decay": training_args.weight_decay}
    if optimizer_cls in (torch.optim.AdamW, torch.optim.Adam):
        kwargs.update(betas=(training_args.adam_beta1, training_args.adam_beta2), eps=training_args.adam_eps)
        if optimizer_name == "TorchFusedAdamW":
            kwargs["fused"] = True
    elif optimizer_name == "COATAdamW":
        # AdamW with FP8 (E4M3) first/second moments (COAT dynamic range expansion).
        if training_args.zero_optimizer:
            raise ValueError("--optimizer COATAdamW does not support --zero-optimizer.")
        kwargs.update(betas=(training_args.adam_beta1, training_args.adam_beta2), eps=training_args.adam_eps)
        logger.info("Using COATAdamW: FP8 (E4M3) optimizer states, per-128 group dynamic range expansion")
    elif optimizer_name in ("TEFusedAdamW", "ApexFusedAdamW"):
        kwargs.update(betas=(training_args.adam_beta1, training_args.adam_beta2), eps=training_args.adam_eps)
        kwargs["adam_w_mode"] = True
        logger.info("Using %s optimizer", optimizer_name)

    use_zero = training_args.zero_optimizer

    fp8_weight = fp8_weight_enabled(training_args)
    has_fp8_params = _has_fp8_params(groups)
    # Frozen FP8 storage is valid: GR00T keeps its converted backbone frozen and
    # updates the BF16 action head. Only trainable FP8 weights need master copies.
    if fp8_weight and not has_fp8_params and not getattr(model, '_primary_fp8_shards', None):
        if not any(_is_fp8_param(p) for p in model.parameters() if not p.requires_grad):
            raise RuntimeError('Found no trainable FP8 parameter, frozen FP8 weight, or FSDP FP8 shard.')
    if has_fp8_params and not fp8_weight:
        raise RuntimeError("Trainable FP8 parameters found without --fp8-param.")
    if has_fp8_params and use_zero:
        raise ValueError("--fp8-param does not support --zero-optimizer.")

    dtype_stats = {}
    for group in groups:
        for p in group.get("params", []):
            if p.requires_grad:
                stats = dtype_stats.setdefault(p.dtype, {"tensors": 0, "elements": 0})
                stats["tensors"] += 1
                stats["elements"] += p.numel()
    param_dtypes = set(dtype_stats)
    if is_rank_zero():
        summary = ", ".join(
            f"{dtype}: {stats['tensors']} tensors/{stats['elements']} elems"
            for dtype, stats in sorted(dtype_stats.items(), key=lambda item: str(item[0]))
        )
        logger.info("Optimizer trainable parameter dtypes: %s", summary or "none")

    # ZeRO Stage-1: shard optimizer states across DDP ranks
    if use_zero:
        strategy = training_args.distributed_strategy
        parameters_as_bucket_view = training_args.zero_parameters_as_bucket_view
        zero_master_dtype = training_args.zero_master_param_dtype
        if strategy == "ddp":
            if zero_master_dtype == "fp32":
                logger.info("Using ZeroRedundancyOptimizer (ZeRO Stage-1) with fp32 master params")
                fp32_master_optimizer_cls = _make_fp32_master_optimizer_class(optimizer_cls)
                if len(param_dtypes) > 1:
                    logger.info(
                        f"Mixed dtype params {param_dtypes}: using per-dtype "
                        "ZeroRedundancyOptimizer with fp32 master params"
                    )
                    dtype_groups = _split_param_groups_by_dtype(groups)
                    opts = [
                        ZeroRedundancyOptimizer(
                            dtype_group,
                            optimizer_class=fp32_master_optimizer_cls,
                            parameters_as_bucket_view=parameters_as_bucket_view,
                            **kwargs,
                        )
                        for dtype_group in dtype_groups.values()
                    ]
                    return _MultiDtypeZeroOptimizer(opts)
                return ZeroRedundancyOptimizer(
                    groups,
                    optimizer_class=fp32_master_optimizer_cls,
                    parameters_as_bucket_view=parameters_as_bucket_view,
                    **kwargs,
                )
            # Check for mixed dtype parameters - ZeroRedundancyOptimizer requires uniform dtype
            if len(param_dtypes) > 1:
                # Mixed dtype: split param groups by dtype, one ZeRO optimizer per dtype
                # (mirrors the pattern in mixed_precision_train.py)
                logger.info(
                    f"Mixed dtype params {param_dtypes}: using per-dtype ZeroRedundancyOptimizer"
                )
                dtype_groups = _split_param_groups_by_dtype(groups)
                opts = [
                    ZeroRedundancyOptimizer(
                        dtype_group,
                        optimizer_class=optimizer_cls,
                        parameters_as_bucket_view=parameters_as_bucket_view,
                        **kwargs,
                    )
                    for dtype_group in dtype_groups.values()
                ]
                return _MultiDtypeZeroOptimizer(opts)
            else:
                logger.info("Using ZeroRedundancyOptimizer (ZeRO Stage-1) with DDP")
                return ZeroRedundancyOptimizer(
                    groups,
                    optimizer_class=optimizer_cls,
                    parameters_as_bucket_view=parameters_as_bucket_view,
                    **kwargs,
                )
        else:
            logger.warning(
                "--zero-optimizer ignored: only effective with "
                "--distributed-strategy ddp, current strategy is '%s'.",
                strategy,
            )
    elif training_args.zero_master_param_dtype != "none":
        logger.warning("--zero-master-param-dtype ignored: --zero-optimizer is not set.")

    if has_fp8_params:
        from loongforge.engines.torch.utils.runtime import parse_dtype_from_str

        native_master = training_args.fp8_weight_master_dtype == "native"
        native_dtype = parse_dtype_from_str(training_args.dtype) if native_master else None
        if (
            native_dtype == torch.float16
            and optimizer_cls in (torch.optim.AdamW, torch.optim.Adam)
            and training_args.adam_eps < 2 ** -24
        ):
            raise ValueError(
                "FP16 native master weights with Adam/AdamW require --adam-eps >= 1e-7 "
                "to avoid an epsilon that rounds to zero; alternatively use "
                "--fp8-weight-master-dtype fp32."
            )
        # Native covers FP8 only; preserve existing all-parameter FP32 coverage.
        master_cls = _make_fp32_master_optimizer_class(
            optimizer_cls, native_master=native_master, fp8_only=native_master,
            native_dtype=native_dtype,
        )
        logger.info(
            "FP8 weights: wrapping %s with %s master params (non-ZeRO path; "
            "fp8_weight_master_dtype=%s; training_dtype=%s; coverage=%s).",
            optimizer_name,
            str(native_dtype) if native_master else "torch.float32",
            training_args.fp8_weight_master_dtype,
            training_args.dtype,
            "FP8-only" if native_master else "all-parameters",
        )
        return master_cls(groups, **kwargs)

    optimizer = optimizer_cls(groups, **kwargs)
    return optimizer


def _has_fp8_params(groups) -> bool:
    """True if any trainable parameter has FP8 storage."""
    return any(
        _is_fp8_param(param)
        for group in groups
        for param in group.get("params", [])
        if getattr(param, "requires_grad", False)
    )


def _as_param_list(params) -> list[nn.Parameter]:
    if isinstance(params, torch.Tensor):
        return [params]
    if isinstance(params, set):
        raise TypeError(
            "optimizer parameters need to be organized in ordered collections, "
            "but got a set."
        )
    return list(params)


def _normalize_param_groups(params) -> list[dict]:
    param_groups = list(params)
    if len(param_groups) == 0:
        raise ValueError("optimizer got an empty parameter list")
    if not isinstance(param_groups[0], dict):
        return [{"params": param_groups}]
    return [
        {**group, "params": _as_param_list(group["params"])}
        for group in param_groups
    ]


def _split_param_groups_by_dtype(groups: list[dict]) -> dict[torch.dtype, list[dict]]:
    """Split optimizer param groups by dtype while preserving per-group options.

    Only trainable parameters are split; non-trainable ones are skipped
    (they will not be updated anyway and must not be passed to ZeRO).
    """
    dtype_groups: dict[torch.dtype, list[dict]] = {}
    for group in groups:
        base_group = {k: v for k, v in group.items() if k != "params"}
        params_by_dtype: dict[torch.dtype, list[nn.Parameter]] = {}
        for p in group.get("params", []):
            if not p.requires_grad:
                continue
            params_by_dtype.setdefault(p.dtype, []).append(p)
        for dtype, params in params_by_dtype.items():
            dtype_groups.setdefault(dtype, []).append({**base_group, "params": params})
    return dtype_groups
