# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Single-stream supervised finetuning with optional TensorWise optimization."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from loongforge.data.embodied import build_dataloader
from loongforge.engines.torch.base_trainer import BaseTrainer
from loongforge.engines.torch.distributed.activation_checkpointing import (
    apply_activation_checkpointing,
)
from loongforge.engines.torch.distributed.checkpoint import (
    detect_checkpoint_format,
    is_framework_checkpoint,
    is_lora_adapter_checkpoint,
    load_pretrained,
    read_adapter_meta,
    save_checkpoint,
)
from loongforge.engines.torch.distributed.utils import is_mixed_param_dtype, unwrap_model
from loongforge.engines.torch.optimizer.clip_gradients import clean_nan_gradients, clip_gradients
from loongforge.engines.torch.optimizer.lr_scheduler import build_scheduler
from loongforge.engines.torch.optimizer.muon_builder import (
    DEFAULT_MUON_NDIMS,
    build_muon_optimizer_from_args,
)
from loongforge.engines.torch.optimizer.optimizer import build_optimizer
from loongforge.engines.torch.optimizer.tensor_wise_optimizer.precision_policy import (
    DefaultParameterPolicy,
    ParameterClassPolicy,
)
from loongforge.engines.torch.optimizer.tensor_wise_optimizer.tensor_wise_optimizer import (
    CollectiveConfig,
    TensorWiseOptimizer,
)
from loongforge.engines.torch.utils.runtime import resolve_dtype
from loongforge.models.catalog import (
    EmbodiedModelFamilies,
    TrainingEngine,
    get_composable_model_families,
)
from loongforge.models.embodied import build_model
from loongforge.training import TrainingPhase
from loongforge.training.torch_args import (
    TrainingArgs,
    validate_tensor_wise_args,
    validate_tensor_wise_checkpoint_args,
)
from loongforge.training.trainer_builder import register_model_trainer

logger = logging.getLogger(__name__)


@register_model_trainer(
    EmbodiedModelFamilies.names() + get_composable_model_families(),
    TrainingPhase.SFT,
    engine=TrainingEngine.TORCH,
)
class FinetuneTrainer(BaseTrainer):
    """Train from the vla dataloader with model hooks and optional TensorWise optimization."""

    _tensor_wise: TensorWiseOptimizer | None = None

    def __init__(self, training_args: TrainingArgs, model_cfg, data_cfg) -> None:
        model_type = model_cfg.model_type if model_cfg is not None else ""
        validate_tensor_wise_args(training_args, model_type)
        super().__init__(training_args, model_cfg, data_cfg)

    # ═══════════════════════════════════════════════
    # Compute — model / data / paradigm
    # ═══════════════════════════════════════════════

    def _build_model(self) -> nn.Module:
        return build_model(self.model_cfg)

    def _build_dataloaders(self) -> Dict[str, DataLoader]:
        dl = build_dataloader(self.model_cfg, self.data_cfg, self.training_args, self.ctx)
        return {"vla": dl}

    def _train_forward(self, batch) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Single forward: call model(batch).

        Returns (loss, log_loss_dict). ``loss`` is the single scalar that needs
        backward; ``log_loss_dict`` carries extra scalars used only for
        printing/reporting.
        """
        dtype = getattr(self, "_compute_dtype", None)
        if dtype is None:
            dtype = resolve_dtype(self.training_args.dtype)
            self._compute_dtype = dtype

        fwd_kwargs = self._select_forward_kwargs(
            iteration=self.completed_steps,
        )

        autocast_ctx = (
            nullcontext()
            if self._cfg_bool("disable_train_autocast", False)
            else torch.autocast("cuda", dtype=dtype)
        )

        with self._fp8_forward_ctx(), autocast_ctx:
            loss, log_loss_dict = self.model(batch, **fwd_kwargs)

        return loss, log_loss_dict

    def _select_forward_kwargs(self, **candidates) -> Dict[str, object]:
        """Keep the candidate kwargs the model ``forward`` can actually accept.

        The trainer offers optional training-context values (``iteration`` today,
        more later); a model opts in either by naming the parameter in its
        ``forward`` signature or by declaring ``**kwargs``. The unwrapped forward
        signature is introspected once and cached. ``*args`` is ignored -- these are
        always passed by keyword.

        Silently dropping a value is the dangerous outcome: ``iteration`` seeds the
        deterministic noise/timestep generators, so losing it downgrades a run to the
        global-RNG path without any error. Hence a ``**kwargs`` model gets everything.
        """
        if getattr(self, "_fwd_param_names", None) is None:
            core = self.model
            for attr in ("_orig_mod", "module"):
                core = getattr(core, attr, core)
            params = list(inspect.signature(core.forward).parameters.values())
            self._fwd_param_names = {
                param.name
                for param in params
                if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                  inspect.Parameter.KEYWORD_ONLY)
            }
            self._fwd_accepts_var_kw = any(
                param.kind is inspect.Parameter.VAR_KEYWORD for param in params
            )
        if self._fwd_accepts_var_kw:
            # **kwargs absorbs whatever is not declared by name.
            return dict(candidates)
        return {
            name: value
            for name, value in candidates.items()
            if name in self._fwd_param_names
        }

    def _forward_backward(self) -> dict:
        """Single-stream gradient-accumulation loop (reuses base timed helpers).

        Returns log_dict — a per-step accumulator of model-provided reporting
        losses; the loop feeds it straight to collect_metrics.
        """
        st = self._stage_timers
        grad_accum = self.training_args.gradient_accumulation_steps
        log_dict: Dict[str, float] = {}
        with st("forward-backward"):
            for micro in range(grad_accum):
                with self._stage_timers("batch-generator"):
                    batch = self._fetch_batch("vla")
                self._on_after_train_batch_fetch(batch, micro)
                self._prepare_model_for_train_step()
                sync_grads = self._should_sync_grads(micro, grad_accum)
                # The gate has to cover the forward, not just the backward —
                # see BaseTrainer._grad_sync_ctx.
                with self._grad_sync_ctx(sync_grads):
                    with st("forward-compute"):
                        loss, log_loss_dict = self._train_forward(batch)
                    self._backward_loss(loss, log_loss_dict, log_dict, grad_accum)
        return log_dict

    def _backward_loss(self, loss: torch.Tensor,
                       log_loss_dict: Dict[str, torch.Tensor],
                       log_dict: Dict[str, float],
                       grad_accum: int) -> None:
        """Scale + spike-guard + backward, accumulating losses into log_dict.

        ``loss`` is the single scalar to backpropagate; it is scaled by
        1/grad_accum, spike-protected, and backwarded. Cross-rank gradient sync is
        gated by the caller's ``_grad_sync_ctx``, which also wraps the forward.

        ``log_loss_dict`` contains model-provided reporting losses, which are
        accumulated into ``log_dict`` across micro-steps.
        """
        threshold = self.training_args.loss_spike_threshold
        with self._stage_timers("backward-compute"):
            # Scale + loss spike protection (zero out to prevent NaN propagation).
            raw_loss = loss
            loss = raw_loss / grad_accum
            loss_val = loss.detach().item()
            is_nan = bool(torch.isnan(loss) or torch.isinf(loss))
            if is_nan or loss_val > threshold:
                self.logger.log_loss_spike(self.completed_steps, loss_val)
                if is_nan:
                    self._step_loss_is_nan = True
                self._step_loss_spiked = True
                loss = loss * 0.0

            # DeepSpeed owns partitioned-gradient reduction and BF16 master
            # gradients; DDP/FSDP use the native autograd path.
            if self.training_args.distributed_strategy == "deepspeed":
                self.model.backward(loss, scale_wrt_gas=False)
            else:
                loss.backward()

        # Print-only losses (summed across micro-steps).
        for key, value in log_loss_dict.items():
            v = value.detach().item() if isinstance(value, torch.Tensor) else float(value)
            log_dict[key] = log_dict.get(key, 0.0) + v / grad_accum

    def _cfg_bool(self, key: str, default: bool = False) -> bool:
        value = getattr(self.model_cfg, key, default)
        if isinstance(value, str):
            return value.lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def _configure_backend_precision(self) -> None:
        """Apply optional CUDA backend precision policy from model config."""
        if not self._cfg_bool("disable_reduced_precision_reduction", False):
            return

        matmul = torch.backends.cuda.matmul
        if hasattr(matmul, "allow_bf16_reduced_precision_reduction"):
            matmul.allow_bf16_reduced_precision_reduction = False
        if hasattr(matmul, "allow_fp16_reduced_precision_reduction"):
            matmul.allow_fp16_reduced_precision_reduction = False

    def _on_after_data_iterators_initialized(self):
        raw = unwrap_model(self.model)
        hook = getattr(raw, "on_after_data_iterators_initialized", None)
        if callable(hook):
            hook(
                args=self.training_args,
                completed_steps=self.completed_steps,
                optimizer=self.optimizer,
                ctx=self.ctx,
            )

    def _on_after_train_batch_fetch(self, batch, micro_step: int) -> None:
        raw = unwrap_model(self.model)
        hook = getattr(raw, "on_after_train_batch_fetch", None)
        if callable(hook):
            hook(
                args=self.training_args,
                completed_steps=self.completed_steps,
                micro_step=micro_step,
                batch=batch,
            )

    def _prepare_model_for_train_step(self):
        """Put model in train mode and let policies re-freeze eval-only modules."""
        self.model.train()
        raw = unwrap_model(self.model)
        if hasattr(raw, "set_frozen_modules_to_eval_mode"):
            raw.set_frozen_modules_to_eval_mode()

    def _on_train_begin(self):
        model = unwrap_model(self.model)
        hook = getattr(model, "on_train_begin", None)
        if callable(hook):
            hook(ctx=self.ctx)
        if self.ctx.is_main:
            logger.info(f"Model: {model.__class__.__name__}")

    # ═══════════════════════════════════════════════
    # Infrastructure
    # ═══════════════════════════════════════════════

    def _wrap_model_for_training(self) -> None:
        if not self.training_args.use_tensor_wise_optimizer:
            super()._wrap_model_for_training()
            return

        parameter_policy = self._build_parameter_policy()
        module = self._prepare_module()
        tensor_wise = TensorWiseOptimizer(
            module,
            parameter_policy,
            self._create_inner_optimizer,
            rank=self.ctx.rank,
            world_size=self.ctx.world_size,
            collective_config=CollectiveConfig.from_model_config(self.model_cfg),
        )
        self._tensor_wise = tensor_wise
        if self.ctx.is_main:
            self._log_precision_summary(tensor_wise)
        self._after_optimizer_built()

    def _build_parameter_policy(self) -> DefaultParameterPolicy | ParameterClassPolicy:
        """Preserve compute dtype and route eligible matrices to Muon when selected."""
        if self.training_args.optimizer.lower() == "muon":
            return DefaultParameterPolicy(muon_ndims=DEFAULT_MUON_NDIMS)
        return DefaultParameterPolicy()

    def _prepare_module(self) -> nn.Module:
        """Prepare the compute replica for TensorWise and preserve mixed parameter dtypes."""
        training_args = self.training_args
        apply_activation_checkpointing(
            self.model,
            training_args.activation_checkpoint_module_patterns,
            training_args.activation_checkpoint_skip_modules,
        )
        if is_mixed_param_dtype(self.model, trainable_only=False):
            return self.model.to(device=self.ctx.device)
        return self.model.to(dtype=resolve_dtype(training_args.dtype), device=self.ctx.device)

    def _create_inner_optimizer(self, tensor_wise: TensorWiseOptimizer) -> torch.optim.Optimizer:
        """Build the optimizer over the FP32 masters owned by this rank."""
        training_args = self.training_args
        if training_args.optimizer.lower() != "muon":
            return build_optimizer(tensor_wise.optimizer_view(), training_args)
        muon_parameters, adamw_parameters = tensor_wise.parameter_plan.split_masters_by_optimizer()
        return build_muon_optimizer_from_args(
            muon_parameters,
            adamw_parameters,
            training_args,
            lr_scale_for=self._muon_lr_scale_for(),
        )

    def _muon_lr_scale_for(self) -> Callable[[str], float] | None:
        """Return an optional learning-rate multiplier by parameter name."""
        return None

    def _after_optimizer_built(self) -> None:
        """Run model hooks that need the TensorWise parameter plan in place."""

    def _log_precision_summary(self, tensor_wise: TensorWiseOptimizer) -> None:
        logger.info(
            f"tensor_wise collective precision: grad_reduce={tensor_wise.grad_reduce_mode} "
            f"parameter_sync={tensor_wise.param_sync_precision} (precision-critical tensors stay fp32)"
        )
        for row in tensor_wise.precision_summary():
            logger.info(
                f"  {row['parameter_class']:<16s} compute={row['compute']:<4s} "
                f"grad_reduce={row['grad_reduce']:<14s} param_sync={row['param_sync']:<14s} "
                f"params={row['params']:d} numel={row['numel']:d} ({100.0 * row['numel_ratio']:.1f}%)"
            )
        plan = tensor_wise.collective_summary()
        logger.info(
            f"tensor_wise overlap: grad={plan['grad_overlap']} param={plan['param_overlap']} "
            f"bucket={plan['bucket_mb']:d}MiB"
        )

    def _build_optimizer(self) -> torch.optim.Optimizer:
        if self._tensor_wise is not None:
            return self._tensor_wise
        return build_optimizer(self.model, self.training_args)

    def _build_scheduler(self):
        """Build LR scheduler."""
        return build_scheduler(self.optimizer, self.training_args)

    @contextmanager
    def _grad_sync_ctx(self, sync_grads: bool) -> Iterator[None]:
        if self._tensor_wise is None:
            with super()._grad_sync_ctx(sync_grads):
                yield
            return

        if sync_grads:
            self._tensor_wise.prepare_for_backward()
        yield

    def _clip_gradients(self, max_norm: float) -> float:
        """Gradient clipping. Returns the pre-clip global gradient norm."""
        if self._tensor_wise is not None:
            return self._tensor_wise.clip_grad_norm_(max_norm)
        if hasattr(self.optimizer, "clip_grad_norm"):
            return self.optimizer.clip_grad_norm(max_norm)
        return clip_gradients(self.model, max_norm)

    def _compute_grad_norm(self) -> float:
        if self._tensor_wise is not None:
            return self._tensor_wise.clip_grad_norm_(0.0)
        return super()._compute_grad_norm()

    def _clean_nan_gradients(self) -> None:
        """Replace NaN/Inf gradients with 0."""
        if self._tensor_wise is not None:
            self._tensor_wise.scrub_nan_gradients()
            return
        if self.training_args.distributed_strategy == "deepspeed":
            raise RuntimeError(
                "NaN gradient cleanup cannot safely rewrite ZeRO-2 partitions. "
                "Use DeepSpeed overflow handling or disable the host-side check."
            )
        clean_nan_gradients(self.model)

    def _materialize_for_load(self, training_args) -> None:
        """Materialize meta-built models before the verified loader compares tensors."""
        materialize = getattr(self.model, "materialize", None)
        if callable(materialize):
            materialize(self.ctx.device, training_args.dtype)

    def _load_pretrained(self, path: str):
        """Load pretrained weights, preferring model.load_pretrained if available.

        Framework-written checkpoints, including packed FP8 weights, already use
        this model's state-dict keys and go through the verified generic loader;
        model loaders handle only their external release formats.
        """
        if is_framework_checkpoint(path):
            load_pretrained(self.model, path, self.ctx)
        elif hasattr(self.model, "load_pretrained"):
            self.model.load_pretrained(path, device=self.ctx.device)
        elif hasattr(self.model, "model") and hasattr(self.model.model, "load_pretrained"):
            self.model.model.load_pretrained(path, device=self.ctx.device)
        else:
            load_pretrained(self.model, path, self.ctx)
        self.logger.log_pretrained_loaded(path)

    def _handle_resume(self, path: str, step: int, epoch: int):
        """Resume model weights from a discovered checkpoint.

        For ``dcp`` and DeepSpeed checkpoints, weight loading is deferred until
        after distributed wrapping, since the backend-specific loader needs its
        sharded layout. Calling ``load_pretrained`` here would also fail because
        there is no consolidated single-file model in a resumable checkpoint dir.
        """
        if is_lora_adapter_checkpoint(path):
            if not self.training_args.use_lora:
                raise ValueError(
                    "Resuming a LoRA adapter checkpoint requires --use-lora."
                )
            meta = read_adapter_meta(path) or {}
            base_checkpoint = meta.get("base_checkpoint")
            if base_checkpoint:
                if self.ctx.is_main:
                    logger.info(
                        "LoRA resume: loading base weights from %s",
                        base_checkpoint,
                    )
                self._load_pretrained(base_checkpoint)
            elif self.ctx.is_main:
                logger.info(
                    "LoRA resume: model provider supplied base weights; "
                    "adapter weights will load before distributed wrapping."
                )
            self._lora_resume_adapter_path = path
            self.completed_steps = step
            self.current_epoch = epoch
            self.logger.log_resume(step)
            return

        if self.training_args.distributed_strategy == "deepspeed":
            if self.ctx.is_main:
                logger.info(
                    "resume: DeepSpeed checkpoint at %s — deferring weight "
                    "load until after engine initialization.",
                    path,
                )
        else:
            fmt = detect_checkpoint_format(path)
            if fmt == "dcp":
                if self.ctx.is_main:
                    logger.info(
                        "resume: detected DCP checkpoint at %s — deferring weight "
                        "load until after wrap_model.",
                        path,
                    )
            else:
                load_pretrained(self.model, path, self.ctx, strict=True)
        self.completed_steps = step
        self.current_epoch = epoch
        self.logger.log_resume(step)

    def _freeze_modules(self, freeze_str: str):
        """Freeze specified modules by dot-path."""
        if not freeze_str:
            freeze_func = getattr(self.model, "freeze_modules", None)
            if callable(freeze_func):
                freeze_func()
            return
        for dot_path in [p.strip() for p in freeze_str.split(",") if p.strip()]:
            current_module = self.model
            successfully_traversed = []
            try:
                for attr_name in dot_path.split("."):
                    current_module = getattr(current_module, attr_name)
                    successfully_traversed.append(attr_name)
                for param in current_module.parameters():
                    param.requires_grad = False
                self.logger.log_frozen_module(dot_path)
            except AttributeError:
                resolved_prefix = ".".join(successfully_traversed) if successfully_traversed else "<root>"
                missing_attr = dot_path.split(".")[len(successfully_traversed)]
                self.logger.log_freeze_not_found(dot_path, resolved_prefix, missing_attr)

    def _save_checkpoint(self):
        validate_tensor_wise_checkpoint_args(self.training_args)
        if self.training_args.distributed_strategy == "deepspeed":
            from loongforge.engines.torch.distributed.deepspeed import (
                save_deepspeed_checkpoint,
            )

            return save_deepspeed_checkpoint(
                self.model,
                checkpoint_dir=self.checkpoint_dir,
                step=self.completed_steps,
                epoch=self.current_epoch,
                dataloader_state=self._get_dataloader_state(),
                ctx=self.ctx,
            )
            return
        save_checkpoint(
            self.model, self.optimizer, self.lr_scheduler,
            self.completed_steps, self.checkpoint_dir, self.ctx, self.training_args,
            epoch=self.current_epoch,
            dataloader_state=self._get_dataloader_state(),
            model_cfg=self.model_cfg,
            data_cfg=self.data_cfg,
        )
        return None

    def _finalize(self) -> None:
        try:
            super()._finalize()
        finally:
            if self._tensor_wise is not None:
                self._tensor_wise.close()

    # ═══════════════════════════════════════════════
    # Data / state — per-loader epoch + one-shot RNG restore
    # ═══════════════════════════════════════════════

    def _init_data_iterator(self, name: str):
        """Initialize iterator for named dataloader and store in self._data_iters.

        Uses a per-loader epoch counter (self._epochs). The primary loader "vla"
        mirrors self.current_epoch (set by checkpoint resume) so its shuffle
        stream is aligned; other loaders start at 0 unless restored.

        SKIP `set_epoch` when this loader's state was just restored via
        `dl.load_state_dict()` — `StatefulDistributedSampler.set_epoch` clears
        the `_yielded` progress counter, which would re-emit the epoch from
        sample 0 and silently undo the in-epoch resume position.
        """
        dl = self.dataloaders[name]
        epoch = self._epochs.get(name, self.current_epoch if name == "vla" else 0)
        sampler = getattr(dl, "sampler", None)
        restored_from_state = name in self._resume_dataloader_state
        if (
            sampler is not None
            and hasattr(sampler, "set_epoch")
            and not restored_from_state
        ):
            sampler.set_epoch(epoch)
        self._epochs[name] = epoch
        self._data_iters[name] = iter(dl)
        # One-shot RNG restore (only the first loader to init triggers it).
        self._maybe_restore_rng_once()
        if self.ctx.is_main:
            logger.info(f"Dataloader '{name}' positioned at epoch={epoch}")

    def _advance_epoch(self, name: str):
        """Move the named dataloader to the next epoch."""
        self._epochs[name] = self._epochs.get(name, 0) + 1
        if name == "vla":
            self.current_epoch = self._epochs[name]
        dl = self.dataloaders[name]
        if hasattr(dl, "sampler") and hasattr(dl.sampler, "set_epoch"):
            dl.sampler.set_epoch(self._epochs[name])
        self._data_iters[name] = iter(dl)

    def _fetch_batch(self, dl_name: str):
        """Fetch next batch, handle epoch boundary by cycling the iterator."""
        batch = self._fetch_batch_cpu(dl_name)
        return self._move_batch_to_device(batch)

    def _fetch_batch_cpu(self, dl_name: str):
        """Fetch next CPU batch without moving it to the training device."""
        try:
            batch = next(self._data_iters[dl_name])
        except StopIteration:
            self._advance_epoch(dl_name)
            batch = next(self._data_iters[dl_name])
        return batch

    def _move_batch_to_device(self, batch):
        """Move a fetched batch to the current model device."""
        device = next(self.model.parameters()).device
        if hasattr(batch, "to"):
            batch = batch.to(device)
        return batch
