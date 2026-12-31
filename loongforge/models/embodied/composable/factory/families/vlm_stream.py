# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``vlm_stream`` family shell: a VLM inside the core, images and text in.

This family covers VLA models whose VLM lives in the stream blocks
(``core.blocks``, "VLM-as-a-stream"): its weights are trained with the rest,
so the shell owns no frozen tower. ``StreamCore`` and the joint-attention
engine run the topology; ``encode_batch`` maps the data pipeline's keys onto
the stream and condition keys the spec declares, and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
from torch import Tensor

from loongforge.engines.torch.distributed.context import DistributedContext

from ...spec.batch_inputs import DeclaresBatchInputs
from ...streams.conditions import ConditionSpec
from ...streams.engine import JointAttentionEngine
from ...streams.sources import SampleCondition, SampleTensor, SourceContext
from ..base import ArchModelBase, ArchModelConfig
from ..stream_core import StreamCore

__all__ = ["VlmStreamFamilyBase", "VlmStreamFamilyConfig"]

_STREAM_SOURCE = SampleTensor()
_CONDITION_SOURCE = SampleCondition()


@dataclass(frozen=True)
class VlmStreamFamilyConfig(ArchModelConfig):
    """Shared ``model:`` section for the ``vlm_stream`` family.

    The VLM's weights live in the core's blocks, not in a shell tower, so the
    family adds no weight path to ``ArchModelConfig``.
    """


class VlmStreamFamilyBase(ArchModelBase):
    """Shell for the VLM-as-a-stream family.

    The batch path is read off the spec's ``BatchSource`` declarations, as in
    every family: each stream and condition is read by the source it declares,
    falling back to the plain readers (``SampleTensor`` / ``SampleCondition``).
    There are no frozen towers.
    """

    config_cls: type = VlmStreamFamilyConfig
    core_cls = StreamCore
    core_options = {"engine_cls": JointAttentionEngine}
    tower_sources: Mapping[str, Any] = {}

    def on_train_begin(self, *, ctx: DistributedContext) -> None:
        """Also bind the trainer's data-parallel group as the loss group unless explicitly overridden."""
        super().on_train_begin(ctx=ctx)
        if isinstance(self.core, StreamCore) and self.core.loss_process_group is None:
            self.core.loss_process_group = ctx.data_parallel_group

    def forward(self, batch: Any, iteration: Optional[int] = None
                ) -> Tuple[Tensor, Dict[str, Any]]:
        """Run one training step. Interface I4: ``(loss, metrics)``.

        Args:
            batch: The collated batch, in the keys the spec declares.
            iteration: Optimizer steps completed before this one, from the
                trainer; it becomes the core's ``global_step``
                (``ArchModelBase._sample_at_step``).

        Returns:
            The weighted total loss and the per-term metrics dict.

        Raises:
            ValueError: The sample already carries a different
                ``global_step``.
        """
        if self.batch_source is not None:
            batch = self.batch_source(batch, spec=self.spec, device=self._model_device())
        total, metrics = self.core(
            self.encode_batch(self._sample_at_step(batch, iteration)))
        return total, self._publish_metrics(total, metrics)

    def encode_batch(self, sample: Mapping[str, Any]) -> Dict[str, Any]:
        """Map a sample onto the keys the spec declares.

        Each stream, then each enabled condition, is read by its declared
        ``BatchSource``. The first stream's tensor fixes the batch device and
        size. The spec's batch inputs and loss targets, and the inputs
        declared by ``batch_checks``, are forwarded after.

        Args:
            sample: Collated batch, in whatever space the sources read.

        Returns:
            The batch the core's forward consumes.

        Raises:
            KeyError: The sample lacks a key some source needs.
        """
        spec = self.spec
        encoded: Dict[str, Any] = {}
        if "global_step" in sample:
            encoded["global_step"] = int(sample["global_step"])
        anchor: Optional[Tensor] = None
        for stream in spec.streams:
            ctx = self._source_context(
                sample, key=stream.batch_key, label=f"stream {stream.name!r}", anchor=anchor)
            encoded[stream.batch_key] = (stream.source or _STREAM_SOURCE)(ctx)
            if anchor is None:
                anchor = encoded[stream.batch_key]
        for cond in spec.conditions:
            if not cond.enabled or cond.source_key in encoded:
                continue
            ctx = self._source_context(
                sample, key=cond.source_key, label=f"condition {cond.name!r}", anchor=anchor,
                condition=cond)
            encoded[cond.source_key] = (cond.source or _CONDITION_SOURCE)(ctx)
        if anchor is None:
            raise ValueError(
                f"model {spec.model_type!r}: encode_batch needs at least one stream to "
                "resolve the batch device and size")
        device = anchor.device
        for key, target_dtype in spec.batch_inputs:
            value = sample.get(key)
            if value is None:
                continue
            if target_dtype is not None:
                if not isinstance(value, Tensor):
                    raise TypeError(f"Batch input {key!r} must be a tensor")
                value = value.to(device=device, dtype=target_dtype, non_blocking=True)
            encoded[key] = value
        for target_key in spec.target_keys:
            target = sample.get(target_key)
            if target is not None:
                target_dtype = self._dtype if target.is_floating_point() else target.dtype
                encoded[target_key] = target.to(device=device, dtype=target_dtype, non_blocking=True)
        for check in self.batch_checks:
            if not isinstance(check, DeclaresBatchInputs):
                continue
            for key, target_dtype in check.batch_inputs:
                value = sample.get(key)
                if key not in encoded and value is not None:
                    encoded[key] = value.to(device=device, dtype=target_dtype)
        self._run_batch_checks(encoded)
        return encoded

    def _model_device(self) -> torch.device:
        return next(self.core.parameters()).device

    def _source_context(self, sample: Mapping[str, Any], *, key: str, label: str,
                        anchor: Optional[Tensor],
                        condition: Optional[ConditionSpec] = None) -> SourceContext:
        return SourceContext(
            sample=sample, geometry=self.spec.geometry, dtype=self._dtype, key=key, label=label,
            resolve_device=self._model_device, condition=condition, anchor=anchor)
