# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``video_stream`` family shell: pixels in, joint attention, Wan towers.

Every WAM on the composable stack is a subclass of ``VideoStreamFamilyBase`` with
declarations only, and everything they share above the spec layer is here:

* the core, ``WorldModel``, and its engine, ``JointAttentionEngine``, because
  equal-depth streams attending jointly per layer *is* this family's topology;
* the batch path, a loop over the spec: each stream and condition is read by
  the ``BatchSource`` it declares (``streams/sources.py``), so the shell names
  no stream, condition or batch key;
* the two frozen Wan towers, built from the ``source_encoder`` the spec
  declares next to the key each one feeds, and handed to the sources of the
  entries they are bound to.

The weight path lives on this family's config rather than on
``ArchModelConfig``: "where do the frozen towers come from" is only a question
for a family that has frozen towers, and a shared field would have to be
filled in by families that have none.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Any, ClassVar, Dict, Mapping, Optional, Tuple

import torch
from torch import Tensor, nn

from loongforge.engines.torch.distributed.context import DistributedContext

from ...spec.batch_inputs import DeclaresBatchInputs
from ...spec.world import WorldModelSpec
from ...streams.conditions import ConditionSpec
from ...streams.engine import JointAttentionEngine
from ...streams.sources import BatchSource, SampleCondition, SampleTensor, SourceContext
from ..base import ArchCore, ArchModelBase, ArchModelConfig, TowerSource
from ..world_model import WorldModel

__all__ = ["VideoStreamFamilyBase", "VideoStreamFamilyConfig"]

_STREAM_SOURCE = SampleTensor()
_CONDITION_SOURCE = SampleCondition()


@dataclass(frozen=True)
class VideoStreamFamilyConfig(ArchModelConfig):
    """Shared ``model:`` section for the ``video_stream`` family.

    Attributes:
        model_id: Repo or directory holding the VAE and CLIP image encoder.
            The streams are built from the spec, so this is the *tower* stack
            only; fine-tuned DiT weights arrive via ``--pretrained-checkpoint``.
        compile_vae_encode: Wrap each stream tower's encode call in
            ``torch.compile``.
    """

    model_id: str = "Wan-AI/Wan2.1-I2V-14B-480P"
    compile_vae_encode: bool = False
    compile_blocks: ClassVar[bool] = False


def _readers(spec: WorldModelSpec, source: TowerSource) -> Optional[Tuple[BatchSource, ...]]:
    """The sources that run ``source``'s tower, or ``None`` when its spec entry is absent."""
    if source.stream is not None:
        stream = next((s for s in spec.streams if s.name == source.stream), None)
        if stream is None:
            return None
        sharing = tuple(c.source or _CONDITION_SOURCE for c in spec.conditions
                        if c.enabled and c.source_encoder_stream == source.stream)
        return (stream.source or _STREAM_SOURCE, *sharing)
    cond = next((c for c in spec.conditions if c.enabled and c.name == source.condition), None)
    return None if cond is None else (cond.source or _CONDITION_SOURCE,)


class VideoStreamFamilyBase(ArchModelBase):
    """Shell for the video-stream family, and the shared WAM shell.

    Subclasses declare class attributes only; the batch path is read off the
    spec's ``BatchSource`` declarations.

    Attributes:
        vae: Frozen video VAE turning pixel frames into latents, or ``None``
            when the video stream reads pre-encoded latents.
        image_encoder: Frozen CLIP encoder feeding the ``clip_image`` slot.
            ``None`` when the spec declares no such condition.
    """

    config_cls: type = VideoStreamFamilyConfig
    core_cls = WorldModel
    core_options = {"engine_cls": JointAttentionEngine}
    tower_sources = {
        "vae": TowerSource(stream="video"),
        "image_encoder": TowerSource(condition="clip_image", required=False),
    }

    @classmethod
    def _tower_sources_for(cls, spec: WorldModelSpec) -> Mapping[str, TowerSource]:
        sources = dict(cls.tower_sources)
        for name, source in tuple(sources.items()):
            if source.stream is None:
                continue
            readers = _readers(spec, source)
            # A stream tower no declared source needs is optional: the stream may read pre-encoded inputs.
            if readers is not None and not any(reader.requires_tower for reader in readers):
                sources[name] = replace(source, required=False)
        for cond in spec.conditions:
            if not cond.enabled or cond.source_cache is None:
                continue
            if cond.name in sources or any(source.condition == cond.name for source in sources.values()):
                raise ValueError(f"Condition {cond.name!r} conflicts with a family tower")
            sources[cond.name] = TowerSource(
                condition=cond.name, required=cond.source_encoder is not None, path_field=None, rank_local=True)
        return sources

    def __init__(self, config: VideoStreamFamilyConfig, core: ArchCore | None = None,
                 **towers: nn.Module | None) -> None:
        super().__init__(config, core, **towers)
        self._extra_inputs = frozenset(key for key, _ in self.spec.batch_inputs)
        self._cached_conditions = tuple(
            (cond, cond.source_cache.bind(config))
            for cond in self.spec.conditions if cond.enabled and cond.source_cache is not None)
        for cond, _ in self._cached_conditions:
            # A source-cache encoder reports its output width as ``context_dim``.
            encoder = self.rank_local_tower(cond.name)
            if encoder is None:
                if cond.source_encoder is not None:
                    raise ValueError(
                        f"Condition {cond.name!r} declares a source encoder that was not built. "
                        f"Use from_pretrained(config) or pass {cond.name}=encoder")
                continue
            try:
                width = encoder.context_dim
            except AttributeError as exc:
                raise ValueError(f"Condition {cond.name!r} encoder must declare context_dim") from exc
            if width != cond.width:
                raise ValueError(
                    f"Condition {cond.name!r} encoder context_dim {width} "
                    f"does not match the condition width {cond.width}")
        # Bind tower names only. Registering a shared module twice would
        # duplicate its checkpoint keys.
        stream_towers = {source.stream: name for name, source in self.tower_sources.items()
                         if source.stream is not None and not source.rank_local}
        self._stream_towers: Dict[str, str] = {
            stream.name: stream_towers[stream.name] for stream in self.spec.streams if stream.name in stream_towers}
        self._condition_towers: Dict[str, str] = {}
        for cond in self.spec.conditions:
            if not cond.enabled or cond.source_cache is not None:
                continue
            if cond.source_encoder_stream is not None:
                if cond.source_encoder_stream not in self._stream_towers:
                    raise ValueError(
                        f"Condition {cond.name!r} reuses stream {cond.source_encoder_stream!r}'s encoder, "
                        "but no tower is bound to that stream")
                self._condition_towers[cond.name] = self._stream_towers[cond.source_encoder_stream]
            elif cond.source_encoder is not None:
                matches = [name for name, source in self.tower_sources.items() if source.condition == cond.name]
                if len(matches) != 1:
                    raise ValueError(f"Condition {cond.name!r} requires exactly one TowerSource, got {matches}")
                self._condition_towers[cond.name] = matches[0]
            else:
                continue
            if cond.source is None or not cond.source.requires_tower:
                raise ValueError(
                    f"Condition {cond.name!r} declares a frozen tower, so its source must run one; "
                    f"got {cond.source!r}")
        for key, tower in self._stream_towers.items():
            if self.tower_sources[tower].required and self._modules.get(tower) is None:
                raise ValueError(f"Missing required tower {tower!r} for stream {key!r}")
        if config.compile_blocks:
            if self.sharding_plan is None:
                raise ValueError("Block compilation requires declared tensor boundaries")
            # FSDP and optimizer hooks run outside the compiled tensor operations.
            for module in self.sharding_plan.layer_modules(self.core):
                module.forward = torch.compile(module.forward, dynamic=False, fullgraph=True)
        if config.compile_vae_encode:
            for name in dict.fromkeys(self._stream_towers.values()):
                if self._modules.get(name) is not None:
                    self._modules[name].compile()
        unused = tuple(f"{name}." for name, source in self.tower_sources.items()
                       if source.stream is not None and not source.rank_local
                       and self._modules.get(name) is None and source.declared_in(self.spec) is None)
        if unused:
            self.register_load_state_dict_pre_hook(partial(self._omit_unused_towers, unused))

    def convert_to_fsdp(self, *, mesh, mp_policy, offload_policy=None, reshard_after_forward=True,
                        use_dmuon=False) -> VideoStreamFamilyBase:
        """Run the declared optimizer-aware plan before FSDP replaces the parameters."""
        if not use_dmuon or self.sharding_plan is None:
            raise ValueError("DMuon requires a declared sharding plan")
        return self.sharding_plan.shard(self, mesh=mesh, mp_policy=mp_policy, offload_policy=offload_policy,
                                        reshard_after_forward=reshard_after_forward)

    @staticmethod
    def _omit_unused_towers(prefixes: Tuple[str, ...], module: nn.Module, state_dict: dict, prefix: str,
                            *args: Any) -> None:
        """Accept older full-shell checkpoints when a stream's inputs are exclusively pre-encoded."""
        for key in tuple(state_dict):
            if key.startswith(tuple(prefix + tower for tower in prefixes)):
                del state_dict[key]

    def on_train_begin(self, *, ctx: DistributedContext) -> None:
        """Also bind the trainer's data-parallel group as the loss group unless explicitly overridden."""
        super().on_train_begin(ctx=ctx)
        if isinstance(self.core, WorldModel) and self.core.loss_process_group is None:
            self.core.loss_process_group = ctx.data_parallel_group

    def forward(self, batch: Any, iteration: Optional[int] = None
                ) -> Tuple[Tensor, Dict[str, Any]]:
        """Run one training step. Interface I4: ``(loss, metrics)``.

        Args:
            batch: Either a ``FastWAMPreparedBatch`` or a plain dict with the
                same keys (``video``, ``action``, ``context``, ``proprio``).
            iteration: Optimizer steps completed before this one, from the
                trainer; it becomes the core's ``global_step``
                (``ArchModelBase._sample_at_step``).

        Returns:
            The weighted total loss and the per-term metrics dict.

        Raises:
            ValueError: The sample already carries a different
                ``global_step``.
        """
        total, metrics = self.core(
            self.encode_batch(self._sample_at_step(batch, iteration)))
        return total, self._publish_metrics(total, metrics)

    def encode_batch(self, sample: Mapping[str, Any]) -> Dict[str, Any]:
        """Map a sample onto the keys the spec declares.

        Each stream, then each enabled condition, is read by its declared
        ``BatchSource``. The first stream's tensor fixes the batch device and
        size; source caches are filled before the conditions read them. The
        spec's batch inputs and loss targets, and the inputs declared by
        ``batch_checks``, are forwarded after.

        Args:
            sample: Collated batch, in whatever space the sources read.

        Returns:
            The batch the core's forward consumes.

        Raises:
            KeyError: The sample lacks a key some source needs.
            ValueError: A stream tensor disagrees with the spec's geometry.
        """
        spec = self.spec
        pixel_cache: Dict[str, Tensor] = {}
        encoded: Dict[str, Any] = {}
        if "global_step" in sample:
            encoded["global_step"] = int(sample["global_step"])
        anchor: Optional[Tensor] = None
        for stream in spec.streams:
            ctx = self._source_context(
                sample, key=stream.batch_key, label=f"stream {stream.name!r}", anchor=anchor,
                tower=self._stream_towers.get(stream.name), declares_tower=stream.source_encoder is not None,
                pixel_cache=pixel_cache)
            result = (stream.source or _STREAM_SOURCE)(ctx)
            self._store_source(ctx, result, encoded)
            if anchor is None:
                anchor = encoded[stream.batch_key]
        for cond, cache in self._cached_conditions:
            sample = cache.fill(
                sample, condition=cond, encoder=self.rank_local_tower(cond.name),
                batch_size=anchor.shape[0], device=self._model_device(), dtype=self._dtype)
        for cond in spec.conditions:
            if not cond.enabled or cond.source_key in encoded:
                continue
            ctx = self._source_context(
                sample, key=cond.source_key, label=f"condition {cond.name!r}", anchor=anchor, condition=cond,
                tower=self._condition_towers.get(cond.name),
                declares_tower=cond.source_encoder is not None or cond.source_encoder_stream is not None,
                pixel_cache=pixel_cache)
            self._store_source(ctx, (cond.source or _CONDITION_SOURCE)(ctx), encoded)
        device = anchor.device
        for key, target_dtype in spec.batch_inputs:
            value = encoded.get(key, sample.get(key))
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

    def _store_source(self, ctx: SourceContext, result: Tensor | Mapping[str, Tensor],
                      encoded: Dict[str, Any]) -> None:
        """A source may emit declared auxiliary tensors, but may not overwrite another input."""
        if isinstance(result, Tensor):
            encoded[ctx.key] = result
            return
        if ctx.key not in result:
            raise ValueError(f"{ctx.label} did not supply {ctx.key!r}")
        for key in result:
            if key != ctx.key and (key not in self._extra_inputs or key in encoded or ctx.sample.get(key) is not None):
                raise ValueError(f"{ctx.label} cannot supply undeclared or duplicate input {key!r}")
        encoded.update(result)

    def _model_device(self) -> torch.device:
        return next(self.core.parameters()).device

    def _source_context(self, sample: Mapping[str, Any], *, key: str, label: str, anchor: Optional[Tensor],
                        tower: Optional[str], declares_tower: bool, pixel_cache: Dict[str, Tensor],
                        condition: Optional[ConditionSpec] = None) -> SourceContext:
        return SourceContext(
            sample=sample, geometry=self.spec.geometry, dtype=self._dtype, key=key, label=label,
            resolve_device=self._model_device, condition=condition, anchor=anchor,
            encode=None if tower is None else partial(self._run_tower, tower, label),
            declares_tower=declares_tower, pixel_cache=pixel_cache)

    @torch.no_grad()
    def _run_tower(self, name: str, label: str, pixels: Tensor, **kwargs: Any) -> Tensor:
        """Run frozen tower ``name``, honouring its pinned dtype.

        Inputs are rounded to the model dtype first, so an FP32-pinned tower
        sees the same values a model-dtype tower would; outputs come back in
        the model dtype.
        """
        tower = self._modules.get(name)
        if tower is None:
            raise RuntimeError(f"{label} needs the frozen tower {name!r}, which was not built")
        pinned = (self.tower_dtypes or {}).get(name)
        inputs = pixels.to(dtype=self._dtype)
        if pinned is not None:
            inputs = inputs.to(dtype=pinned)
        return tower(inputs, **kwargs).to(dtype=self._dtype)
