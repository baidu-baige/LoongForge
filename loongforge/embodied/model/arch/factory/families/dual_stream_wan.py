# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``dual_stream_wan`` family shell: pixels in, joint attention, Wan towers.

Three models sit in this family (``vpp2``, ``fastwam``, ``internw0_delta``),
and everything they share above the spec layer is here:

* the engine, ``JointAttentionEngine``, because equal-depth streams attending
  jointly per layer *is* this family's topology;
* the batch path, which VAE-encodes pixel video into the latents the video
  stream reads and materialises the three conditions that depend on the
  model's own geometry;
* the two frozen Wan towers, built from the ``source_encoder`` the spec
  declares next to the key each one feeds.

The weight path lives on this family's config rather than on
``ArchModelConfig``: "where do the frozen towers come from" is only a question
for a family that has frozen towers, and a shared field would have to be
filled in by families that have none.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...builder import WorldModel
from ...spec.core import build
from ...spec.world import WorldModelSpec
from ...streams.conditions import InjectionKind
from ...streams.engine import JointAttentionEngine, restrict_to_streams
from ..base import ArchModelBase, ArchModelConfig

__all__ = ["DualStreamWanBase", "DualStreamWanConfig", "FrozenStreamAdapter",
           "SplitStreamAttention", "StagedWorldModel",
           "bind_wan_clip_dtype_contract", "pack_cross_kv"]


@dataclass(frozen=True)
class DualStreamWanConfig(ArchModelConfig):
    """Shared ``model:`` section for the ``dual_stream_wan`` family.

    Attributes:
        model_id: Repo or directory holding the VAE and CLIP image encoder.
            The streams are built from the spec, so this is the *tower* stack
            only; fine-tuned DiT weights arrive via ``--pretrained-checkpoint``.
        compile_vae_encode: Wrap the VAE encode call in ``torch.compile``.
    """

    model_id: str = "Wan-AI/Wan2.1-I2V-14B-480P"
    compile_vae_encode: bool = False


class DualStreamWanBase(ArchModelBase):
    """Shell for the dual-stream Wan family.

    Attributes:
        vae: Frozen video VAE turning pixel frames into latents.
        image_encoder: Frozen CLIP encoder feeding the ``clip_image`` slot.
            ``None`` when the spec declares no such condition.
    """

    engine_cls: Optional[type] = JointAttentionEngine
    config_cls: type = DualStreamWanConfig
    tower_dtypes: Optional[Dict[str, torch.dtype]] = None
    """Per-tower dtype to pin, or ``None`` to let the model-wide cast decide.

    A tower whose dtype is pinned is excluded from that cast rather than cast
    and cast back: rounding FP32 VAE weights through BF16 and widening them
    again is lossy, and the loss is invisible because the dtype afterwards
    looks right. Pinned towers are also frozen and kept in ``eval``.
    """

    passthrough_keys: Tuple[str, ...] = ()
    separate_video_conditioning: bool = False
    """Boolean batch keys ``encode_batch`` forwards to the core as-is.

    Padding and validity masks are produced by the data pipeline and consumed
    by a model's loss or condition hooks, so they travel through the batch
    rather than being derived twice. They are cast to ``bool`` and to the
    latents' device, and a key the sample does not carry is simply absent.
    """

    def __init__(self, config: DualStreamWanConfig, core: WorldModel, *,
                 vae: nn.Module, image_encoder: Optional[nn.Module]) -> None:
        """Wire a built core and its frozen towers into one module.

        Args:
            config: Typed config instance for this model.
            core: Assembled ``WorldModel``.
            vae: Frozen video VAE.
            image_encoder: Frozen CLIP encoder, or ``None``.
        """
        super().__init__(config, core)
        self.vae = vae
        self.image_encoder = image_encoder
        for name, dtype in (self.tower_dtypes or {}).items():
            module = getattr(self, name, None)
            if module is not None:
                module.to(dtype=dtype).requires_grad_(False).eval()

    def _apply(self, fn, recurse=True):
        """Cast the core, moving pinned towers without changing their dtype."""
        if self.tower_dtypes is None:
            return super()._apply(fn, recurse=recurse)
        auxiliaries = {name: self._modules.pop(name)
                       for name in self.tower_dtypes if name in self._modules}
        try:
            super()._apply(fn, recurse=recurse)
            self._dtype = next(self.core.parameters()).dtype
            for name, module in auxiliaries.items():
                if module is None:
                    continue
                dtype = self.tower_dtypes[name]

                def move(tensor, dtype=dtype):
                    device = fn(tensor.new_empty(0)).device
                    return tensor.to(device=device, dtype=(
                        dtype if tensor.is_floating_point() else tensor.dtype))

                module._apply(move, recurse=recurse)
        finally:
            self._modules.update(auxiliaries)
        return self

    def train(self, mode: bool = True) -> "DualStreamWanBase":
        """Keep pinned towers in ``eval`` through the trainer's ``train()``."""
        super().train(mode)
        for name in self.tower_dtypes or {}:
            module = getattr(self, name, None)
            if module is not None:
                module.eval()
        return self

    @classmethod
    def build_towers(cls, cfg: Any, spec: WorldModelSpec) -> Dict[str, Any]:
        """Build the two frozen Wan towers the spec declares.

        Which towers exist is read off the spec rather than decided here: the
        video stream's ``source_encoder`` is the VAE and ``clip_image``'s is
        the CLIP encoder, and a model without the CLIP condition gets ``None``
        without this method knowing which model that is.

        Args:
            cfg: The typed config; ``model_id`` is the weight root.
            spec: The validated spec.

        Returns:
            ``{"vae": ..., "image_encoder": ...}``.

        Raises:
            ValueError: The video stream declares no ``source_encoder``, which
                would leave the family with no way to reach latents.
        """
        video = next((s for s in spec.streams if s.name == "video"), None)
        if video is None or video.source_encoder is None:
            raise ValueError(
                f"model {spec.model_type!r} is in the dual_stream_wan family "
                "but its 'video' stream declares no source_encoder; the "
                "family reads pixels and cannot reach latents without one")
        clip = next((c for c in spec.conditions
                     if c.name == "clip_image" and c.enabled), None)
        return {
            "vae": build(video.source_encoder, spec=spec, path=cfg.model_id),
            "image_encoder": (
                None if clip is None or clip.source_encoder is None
                else build(clip.source_encoder, path=cfg.model_id)),
        }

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
        return self.core(self.encode_batch(self._sample_at_step(batch, iteration)))

    def encode_batch(self, sample: Mapping[str, Any]) -> Dict[str, Any]:
        """Map a pixel-space sample onto the keys the spec declares.

        Three kinds of keys come out: one raw tensor per stream, named by
        ``StreamSpec.batch_key``; one per enabled ``ConditionSpec``, named by
        its ``source_key``; and the masks the spec declares, passed through
        as bool when the sample has them (see ``ArchModelBase._mask_keys``).
        All three lists are read off the spec, so adding a condition to a
        provider does not require editing this method unless the new
        condition needs an encoder that does not exist yet.

        Args:
            sample: Collated batch in pixel space. ``video`` is
                ``[B, 3, T, H, W]`` in ``[-1, 1]``; ``action`` is ``[B, T, D]``.

        Returns:
            The batch ``WorldModel.forward`` consumes.

        Raises:
            KeyError: The sample lacks a key some stream or condition needs.
            ValueError: A stream tensor disagrees with the spec's geometry.
        """
        geo = self.spec.geometry
        video = self._require(sample, "video").to(dtype=self._dtype)
        if video.ndim != 5 or video.shape[1] != 3 or video.shape[2] <= 0:
            raise ValueError("video must be [B,3,T,H,W] with at least one frame")
        latents, condition, condition_video = self._video_latents(sample, video)
        out: Dict[str, Any] = {}
        if "global_step" in sample:
            out["global_step"] = int(sample["global_step"])
        for stream in self.spec.streams:
            if stream.name == "video":
                out[stream.batch_key] = latents
                continue
            value = self._require(sample, stream.name).to(
                device=latents.device, dtype=self._dtype)
            if self.separate_video_conditioning and stream.name == "action" and value.shape != (
                    video.shape[0], geo.action_horizon, geo.action_dim):
                raise ValueError(
                    "action must match geometry [B,action_horizon,action_dim]")
            out[stream.batch_key] = value
        for cond in self.spec.conditions:
            if not cond.enabled:
                continue
            out[cond.source_key] = self._condition_value(
                cond, sample, condition_video, latents, condition)
        for key in self._mask_keys():
            value = sample.get(key)
            if value is not None:
                out[key] = value.to(device=latents.device, dtype=torch.bool,
                                    non_blocking=True)
        for key in self._target_keys():
            value = sample.get(key)
            if value is not None:
                dtype = self._dtype if value.is_floating_point() else value.dtype
                out[key] = value.to(device=latents.device, dtype=dtype,
                                    non_blocking=True)
        for key in self.passthrough_keys:
            if key not in out:
                value = sample.get(key)
                if value is not None:
                    out[key] = value.to(device=latents.device, dtype=torch.bool)
        return out

    @torch.no_grad()
    def _video_latents(self, sample: Mapping[str, Any], video: Tensor
                       ) -> Tuple[Tensor, Optional[Tensor], Tensor]:
        """Encode the stream's latents and the conditioned leading frames.

        Three shapes of sample are covered by one path. Without a history the
        conditioned frames are the target video's own first frame, which is
        the plain i2v case. With ``condition_video`` the history is encoded
        separately, and ``condition_observation_video`` appends one more
        observed frame to it.

        When the config asks for the first-frame fast path, only the
        conditioned frames go through the VAE and the stream's latents are
        allocated as zeros: an action-only stage never reads the noised video
        latents, but the full logical allocation has to stay, because the
        timestep and noise draws are shaped by it and the draw order is part
        of the result.

        Args:
            sample: Collated batch in pixel space.
            video: Target pixel video, already cast to the model dtype.

        Returns:
            Stream latents, conditioned latents (or ``None``), and the pixel
            frames the CLIP slot should encode.

        Raises:
            ValueError: The condition and target videos disagree, or a
                shortened video arrives without the fast path enabled.
        """
        if not self.separate_video_conditioning:
            return self.encode_video(video), None, video
        geo = self.spec.geometry
        logical = sample.get("video_num_frames", geo.num_frames)
        if isinstance(logical, Tensor):
            values = logical.detach().reshape(-1).tolist()
            if not values or any(v != values[0] for v in values):
                raise ValueError("video_num_frames must be identical across batch")
            logical = values[0]
        if logical != geo.num_frames:
            raise ValueError("video_num_frames must match geometry pixel frames")
        fast = getattr(self.config, "action_only_first_frame_fast_path", False)
        if not fast and video.shape[2] != geo.num_frames:
            raise ValueError(
                "shortened video requires action-only first-frame fast path")
        history = sample.get("condition_video")
        if history is None:
            history = sample.get("conditionvideo")
        observation = sample.get("condition_observation_video")
        if history is None and observation is not None:
            raise ValueError("condition_observation_video requires condition_video")
        condition_video = video[:, :, :1] if history is None else history
        if (condition_video.ndim != 5
                or condition_video.shape[:2] != video.shape[:2]
                or condition_video.shape[-2:] != video.shape[-2:]):
            raise ValueError(
                "condition and target video batch/spatial dimensions must match")
        if fast:
            condition = self._encode_pixels(condition_video)
            latents = condition.new_zeros(
                (video.shape[0], geo.latent_channels, *geo.latent_grid))
        else:
            latents = self._encode_pixels(video)
            condition = (latents[:, :, :1] if history is None
                         else self._encode_pixels(history))
        if observation is not None:
            if (observation.ndim != 5 or observation.shape[:2] != video.shape[:2]
                    or observation.shape[2] != 1
                    or observation.shape[-2:] != video.shape[-2:]):
                raise ValueError("condition observation must be [B,3,1,H,W]")
            condition = torch.cat(
                [condition, self._encode_pixels(observation)], dim=2)
        return latents, condition, condition_video

    @torch.no_grad()
    def _encode_pixels(self, video: Tensor) -> Tensor:
        """VAE-encode pixel frames, checking the grid against the geometry.

        The VAE's own dtype wins over the model dtype when it is pinned: an
        FP32 VAE fed BF16 pixels silently computes in BF16.
        """
        geo = self.spec.geometry
        if (video.shape[2] - 1) % geo.vae_temporal_stride:
            raise ValueError("pixel transitions must divide by VAE temporal stride")
        source = (self.tower_dtypes or {}).get("vae")
        pixels = (video if source is None
                  else video.to(dtype=self._dtype).to(dtype=source))
        latents = self.vae.encode(pixels, tiled=False).to(dtype=self._dtype)
        expected = ((video.shape[2] - 1) // geo.vae_temporal_stride + 1,
                    *geo.latent_grid[1:])
        if (latents.shape[1] != geo.latent_channels
                or tuple(latents.shape[2:]) != expected):
            raise ValueError(
                f"VAE produced a {tuple(latents.shape[1:])} latent block while "
                f"the geometry says {(geo.latent_channels, *expected)}. Check "
                "num_frames / frame_height / frame_width / num_views against "
                "the dataset, not the VAE")
        return latents

    @torch.no_grad()
    def encode_video(self, video: Tensor) -> Tensor:
        """VAE-encode a full-length pixel video into the stream's latents.

        Reuses the pixel encoder's dtype and shape checks, then requires the
        full latent grid declared by the geometry.

        Args:
            video: ``[B, 3, T, H, W]`` in ``[-1, 1]``.

        Returns:
            ``[B, latent_channels, f, h, w]`` matching ``geometry.latent_grid``.
        """
        latents = self._encode_pixels(video)
        expected = self.spec.geometry.latent_grid
        if tuple(latents.shape[2:]) != expected:
            raise ValueError(
                f"VAE produced a {tuple(latents.shape[2:])} latent grid while "
                f"geometry says {expected}. Check num_frames / frame_height / "
                "frame_width / num_views against the dataset, not the VAE")
        return latents

    def _condition_value(self, cond: Any, sample: Mapping[str, Any],
                         condition_video: Tensor, latents: Tensor,
                         condition: Optional[Tensor] = None) -> Tensor:
        """Materialise the raw input of one condition slot.

        Three conditions are produced here instead of by the data pipeline,
        each because it depends on the model's own geometry: the CLIP feature
        (the tower is a model weight), the i2v channel-concat block (its
        channel count is ``4 + latent_channels``) and the proprioception vector
        (sliced to the single step the token encoder expects). Everything else
        is taken from the sample as-is.

        Args:
            cond: The ``ConditionSpec`` being materialised.
            sample: Collated batch in pixel space.
            condition_video: The pixel frames the conditioning describes,
                i.e. the history when there is one and the target video's
                first frame otherwise.
            latents: The video stream's latents.
            condition: Latents of the conditioned leading frames, when the
                family encoded them separately.

        Returns:
            A tensor shaped as the condition's consumer expects.

        Raises:
            KeyError: A pass-through condition has no value in the sample.
        """
        if cond.name == "clip_image":
            value = sample.get("clip_fea") if self.separate_video_conditioning else None
            if value is None:
                value = self.encode_first_frame(condition_video)
            return value.to(device=latents.device, dtype=self._dtype)
        if cond.kind is InjectionKind.CHANNEL_CONCAT:
            return self._i2v_channels(cond, latents, condition)
        value = self._require(sample, cond.source_key).to(
            device=latents.device, dtype=self._dtype)
        if cond.encoder is not None and value.ndim == 3:
            # The token encoder takes ``[B, source_width]``; the collator
            # repeats proprioception over the action horizon, so take the step
            # the official implementation takes — the first one.
            value = value[:, 0, :]
        return value

    @torch.no_grad()
    def encode_first_frame(self, video: Tensor) -> Tensor:
        """CLIP-encode the first pixel frame into the ``clip_image`` slot.

        The encoder iterates its argument and interpolates each element, so it
        has to be handed ``[B, 1, 3, H, W]`` — one ``[1, 3, H, W]`` image per
        sample — and not a ``[B, 3, T, H, W]`` video.

        A pinned CLIP dtype is also the dtype its input is fed in, and the
        upstream Wan contract (FP32 LayerNorm, 31 blocks, bicubic resize) is
        bound at the same time: a tower that computes in FP16 but normalises
        in FP16 too is a different encoder.

        Args:
            video: ``[B, 3, T, H, W]`` in ``[-1, 1]``.

        Returns:
            ``[B, 257, 1280]`` CLIP patch features.

        Raises:
            RuntimeError: The spec declares ``clip_image`` but no encoder was
                built, which can only happen through direct construction.
        """
        if self.image_encoder is None:
            raise RuntimeError(
                "the spec declares a 'clip_image' condition but this instance "
                "was built without an image encoder")
        pinned = (self.tower_dtypes or {}).get("image_encoder")
        first = video[:, :, :1].transpose(1, 2).to(dtype=self._dtype)
        if pinned is None:
            return self.image_encoder.encode_image(first).to(dtype=self._dtype)
        encoder = bind_wan_clip_dtype_contract(self.image_encoder)
        return encoder.encode_image(first.to(dtype=pinned)).to(dtype=self._dtype)

    def _i2v_channels(self, cond: Any, latents: Tensor,
                      condition: Optional[Tensor] = None) -> Tensor:
        """Build the image-to-video channel-concat block.

        Layout, matching the upstream Wan i2v input: four mask channels that
        are 1 on the conditioned leading latent frames and 0 elsewhere,
        followed by ``latent_channels`` channels holding the clean latents of
        those same frames and zeros after them. The mask is *generated* from
        the frame count rather than carried in the batch, which is why this is
        one condition of width ``4 + latent_channels`` and not two.

        Args:
            cond: The channel-concat ``ConditionSpec``; its ``width`` is the
                authority on the total channel count.
            latents: The video stream's latents ``[B, C, f, h, w]``; only its
                shape is used when ``condition`` is given.
            condition: Latents of the conditioned frames, when the family
                encoded them separately. Their frame count is then the
                authority on how many frames are conditioned, which is the
                only way a history longer than one frame can be described.

        Returns:
            ``[B, cond.width, f, h, w]``.

        Raises:
            ValueError: ``cond.width`` is not ``4 + latent_channels``, or more
                frames are conditioned than exist.
        """
        channels = latents.shape[1]
        if cond.width != 4 + channels:
            raise ValueError(
                f"condition {cond.name!r} declares width={cond.width}, but the "
                f"i2v block is 4 mask channels + {channels} latent channels = "
                f"{4 + channels}")
        if condition is None:
            frames = getattr(self.config, "condition_frames", None) or 1
            if frames > latents.shape[2]:
                raise ValueError(
                    f"condition_frames={frames} exceeds the {latents.shape[2]} "
                    "latent frames the geometry produces")
            condition = latents[:, :, :frames]
        frames = condition.shape[2]
        if frames > latents.shape[2]:
            raise ValueError(
                f"{frames} conditioned frames exceed the {latents.shape[2]} "
                "latent frames the geometry produces")
        block = latents.new_zeros((latents.shape[0], cond.width,
                                   *latents.shape[2:]))
        block[:, :4, :frames] = 1.0
        block[:, 4:, :frames] = condition
        return block

# ---- stage-wise training: one stream frozen, the rest trained ----
#
# An action stage trains the action stream against a frozen video stream that
# still has to run forward, because the action stream cross-attends its keys
# and values. That is three separate requirements, and all three are the same
# for any family member doing it: the frozen stream's modules must run under
# ``no_grad`` while keeping their checkpoint namespace, its queries must not
# reach the other streams' keys, and it must stay in ``eval`` through every
# ``train()`` call the trainer makes.
#
# ``requires_grad_(False)`` alone covers none of them: it leaves the frozen
# stream in training mode and still builds a graph through the shared
# attention call.


def pack_cross_kv(state):
    """Keep separately projected cross-attention slots in one allocation.

    The slots are concatenated in the state's own slot order (which is
    ``StreamSpec.cross_kv_slots`` order, not insertion luck) and then sliced
    back, so each slot keeps its own values and its own length while the
    memory behind them is contiguous. Values are untouched: this changes the
    allocation, not the numbers.

    Args:
        state: Stream state whose ``extras["cross_kv"]`` holds the projected
            slots.

    Returns:
        A state whose slots are views into one packed tensor.
    """
    context = state.extras["cross_kv"]
    names = tuple(context)
    packed = torch.cat([context[name] for name in names], dim=1)
    extras = dict(state.extras)
    sliced, offset = {}, 0
    for name in names:
        length = context[name].shape[1]
        sliced[name] = packed[:, offset:offset + length]
        offset += length
    extras["cross_kv"] = {**context, **sliced}
    return replace(state, extras=extras)


class FrozenStreamAdapter:
    """Non-owning no-grad adapter retaining the frozen stream's namespace.

    Wrapping rather than subclassing is deliberate: the module stays the same
    object the core registered, so its parameter names, and therefore the
    checkpoint keys, do not move.

    Attributes:
        module: The stream module being run frozen.
        transform: Optional post-processing of ``prepare``'s state.
    """

    def __init__(self, module, transform=None):
        self.module = module
        self.transform = transform

    @torch.no_grad()
    def prepare(self, *args, **kwargs):
        state = self.module.prepare(*args, **kwargs)
        return state if self.transform is None else self.transform(state)

    @torch.no_grad()
    def pre_attn(self, *args, **kwargs):
        return self.module.pre_attn(*args, **kwargs)

    @torch.no_grad()
    def post_attn(self, *args, **kwargs):
        return self.module.post_attn(*args, **kwargs)

    @torch.no_grad()
    def finalize(self, *args, **kwargs):
        return self.module.finalize(*args, **kwargs)


class SplitStreamAttention:
    """Run each stream's queries separately so the frozen one stays grad-free.

    The engine's own joint call would put the frozen stream's queries in the
    same autograd node as the trainable ones, which is what makes a frozen
    video stream cost video-sized activations. Here each stream gets its own
    SDPA call against the keys its visibility plan actually allows, and the
    frozen stream's call runs with grad disabled.

    The frozen stream must not be allowed to attend the others: that would be
    a different model, and silently computing it under ``no_grad`` would hide
    the difference. It raises instead.

    One instance belongs to one engine run (see ``StagedWorldModel.run_group``).
    Masks are reused across layers, keyed by active streams and device; a new
    plan or layout clears them so padding cannot leak between batches.

    Attributes:
        frozen: Stream names to run without grad.
    """

    def __init__(self, frozen=("video",)):
        self.frozen = tuple(frozen)
        self._plan = None
        self._layout = None
        self._masks = {}

    def handles_layer(self, layer_id):
        return True

    def _prepare_mask(self, active, plan, layout, device):
        if plan is not self._plan or layout is not self._layout:
            self._masks.clear()
            self._plan, self._layout = plan, layout
        key = (active, device)
        if key not in self._masks:
            sub_layout, sub_plan = restrict_to_streams(layout, plan, active)
            structural = sub_plan.structural
            # Check structural visibility on CPU, independently of batch
            # padding. Padding must not hide an illegal frozen-stream edge.
            cpu = None if structural is None else structural.to("cpu")
            for name in active:
                if name not in self.frozen:
                    continue
                segment = sub_layout.range_of(name)
                if cpu is None:
                    outside = segment.length != sub_layout.total
                else:
                    rows = cpu[segment.start:segment.stop]
                    outside = (rows[:, :segment.start].any()
                               or rows[:, segment.stop:].any())
                if outside:
                    raise ValueError(
                        f"frozen stream {name!r} must not attend other streams")
            device_plan = replace(
                sub_plan,
                structural=None if structural is None else structural.to(device),
                key_valid=None if sub_plan.key_valid is None
                else sub_plan.key_valid.to(device))
            self._masks[key] = (sub_layout, device_plan.dense_bool().to(device))
        return self._masks[key]

    def run_attention(self, layer_id, qkvs, plan, layout):
        active = tuple(n for n in layout.stream_names if n in qkvs)
        first = qkvs[active[0]].q
        if len({b.q.shape[2] for b in qkvs.values()}) != 1:
            raise ValueError("split attention requires matching head counts")
        sub_layout, mask = self._prepare_mask(
            active, plan, layout, first.device)
        outputs = {}
        for name in active:
            segment = sub_layout.range_of(name)
            rows = mask[..., segment.start:segment.stop, :]
            bundle = qkvs[name]
            if name in self.frozen:
                k, v = bundle.k, bundle.v
                rows = rows[..., segment.start:segment.stop]
            else:
                k = torch.cat([qkvs[n].k for n in active], dim=1)
                v = torch.cat([qkvs[n].v for n in active], dim=1)
            with torch.set_grad_enabled(
                    torch.is_grad_enabled() and name not in self.frozen):
                out = F.scaled_dot_product_attention(
                    bundle.q.transpose(1, 2), k.transpose(1, 2),
                    v.transpose(1, 2), attn_mask=rows)
                outputs[name] = out.transpose(1, 2).contiguous()
        return outputs


class StagedWorldModel(WorldModel):
    """A core with some streams frozen, trained and dispatched as one stage.

    Three behaviours come with the stage and are therefore here rather than in
    each model: the freeze itself (also reachable through the trainer's
    ``--freeze-modules`` default hook), keeping the frozen stream and the
    inactive heads in ``eval`` across ``train()``, and running the group with
    the frozen adapter plus the split attention override.

    Inactive heads keep their parameters so a strict load of the full
    checkpoint still succeeds; they are simply not dispatched, which is the
    subclass's business through ``spec.heads``.

    Attributes:
        frozen_streams: Streams trained nowhere in this stage.
        pack_frozen_context: Pack the frozen stream's cross-attention slots
            into one allocation before the layers run.
    """

    frozen_streams: Tuple[str, ...] = ("video",)
    pack_frozen_context: bool = False

    def freeze_modules(self):
        """Default stage freeze, also exposed through the trainer hook."""
        for name in self.frozen_streams:
            self.blocks[name].requires_grad_(False)
        active = {h.name for h in self.spec.heads}
        for name, head in self.heads.items():
            if name not in active:
                head.requires_grad_(False)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        for name in self.frozen_streams:
            self.blocks[name].eval()
        active = {h.name for h in self.spec.heads}
        for name, head in self.heads.items():
            if name not in active:
                head.eval()
        return self

    def _stage_module(self, name):
        if name not in self.frozen_streams:
            return self.blocks[name]
        return FrozenStreamAdapter(
            self.blocks[name],
            transform=pack_cross_kv if self.pack_frozen_context else None)

    def run_group(self, group, inputs, conditions, runtime):
        index = self.spec.attention_groups.index(group)
        modules = {n: self._stage_module(n) for n in group.stream_names}
        return self.engine.run(
            group, {n: inputs[n] for n in group.stream_names},
            modules, self.plans[index], self.layout, conditions=conditions,
            timesteps={n: runtime.model_timesteps.get(n)
                       for n in group.stream_names},
            captures={n: layers for n, layers in self.captures.items()
                      if n in group.stream_names},
            override=SplitStreamAttention(self.frozen_streams))


def bind_wan_clip_dtype_contract(encoder):
    """Adapt a source_encoder-built Wan CLIP tower without replacing weights.

    Upstream runs this tower in FP16 with three contracts the generic tower
    does not keep: LayerNorm computes in FP32, the visual trunk stops one
    block early and keeps the class token, and the pixels are resized with
    bicubic interpolation before normalisation. Rebinding ``__class__`` keeps
    every ``Parameter`` object identical, so the checkpoint namespace and any
    already-captured references survive.

    Heavy tower dependencies must not be imported at module scope, and an
    unknown or stub encoder keeps its existing ``encode_image``.

    Args:
        encoder: The built image encoder, possibly a stub.

    Returns:
        The same object, with the contract bound once.
    """
    from ....dreamzero.modules import wan_video_image_encoder as wan_clip

    if (not isinstance(encoder, wan_clip.WanImageEncoder)
            or getattr(encoder, "wan_dtype_contract", False)):
        return encoder

    class WanClipLayerNorm(wan_clip.LayerNorm):
        def forward(self, x):
            weight = None if self.weight is None else self.weight.float()
            bias = None if self.bias is None else self.bias.float()
            return F.layer_norm(x.float(), self.normalized_shape, weight, bias,
                                self.eps).type_as(x)

    class WanClipVisionTransformer(wan_clip.VisionTransformer):
        def forward(self, x, interpolation=False, use_31_block=False):
            if self.pool_type not in ("token", "token_fc"):
                raise ValueError("Wan CLIP features require a class token")
            tokens = self.patch_embedding(x).flatten(2).permute(0, 2, 1)
            tokens = torch.cat(
                [self.cls_embedding.expand(x.size(0), -1, -1), tokens], dim=1)
            position = (wan_clip.pos_interpolate(self.pos_embedding, tokens.size(1))
                        if interpolation else self.pos_embedding)
            tokens = self.dropout(tokens + position)
            if self.pre_norm is not None:
                tokens = self.pre_norm(tokens)
            blocks = self.transformer[:-1] if use_31_block else self.transformer
            return blocks(tokens)

    class WanClipImageEncoder(wan_clip.WanImageEncoder):
        def encode_image(self, videos):
            size = (self.model.image_size,) * 2
            pixels = torch.cat([F.interpolate(frame, size=size, mode="bicubic",
                                              align_corners=False) for frame in videos])
            normalize = self.transforms.transforms[-1]
            return self.model.visual(normalize(pixels.mul(0.5).add(0.5)),
                                     use_31_block=True).clone()

    visual = encoder.model.visual
    for module in visual.modules():
        if type(module) is wan_clip.LayerNorm:
            module.__class__ = WanClipLayerNorm
    if type(visual) is wan_clip.VisionTransformer:
        visual.__class__ = WanClipVisionTransformer
    if type(encoder) is wan_clip.WanImageEncoder:
        encoder.__class__ = WanClipImageEncoder
    encoder.wan_dtype_contract = True
    return encoder
