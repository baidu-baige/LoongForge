# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Native InternW0-Delta per-sample transform."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from loongforge.embodied.data.datasets.transforms.base import BaseTransform
from loongforge.embodied.data.datasets.transforms.registry import (
    TransformBuilderContext,
    register_transform_builder,
)
from loongforge.embodied.data.datasets.transforms.utils.wan_text_cache import model_id_to_enc_id

from ..precomputed_cache import InternW0FeatureCache, load_cache_payload
from .augmentations import LiberoAugmentation, PosttrainAugmentation
from .fields import (
    as_tensor,
    build_field_normalizers,
    build_normalizer,
    encode_action_fields,
    encode_proprio_fields,
)
from .internw0_delta_collator import RAW_VIDEO_KEYS, VAE_LATENT_KEYS
from .video_canvas import (
    current_image_frame,
    encode_video_canvas,
    rgb_as_float,
    split_vlm_encoder_output,
    vlm_current_frames,
    vlm_current_valid_mask,
    vlm_current_view_names,
)

DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def _payload_value(payload: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Return the first present field from a cache payload."""
    for key in keys:
        if payload.get(key) is not None:
            return payload[key]
    return None


class InternW0KeyMappingTransform(BaseTransform):
    """Map one reader sample to the native InternW0 sample contract."""

    def __init__(
        self,
        model_cfg,
        data_cfg,
        dataset_stats=None,
        training: bool = True,
        vlm_online_encoder=None,
        defer_vlm_online_encoding: bool = False,
    ):
        super().__init__(apply_to=[], training=training)
        self.model_cfg = model_cfg
        self.data_cfg = data_cfg
        self.dataset_stats = dataset_stats or {}
        self._defer_vlm_online_encoding = bool(defer_vlm_online_encoding)
        # Explicit single-sample callers may still inject an encoder. Deferred
        # transforms must never retain it across a spawn-worker boundary.
        self._vlm_online_encoder = None if self._defer_vlm_online_encoding else vlm_online_encoder
        spec = model_cfg.build_spec()
        self.geometry = spec.geometry
        self.action_horizon = self.geometry.action_horizon
        self.action_dim = data_cfg.canonical_action_dim
        self.proprio_dim = data_cfg.canonical_proprio_dim
        self.text_width = spec.condition("text").width
        self.text_length = model_cfg.tokenizer_max_len
        self.vlm_width = (
            spec.condition("vlm").width
            if any(condition.name == "vlm" and condition.enabled for condition in spec.conditions)
            else None
        )
        self.norm_stats = {} if self.data_cfg.uses_bimanual_fields else dict(self.dataset_stats)
        if self.data_cfg.norm_stats_path and not self.data_cfg.uses_bimanual_fields:
            stats_path = Path(self.data_cfg.norm_stats_path).expanduser()
            with stats_path.open(encoding="utf-8") as handle:
                self.norm_stats.update(json.load(handle))
        self.field_normalizers = build_field_normalizers(
            self.norm_stats,
            normalization_mode=self.data_cfg.normalization_mode,
            action_dim=self.action_dim,
        )
        self.action_normalizer = build_normalizer(
            self.norm_stats,
            key="action",
            normalization_mode=self.data_cfg.normalization_mode,
        )
        self.proprio_normalizer = build_normalizer(
            self.norm_stats,
            key="observation.state",
            normalization_mode=self.data_cfg.normalization_mode,
        )
        if self.data_cfg.require_libero_state_fields and self.data_cfg.normalization_mode != "identity":
            missing = sorted(
                {"action.default", "state.joint", "state.ee", "state.gripper"} - self.field_normalizers.keys()
            )
            if missing:
                raise ValueError(f"InternW0 LIBERO requires semantic field normalization stats; missing {missing}")
        self._feature_cache = InternW0FeatureCache(data_cfg)

    def _encode_online_vlm(
        self,
        data: Mapping[str, Any],
        prompt: str,
        augmentation: LiberoAugmentation | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        encoder = self._vlm_online_encoder
        if encoder is None:
            return None
        frames = vlm_current_frames(data, augmentation)
        view_valid_mask = vlm_current_valid_mask(data, int(frames.shape[2]))
        encode = getattr(encoder, "encode", None)
        if not callable(encode):
            encode = encoder
        if not callable(encode):
            raise TypeError("InternW0 vlm_online_encoder must be callable")
        kwargs = dict(frames=frames, prompts=[prompt], view_valid_mask=view_valid_mask)
        names = vlm_current_view_names(data, int(frames.shape[2]))
        if names:
            signature = inspect.signature(encoder.forward if isinstance(encoder, torch.nn.Module) else encode)
            if "view_names" in signature.parameters or any(
                param.kind is inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()
            ):
                kwargs["view_names"] = [names]
        try:
            encoded = encode(**kwargs)
        except TypeError as exc:
            try:
                encoded = encode(frames, [prompt], view_valid_mask=view_valid_mask)
            except TypeError:
                raise exc
        context, mask = split_vlm_encoder_output(encoded)
        if context is None or mask is None:
            raise ValueError("InternW0 online VLM encoder must return both context and mask")
        context = as_tensor(context)
        mask = as_tensor(mask, dtype=torch.bool)
        if context.ndim == 3 and context.shape[0] == 1:
            context = context.squeeze(0)
        if mask.ndim == 2 and mask.shape[0] == 1:
            mask = mask.squeeze(0)
        if context.ndim != 2 or context.shape[-1] != self.vlm_width:
            raise ValueError(
                f"InternW0 online VLM context must have shape [L,D] with D={self.vlm_width}, got {tuple(context.shape)}"
            )
        if mask.ndim != 1 or mask.shape[0] != context.shape[0]:
            raise ValueError(
                "InternW0 online VLM mask must have shape [L] matching context, "
                f"got {tuple(mask.shape)} for {tuple(context.shape)}"
            )
        return context, mask

    def _prompt(self, data: dict[str, Any]) -> str:
        task = str(data.get("prompt", data.get("task", "")))
        return task if task.startswith("A video recorded") else DEFAULT_PROMPT.format(task=task)

    def _images(
        self,
        data: dict[str, Any],
        augmentation: LiberoAugmentation | None = None,
        posttrain_augmentation: PosttrainAugmentation | None = None,
    ) -> tuple[dict[str, Any], torch.Tensor | None]:
        return encode_video_canvas(
            data,
            data_cfg=self.data_cfg,
            geometry=self.geometry,
            augmentation=augmentation,
            posttrain_augmentation=posttrain_augmentation,
        )

    def _action(self, data: dict[str, Any]) -> dict[str, torch.Tensor]:
        return encode_action_fields(
            data,
            data_cfg=self.data_cfg,
            action_horizon=self.action_horizon,
            action_dim=self.action_dim,
            field_normalizers=self.field_normalizers,
            action_normalizer=self.action_normalizer,
        )

    def _proprio(self, data: dict[str, Any]) -> dict[str, torch.Tensor]:
        return encode_proprio_fields(
            data,
            data_cfg=self.data_cfg,
            proprio_dim=self.proprio_dim,
            field_normalizers=self.field_normalizers,
            proprio_normalizer=self.proprio_normalizer,
        )

    def _text_cache(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        root = self.data_cfg.text_embedding_cache_dir
        if not root:
            if self.data_cfg.require_text_embedding_cache:
                raise FileNotFoundError("InternW0 requires text_embedding_cache_dir or an inline context/mask pair")
            return None
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        enc_id = model_id_to_enc_id(self.model_cfg.model_id)
        candidates = [
            Path(root) / f"{digest}.t5_len{self.text_length}.{enc_id}.pt",
            Path(root) / f"{digest}.t5_len{self.text_length}.{self.data_cfg.text_embedding_cache_tag}.pt",
            Path(root) / f"{digest}.pt",
        ]
        for path in candidates:
            if path.is_file():
                payload = load_cache_payload(path)
                context = payload.get("context", payload.get("prompt_emb", payload.get("embedding")))
                mask = payload.get("context_mask", payload.get("mask", payload.get("attention_mask")))
                if context is None or mask is None:
                    raise KeyError(f"InternW0 text cache missing context/mask: {path}")
                context = as_tensor(context)
                mask = as_tensor(mask, dtype=torch.bool)
                expected = (self.text_length, self.text_width)
                if context.shape != expected or mask.shape != (self.text_length,):
                    raise ValueError(
                        f"InternW0 text cache must have context {expected} and mask [{self.text_length}]: {path}"
                    )
                if self.data_cfg.text_cache_attend_zero_padding:
                    # The community cache reader clears tokenizer padding, then lets DiT attend to every slot.
                    return context.masked_fill(~mask.unsqueeze(-1), 0), torch.ones_like(mask)
                return context, mask
        if self.data_cfg.require_text_embedding_cache:
            raise FileNotFoundError(f"Missing InternW0 text cache for prompt: {prompt!r}")
        return None

    def _vae_latents(self, data: Mapping[str, Any], raw_video: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        latents = {key: data[key] for key in VAE_LATENT_KEYS if data.get(key) is not None}
        root = self.data_cfg.vae_cache_dir
        if root and len(latents) < len(VAE_LATENT_KEYS):
            cached = self._feature_cache.load_vae(data.get("index"))
            for key in VAE_LATENT_KEYS:
                if key not in latents and cached.get(key) is not None:
                    latents[key] = cached[key]
        missing = [key for key in VAE_LATENT_KEYS if key not in latents]
        if not missing:
            return {key: as_tensor(latents[key]) for key in VAE_LATENT_KEYS}
        if self.data_cfg.require_vae_cache:
            raise KeyError(f"InternW0 VAE cache missing fields: {missing}")
        if (latents or root) and not all(raw_video.get(key) is not None for key in RAW_VIDEO_KEYS):
            raise ValueError(f"Incomplete InternW0 VAE cache requires all RGB inputs for fallback; missing {missing}")
        return {}

    def _vlm_inputs(
        self,
        data: Mapping[str, Any],
        prompt: str,
        augmentation: LiberoAugmentation | None,
    ) -> dict[str, Any]:
        context, mask = data.get("vlm_context_cache"), data.get("vlm_mask_cache")
        if (context is None) != (mask is None):
            raise ValueError("InternW0 inline VLM inputs require both vlm_context_cache and vlm_mask_cache")
        root = self.data_cfg.vlm_cache_dir
        if context is None and root:
            cached = self._feature_cache.load_vlm(data.get("index"))
            context = _payload_value(cached, ("vlm_context_cache", "vlm_context", "context", "embedding"))
            mask = _payload_value(cached, ("vlm_mask_cache", "vlm_attention_mask", "mask", "attention_mask"))
        cache_hit = True
        if context is None or mask is None:
            if self.data_cfg.require_vlm_cache:
                raise FileNotFoundError("InternW0 requires a complete VLM cache context/mask pair for this sample")
            if self._defer_vlm_online_encoding:
                images = vlm_current_frames(data, augmentation).squeeze(0).squeeze(0)
                views = images.shape[0]
                return {
                    "vlm_current_images": images,
                    "vlm_current_view_valid_mask": vlm_current_valid_mask(data, views).squeeze(0).squeeze(0),
                    "vlm_prompt": prompt,
                    "vlm_current_view_names": vlm_current_view_names(data, views),
                    "vlm_cache_hit_mask": torch.tensor(False, dtype=torch.bool),
                }
            online = self._encode_online_vlm(data, prompt, augmentation)
            if online is None:
                raise KeyError(
                    "InternW0 action VLM requires vlm_context_cache and "
                    "vlm_mask_cache from a cache hit or an injected online encoder"
                )
            context, mask = online
            cache_hit = False

        context = as_tensor(context)
        if context.ndim == 3 and context.shape[0] == 1:
            context = context.squeeze(0)
        if context.ndim != 2 or context.shape[-1] != self.vlm_width:
            raise ValueError(
                f"InternW0 vlm_context_cache must have shape [L,D] with D={self.vlm_width}, got {tuple(context.shape)}"
            )
        mask = as_tensor(mask, dtype=torch.bool).reshape(-1)
        if mask.numel() != context.shape[0]:
            raise ValueError("InternW0 vlm_mask_cache length must match vlm_context_cache")
        hit = data.get("vlm_cache_hit_mask")
        hit = as_tensor(cache_hit if hit is None else hit, dtype=torch.bool).reshape(-1)
        if hit.numel() != 1:
            raise ValueError("InternW0 vlm_cache_hit_mask must contain one value per sample")
        return {
            "vlm_context_cache": context.masked_fill(~mask.unsqueeze(-1), 0.0),
            "vlm_mask_cache": mask,
            "vlm_cache_hit_mask": hit[0],
        }

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        if self.data_cfg.camera_keys:
            data = dict(data)
            missing = [key for key in self.data_cfg.camera_keys if key not in data]
            if missing:
                raise ValueError(f"InternW0 sample is missing configured cameras: {missing}")
            data["internw0_camera_keys"] = self.data_cfg.camera_keys
            if self.vlm_width is not None and data.get("vlm_current_images") is None:
                data["vlm_current_images"] = torch.stack(
                    [
                        rgb_as_float(current_image_frame(data[key], name=key), byte_range=True)
                        for key in self.data_cfg.camera_keys
                    ]
                )
                if self.data_cfg.uses_bimanual_fields:
                    data["vlm_current_view_names"] = ("cam_high", "cam_left_wrist", "cam_right_wrist")
                else:
                    data["vlm_current_view_names"] = tuple(
                        key.removeprefix("observation.images.") for key in self.data_cfg.camera_keys
                    )
                if any(data.get(f"{key}_is_pad") is not None for key in self.data_cfg.camera_keys):
                    data["vlm_current_view_is_pad"] = torch.tensor(
                        [
                            bool(as_tensor(data[f"{key}_is_pad"], dtype=torch.bool).reshape(-1)[2])
                            if data.get(f"{key}_is_pad") is not None
                            else False
                            for key in self.data_cfg.camera_keys
                        ]
                    )
        augmentation = None
        if self.training and self.data_cfg.libero_augmentation:
            if (
                self.data_cfg.vae_cache_dir
                or self.data_cfg.vlm_cache_dir
                or any(data.get(key) is not None for key in (*VAE_LATENT_KEYS, "vlm_context_cache"))
            ):
                raise ValueError("LIBERO augmentation requires online VAE and VLM features for the augmented pixels")
            augmentation = LiberoAugmentation.sample()
        posttrain_augmentation = None
        if self.training and self.data_cfg.uses_bimanual_augmentation:
            posttrain_augmentation = PosttrainAugmentation.sample(self.data_cfg.native_posttrain_recipe)
            if posttrain_augmentation is not None:
                if self.data_cfg.vae_cache_dir or self.data_cfg.vlm_cache_dir:
                    raise ValueError("InternW0 native posttrain augmentation requires online visual features")
                if data.get("vlm_current_images") is not None:
                    data = dict(data)
                    data["vlm_current_images"] = posttrain_augmentation.vlm_frames(data["vlm_current_images"])
        prompt = self._prompt(data)
        output: dict[str, Any] = {"prompt": prompt}
        image_output, _ = self._images(data, augmentation, posttrain_augmentation)
        output.update(image_output)
        if self.data_cfg.uses_bimanual_fields:
            for key in ("action", "proprio", "action_is_pad", "action_dim_is_pad", "proprio_dim_is_pad"):
                output[key] = data[key]
        else:
            output.update(self._action(data))
            output.update(self._proprio(data))
        if data.get("proprio_dim_is_pad") is not None:
            pad = as_tensor(data["proprio_dim_is_pad"], dtype=torch.bool)
            if pad.shape != output["proprio_dim_is_pad"].shape:
                raise ValueError("InternW0 proprio_dim_is_pad must match canonical proprio width")
            output["proprio_dim_is_pad"] |= pad
            output["proprio"] = output["proprio"].masked_fill(output["proprio_dim_is_pad"], 0.0)
        if augmentation is not None:
            output["proprio"] = augmentation.proprio(
                output["proprio"],
                output["proprio_dim_is_pad"],
                self.action_horizon,
                time_is_pad=data.get("proprio_is_pad", data.get("observation.state_is_pad")),
            )

        output.update(self._vae_latents(data, image_output))

        context = data.get("context")
        context_mask = data.get("context_mask")
        if context is None or context_mask is None:
            text = self._text_cache(prompt)
            if text is None:
                context = torch.zeros(self.text_length, self.text_width, dtype=torch.float32)
                context_mask = torch.zeros(self.text_length, dtype=torch.bool)
            else:
                context, context_mask = text
        output["context"] = as_tensor(context)
        output["context_mask"] = as_tensor(context_mask, dtype=torch.bool)
        output["context"] = output["context"].masked_fill(
            ~output["context_mask"].unsqueeze(-1),
            0.0,
        )

        if self.vlm_width is not None:
            output.update(self._vlm_inputs(data, prompt, augmentation))

        for key in (
            "action_dim_loss_weight",
            "action_loss_weight",
            "action_loss_weighted_valid_cells",
            "action_loss_weighted_valid_cells_pool",
            "sampling_family",
        ):
            if data.get(key) is not None:
                output[key] = data[key]
        return output


@register_transform_builder("internw0_delta")
def build_internw0_transforms(ctx: TransformBuilderContext):
    """Build the native InternW0 per-sample transform."""
    if getattr(ctx.dataset, "is_prepared_internw0_dataset", False):
        return []
    defer = ctx.data_cfg.defer_vlm_online_encoding or ctx.model_cfg.has_online_vlm
    return [
        InternW0KeyMappingTransform(
            model_cfg=ctx.model_cfg,
            data_cfg=ctx.data_cfg,
            dataset_stats=ctx.dataset_stats,
            defer_vlm_online_encoding=defer,
        )
    ]
