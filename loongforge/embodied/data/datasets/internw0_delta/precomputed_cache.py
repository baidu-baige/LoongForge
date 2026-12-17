# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Load precomputed features into the InternW0 sample contract."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from loongforge.embodied.data.datasets.transforms.utils.wan_text_cache import cache_path, extract_cached_text_payload

from .tensor_shard_cache import TensorShardArtifactReader, load_tensor_payload, validate_sample_index

if TYPE_CHECKING:
    from .transforms.data_configuration_internw0_delta import InternW0DataConfig


_VAE_ARTIFACTS = {
    "vae_latent.current": "video_latents",
    "vae_latent.memory_anchor": "memory_video_anchor_latents",
    "vae_latent.memory_recent": "memory_video_recent_latents",
}
_VLM_ARTIFACT = "vlm.current"

RAW_VIDEO_KEYS = ("video", "memory_video_anchor", "memory_video_recent")
VAE_LATENT_KEYS = tuple(_VAE_ARTIFACTS.values())


def load_cache_payload(path: Path) -> dict[str, Any]:
    """Load a tensor or a dictionary of cached per-sample features on CPU."""
    payload = load_tensor_payload(path)
    if isinstance(payload, torch.Tensor):
        return {"video_latents": payload}
    if not isinstance(payload, dict):
        raise TypeError(f"InternW0 cache must contain a dict or tensor: {path}")
    return payload


def _payload_value(payload: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Return the first present field from a cache payload."""
    for key in keys:
        if payload.get(key) is not None:
            return payload[key]
    return None


class InternW0FeatureCache:
    """Resolve precomputed text, VAE and VLM features for a native sample."""

    def __init__(self, data_cfg: InternW0DataConfig) -> None:
        self._data_cfg = data_cfg
        self._vae_root = data_cfg.vae_cache_dir
        self._vlm_root = data_cfg.vlm_cache_dir
        self._sample_prefix = data_cfg.cache_key_prefix
        self._vae_reader = self._build_reader(
            self._vae_root,
            data_cfg.vae_cache_build_id,
            tuple(_VAE_ARTIFACTS),
            data_cfg,
        )
        self._vlm_reader = self._build_reader(
            self._vlm_root,
            data_cfg.vlm_cache_build_id,
            (_VLM_ARTIFACT,),
            data_cfg,
        )

    @staticmethod
    def _build_reader(
        root: str | None,
        build_id: str | None,
        artifact_ids: tuple[str, ...],
        data_cfg: InternW0DataConfig,
    ) -> TensorShardArtifactReader | None:
        if not root:
            return None
        if not (Path(root).expanduser() / "catalog.json").is_file():
            if data_cfg.cache_dataset_fingerprint is not None:
                raise ValueError("InternW0 cache_dataset_fingerprint requires a community cache catalog.json")
            if build_id is not None:
                raise ValueError("InternW0 cache build_id requires a cache catalog.json")
            return None
        return TensorShardArtifactReader(
            root,
            expected_build_ids={name: build_id for name in artifact_ids} if build_id is not None else None,
            expected_dataset_fingerprint=data_cfg.cache_dataset_fingerprint,
            require_checksums=data_cfg.cache_validation_require_checksums,
            max_cached_shards=data_cfg.cache_max_cached_shards,
        )

    def _load_sample(self, root: str, index: int) -> dict[str, Any] | None:
        directory = Path(root).expanduser()
        prefix = self._sample_prefix
        candidates = (
            directory / f"{prefix}:{index}.pt",
            directory / f"{prefix}_{index}.pt",
            directory / prefix / f"{index}.pt",
            directory / f"{index}.pt",
        )
        for path in candidates:
            if path.is_file():
                return load_cache_payload(path)
        return None

    def load_vae(self, index: Any) -> dict[str, Any]:
        """Read the window, anchor and recent latent fields available for a sample."""
        if not self._vae_root:
            return {}
        index = validate_sample_index(index)
        reader = self._vae_reader
        if reader is None:
            return self._load_sample(self._vae_root, index) or {}
        result = {}
        for artifact_id, output_key in _VAE_ARTIFACTS.items():
            if not reader.has_artifact(artifact_id):
                continue
            payload = reader.get(artifact_id, index)
            if payload is None:
                continue
            if set(payload) != {"latent"}:
                raise ValueError(f"InternW0 VAE artifact {artifact_id} must expose only the latent value")
            result[output_key] = payload["latent"]
        return result

    def load_vlm(self, index: Any) -> dict[str, Any] | None:
        """Return the VLM payload, or None only when no entry exists."""
        if not self._vlm_root:
            return None
        index = validate_sample_index(index)
        reader = self._vlm_reader
        if reader is None:
            return self._load_sample(self._vlm_root, index)
        if not reader.has_artifact(_VLM_ARTIFACT):
            return None
        payload = reader.get(_VLM_ARTIFACT, index)
        if payload is None:
            return None
        if set(payload) != {"context", "mask"}:
            raise ValueError("InternW0 VLM artifact must expose context and mask")
        return {
            "vlm_context_cache": payload["context"],
            "vlm_mask_cache": payload["mask"],
        }

    def load_text(
        self, prompt: str, *, length: int, width: int, encoder_id: str,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Read a text context and mask using the configured cache formats."""
        root = self._data_cfg.text_embedding_cache_dir
        if not root:
            if self._data_cfg.require_text_embedding_cache:
                raise FileNotFoundError("InternW0 requires text_embedding_cache_dir or an inline context/mask pair")
            return None
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_root = Path(root).expanduser()
        # Precomputation writes the configured tag, even when an older encoder-ID file exists.
        candidates = [
            cache_path(cache_root, prompt, length, self._data_cfg.text_embedding_cache_tag),
            cache_path(cache_root, prompt, length, encoder_id),
            cache_root / f"{digest}.pt",
        ]
        for path in candidates:
            if path.is_file():
                payload = load_cache_payload(path)
                try:
                    context, mask = extract_cached_text_payload(payload)
                except KeyError as exc:
                    raise KeyError(f"InternW0 text cache missing context/mask: {path}") from exc
                expected = (length, width)
                if context.shape != expected or mask.shape != (length,):
                    raise ValueError(
                        f"InternW0 text cache must have context {expected} and mask [{length}]: {path}"
                    )
                if self._data_cfg.text_cache_attend_zero_padding:
                    # The community cache reader clears tokenizer padding, then lets DiT attend to every slot.
                    return context.masked_fill(~mask.unsqueeze(-1), 0), torch.ones_like(mask)
                return context, mask
        if self._data_cfg.require_text_embedding_cache:
            raise FileNotFoundError(f"Missing InternW0 text cache for prompt: {prompt!r}")
        return None

    def resolve_vae(self, data: Mapping[str, Any], raw_video: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        """Resolve complete latents, preferring inline fields, with RGB fallback."""
        latents = {key: data[key] for key in VAE_LATENT_KEYS if data.get(key) is not None}
        root = self._vae_root
        if root and len(latents) < len(VAE_LATENT_KEYS):
            cached = self.load_vae(data.get("index"))
            for key in VAE_LATENT_KEYS:
                if key not in latents and cached.get(key) is not None:
                    latents[key] = cached[key]
        missing = [key for key in VAE_LATENT_KEYS if key not in latents]
        if not missing:
            return {key: torch.as_tensor(latents[key], dtype=torch.float32) for key in VAE_LATENT_KEYS}
        if self._data_cfg.require_vae_cache:
            raise KeyError(f"InternW0 VAE cache missing fields: {missing}")
        if (latents or root) and not all(raw_video.get(key) is not None for key in RAW_VIDEO_KEYS):
            raise ValueError(f"Incomplete InternW0 VAE cache requires all RGB inputs for fallback; missing {missing}")
        return {}

    def resolve_vlm(self, data: Mapping[str, Any]) -> tuple[Any, Any]:
        """Read an inline pair or the corresponding per-sample VLM cache."""
        context, mask = data.get("vlm_context_cache"), data.get("vlm_mask_cache")
        if (context is None) != (mask is None):
            raise ValueError("InternW0 inline VLM inputs require both vlm_context_cache and vlm_mask_cache")
        if context is None and self._vlm_root:
            cached = self.load_vlm(data.get("index"))
            if cached is None:
                return None, None
            context = _payload_value(cached, ("vlm_context_cache", "vlm_context", "context", "embedding"))
            mask = _payload_value(cached, ("vlm_mask_cache", "vlm_attention_mask", "mask", "attention_mask"))
            if context is None or mask is None:
                raise ValueError(
                    f"InternW0 VLM cache for sample {data['index']} in {self._vlm_root} requires both context and mask"
                )
        return context, mask

    def has_visual_features(self, data: Mapping[str, Any]) -> bool:
        """Whether visual augmentation would conflict with configured or inline features."""
        return bool(
            self._vae_root or self._vlm_root
            or any(data.get(key) is not None for key in (*VAE_LATENT_KEYS, "vlm_context_cache", "vlm_mask_cache"))
        )
