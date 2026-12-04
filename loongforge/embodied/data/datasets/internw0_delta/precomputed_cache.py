# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Load precomputed features into the InternW0 sample contract."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from .tensor_shard_cache import TensorShardArtifactReader, load_tensor_payload, validate_sample_index

if TYPE_CHECKING:
    from .transforms.data_configuration_internw0_delta import InternW0DataConfig


_VAE_ARTIFACTS = {
    "vae_latent.current": "video_latents",
    "vae_latent.memory_anchor": "memory_video_anchor_latents",
    "vae_latent.memory_recent": "memory_video_recent_latents",
}
_VLM_ARTIFACT = "vlm.current"


def load_cache_payload(path: Path) -> dict[str, Any]:
    """Load a tensor or a dictionary of cached per-sample features on CPU."""
    payload = load_tensor_payload(path)
    if isinstance(payload, torch.Tensor):
        return {"video_latents": payload}
    if not isinstance(payload, dict):
        raise TypeError(f"InternW0 cache must contain a dict or tensor: {path}")
    return payload


class InternW0FeatureCache:
    """Expose per-sample VAE and VLM features independently of their storage format."""

    def __init__(self, data_cfg: InternW0DataConfig) -> None:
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

    def _load_sample(self, root: str, index: int) -> dict[str, Any]:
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
        return {}

    def load_vae(self, index: Any) -> dict[str, Any]:
        """Read the window, anchor and recent latent fields available for a sample."""
        if not self._vae_root:
            return {}
        index = validate_sample_index(index)
        reader = self._vae_reader
        if reader is None:
            return self._load_sample(self._vae_root, index)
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

    def load_vlm(self, index: Any) -> dict[str, Any]:
        """Read the current VLM context and its attention mask."""
        if not self._vlm_root:
            return {}
        index = validate_sample_index(index)
        reader = self._vlm_reader
        if reader is None:
            return self._load_sample(self._vlm_root, index)
        if not reader.has_artifact(_VLM_ARTIFACT):
            return {}
        payload = reader.get(_VLM_ARTIFACT, index)
        if payload is None:
            return {}
        if set(payload) != {"context", "mask"}:
            raise ValueError("InternW0 VLM artifact must expose context and mask")
        return {
            "vlm_context_cache": payload["context"],
            "vlm_mask_cache": payload["mask"],
        }
