# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Read and validate InternW0 tensor-shard v3 artifacts."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, Iterable

import torch


CACHE_SCHEMA_VERSION = 3
CATALOG_TYPE = "wam_artifact_cache"
ARTIFACT_TYPE = "wam_artifact"
TENSOR_SHARD_BACKEND = "tensor_shard_v3"
_RAGGED_OFFSETS_SUFFIX = ".__offsets"


def validate_sample_index(value: Any) -> int:
    if isinstance(value, torch.Tensor) and value.numel() == 1:
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("InternW0 sample cache lookup requires a non-negative integer index")
    return int(value)


def cache_key_for_sample(index: int) -> str:
    """Return the community cache key for one global dataset index."""
    return f"sample:{validate_sample_index(index)}"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text.lower())


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception as exc:
        raise ValueError(f"Unable to read {label}: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return payload


def _safe_relative_path(root: Path, raw_path: Any, *, label: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(f"{label} path must be a non-empty string")
    path = (root / raw_path).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} path escapes cache root: {raw_path!r}") from exc
    return path


def _dtype_from_name(raw_dtype: Any) -> torch.dtype:
    value = str(raw_dtype).strip()
    aliases = {
        "bool": torch.bool,
        "torch.bool": torch.bool,
        "uint8": torch.uint8,
        "torch.uint8": torch.uint8,
        "int64": torch.int64,
        "torch.int64": torch.int64,
        "float16": torch.float16,
        "torch.float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "torch.bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "torch.float32": torch.float32,
    }
    try:
        return aliases[value]
    except KeyError as exc:
        raise ValueError(f"Unsupported community cache dtype: {raw_dtype!r}") from exc


@dataclass(frozen=True)
class _TensorSpec:
    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]

    @property
    def ragged(self) -> bool:
        return bool(self.shape and self.shape[0] == -1)


@dataclass(frozen=True)
class _Artifact:
    artifact_id: str
    root: Path
    build_id: str
    contract: dict[str, Any]
    values: dict[str, _TensorSpec]
    index: dict[str, dict[str, Any]]
    shards: dict[str, dict[str, Any]]


def _parse_contract(
    artifact_id: str,
    payload: Any,
) -> tuple[dict[str, Any], dict[str, _TensorSpec]]:
    if not isinstance(payload, dict):
        raise ValueError(f"{artifact_id} manifest contract must be an object")
    if str(payload.get("artifact_id")) != artifact_id:
        raise ValueError(f"{artifact_id} manifest contract id mismatch")
    try:
        sample_count = int(payload["sample_count"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{artifact_id} contract sample_count is invalid") from exc
    if sample_count <= 0:
        raise ValueError(f"{artifact_id} contract sample_count must be positive")
    for name in ("keyspace_fingerprint", "key_codec"):
        if not str(payload.get(name, "")):
            raise ValueError(f"{artifact_id} contract {name} is missing")
    dependencies = payload.get("dependencies")
    if not isinstance(dependencies, dict) or not dependencies:
        raise ValueError(f"{artifact_id} contract dependencies are missing")
    values_payload = payload.get("values")
    if not isinstance(values_payload, dict) or not values_payload:
        raise ValueError(f"{artifact_id} contract values are missing")

    values: dict[str, _TensorSpec] = {}
    for raw_name, raw_spec in values_payload.items():
        name = str(raw_name).strip()
        if not name or not isinstance(raw_spec, dict):
            raise ValueError(f"{artifact_id} contract has an invalid tensor spec")
        shape = raw_spec.get("shape")
        if not isinstance(shape, list) or not shape:
            raise ValueError(f"{artifact_id}.{name} contract shape is invalid")
        shape_tuple = tuple(int(value) for value in shape)
        if any(value == 0 or value < -1 for value in shape_tuple):
            raise ValueError(f"{artifact_id}.{name} contract shape is invalid")
        if shape_tuple.count(-1) > 1 or (-1 in shape_tuple and shape_tuple[0] != -1):
            raise ValueError(f"{artifact_id}.{name} supports only a leading ragged dimension")
        values[name] = _TensorSpec(
            name=name,
            dtype=_dtype_from_name(raw_spec.get("dtype")),
            shape=shape_tuple,
        )
    return payload, values


def load_tensor_payload(path: Path) -> Any:
    """Load cached tensor payloads on CPU."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


class TensorShardArtifactReader:
    """Validate artifact metadata and load indexed tensor rows with a bounded shard cache."""

    def __init__(
        self,
        root: str | Path,
        *,
        expected_build_ids: dict[str, str] | None = None,
        expected_dataset_fingerprint: str | None = None,
        require_checksums: bool = True,
        max_cached_shards: int = 8,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.expected_build_ids = {
            str(key): str(value) for key, value in (expected_build_ids or {}).items() if str(value)
        }
        self.expected_dataset_fingerprint = expected_dataset_fingerprint
        self.require_checksums = bool(require_checksums)
        self.max_cached_shards = max(1, int(max_cached_shards))
        self._catalog: dict[str, Any] | None = None
        self._artifacts: dict[str, _Artifact] = {}
        self._shard_cache: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()

    @property
    def catalog(self) -> dict[str, Any]:
        if self._catalog is None:
            path = self.root / "catalog.json"
            payload = _read_json(path, label="community cache catalog")
            if int(payload.get("schema_version", -1)) != CACHE_SCHEMA_VERSION:
                raise ValueError(f"Community cache catalog schema mismatch: {path}")
            if str(payload.get("cache_type")) != CATALOG_TYPE:
                raise ValueError(f"Community cache catalog type mismatch: {path}")
            if not isinstance(payload.get("artifacts"), dict):
                raise ValueError(f"Community cache catalog artifacts are invalid: {path}")
            self._catalog = payload
        return self._catalog

    def has_artifact(self, artifact_id: str) -> bool:
        return str(artifact_id) in self.catalog["artifacts"]

    def _load_artifact(self, artifact_id: str) -> _Artifact:
        artifact_id = str(artifact_id)
        cached = self._artifacts.get(artifact_id)
        if cached is not None:
            return cached
        entry = self.catalog["artifacts"].get(artifact_id)
        if not isinstance(entry, dict):
            raise FileNotFoundError(f"Community cache artifact {artifact_id!r} is missing from catalog")
        if str(entry.get("backend")) != TENSOR_SHARD_BACKEND:
            raise ValueError(f"{artifact_id} backend mismatch: {entry.get('backend')!r}")
        build_id = str(entry.get("build_id", ""))
        if not build_id:
            raise ValueError(f"{artifact_id} catalog build_id is missing")
        expected_build_id = self.expected_build_ids.get(artifact_id)
        if expected_build_id and build_id != expected_build_id:
            raise ValueError(f"{artifact_id} build_id mismatch: cache={build_id!r} expected={expected_build_id!r}")
        manifest_path = _safe_relative_path(
            self.root,
            entry.get("manifest"),
            label=f"{artifact_id} manifest",
        )
        if manifest_path.name != "manifest.json":
            raise ValueError(f"{artifact_id} manifest must be named manifest.json")
        manifest_checksum = str(entry.get("manifest_sha256", ""))
        if not _is_sha256(manifest_checksum):
            raise ValueError(f"{artifact_id} manifest checksum is invalid")
        if self.require_checksums and _sha256_file(manifest_path) != manifest_checksum:
            raise ValueError(f"{artifact_id} manifest checksum mismatch")

        manifest = _read_json(manifest_path, label=f"{artifact_id} manifest")
        required = {
            "schema_version",
            "cache_type",
            "complete",
            "artifact_id",
            "backend",
            "build_id",
            "contract",
            "index_file",
            "index_sha256",
            "shards",
        }
        missing = sorted(required - set(manifest))
        if missing:
            raise ValueError(f"{artifact_id} manifest misses fields: {missing}")
        if int(manifest["schema_version"]) != CACHE_SCHEMA_VERSION:
            raise ValueError(f"{artifact_id} manifest schema mismatch")
        if str(manifest["cache_type"]) != ARTIFACT_TYPE:
            raise ValueError(f"{artifact_id} manifest type mismatch")
        if not bool(manifest["complete"]):
            raise ValueError(f"{artifact_id} manifest is incomplete")
        if str(manifest["artifact_id"]) != artifact_id:
            raise ValueError(f"{artifact_id} manifest artifact id mismatch")
        if str(manifest["backend"]) != TENSOR_SHARD_BACKEND:
            raise ValueError(f"{artifact_id} manifest backend mismatch")
        if str(manifest["build_id"]) != build_id:
            raise ValueError(f"{artifact_id} manifest build_id mismatch")
        contract, values = _parse_contract(artifact_id, manifest["contract"])
        dataset_fingerprint = contract["dependencies"].get("dataset")
        if self.expected_dataset_fingerprint is not None and dataset_fingerprint != self.expected_dataset_fingerprint:
            raise ValueError(
                f"{artifact_id} dataset fingerprint mismatch: cache={dataset_fingerprint!r} "
                f"expected={self.expected_dataset_fingerprint!r}"
            )

        index_path = _safe_relative_path(
            manifest_path.parent,
            manifest.get("index_file"),
            label=f"{artifact_id} index",
        )
        if index_path.parent != manifest_path.parent:
            raise ValueError(f"{artifact_id} index must be beside manifest.json")
        index_checksum = str(manifest.get("index_sha256", ""))
        if not _is_sha256(index_checksum):
            raise ValueError(f"{artifact_id} index checksum is invalid")
        if self.require_checksums and _sha256_file(index_path) != index_checksum:
            raise ValueError(f"{artifact_id} index checksum mismatch")
        index_payload = _read_json(index_path, label=f"{artifact_id} index")
        if int(index_payload.get("schema_version", -1)) != CACHE_SCHEMA_VERSION:
            raise ValueError(f"{artifact_id} index schema mismatch")
        if str(index_payload.get("artifact_id")) != artifact_id:
            raise ValueError(f"{artifact_id} index artifact id mismatch")
        if str(index_payload.get("build_id")) != build_id:
            raise ValueError(f"{artifact_id} index build_id mismatch")
        if int(index_payload.get("sample_count", -1)) != int(contract["sample_count"]):
            raise ValueError(f"{artifact_id} index sample_count mismatch")
        entries = index_payload.get("entries")
        if not isinstance(entries, dict) or len(entries) != int(contract["sample_count"]):
            raise ValueError(f"{artifact_id} index entries mismatch")

        shard_payload = manifest.get("shards")
        if not isinstance(shard_payload, list) or not shard_payload:
            raise ValueError(f"{artifact_id} manifest has no shards")
        shards: dict[str, dict[str, Any]] = {}
        total_rows = 0
        for raw_shard in shard_payload:
            if not isinstance(raw_shard, dict):
                raise ValueError(f"{artifact_id} shard metadata is invalid")
            name = raw_shard.get("file")
            if not isinstance(name, str) or Path(name).name != name or name in shards:
                raise ValueError(f"{artifact_id} shard name is invalid: {name!r}")
            rows = int(raw_shard.get("rows", 0))
            bytes_count = int(raw_shard.get("bytes", 0))
            checksum = str(raw_shard.get("sha256", ""))
            if rows <= 0 or bytes_count <= 0 or not _is_sha256(checksum):
                raise ValueError(f"{artifact_id} shard metadata is invalid: {raw_shard}")
            shards[name] = dict(raw_shard)
            total_rows += rows
        if total_rows != int(contract["sample_count"]):
            raise ValueError(f"{artifact_id} shard rows do not match contract")

        normalized_index: dict[str, dict[str, Any]] = {}
        for raw_key, raw_entry in entries.items():
            key = str(raw_key)
            if not isinstance(raw_entry, dict):
                raise ValueError(f"{artifact_id} index entry is invalid for {key!r}")
            shard = raw_entry.get("shard")
            offset = raw_entry.get("offset")
            if not isinstance(shard, str) or shard not in shards:
                raise ValueError(f"{artifact_id} index shard is invalid for {key!r}")
            if isinstance(offset, bool):
                raise ValueError(f"{artifact_id} index offset is invalid for {key!r}")
            offset = int(offset)
            if offset < 0 or offset >= int(shards[shard]["rows"]):
                raise ValueError(f"{artifact_id} index offset is out of range for {key!r}")
            normalized_index[key] = {"shard": shard, "offset": offset}

        self._validate_fragments(
            manifest_path.parent,
            artifact_id=artifact_id,
            build_id=build_id,
            contract=contract,
        )
        result = _Artifact(
            artifact_id=artifact_id,
            root=manifest_path.parent,
            build_id=build_id,
            contract=contract,
            values=values,
            index=normalized_index,
            shards=shards,
        )
        self._artifacts[artifact_id] = result
        return result

    @staticmethod
    def _validate_fragments(
        artifact_root: Path,
        *,
        artifact_id: str,
        build_id: str,
        contract: dict[str, Any],
    ) -> None:
        fragment_root = artifact_root / "fragments"
        if not fragment_root.is_dir():
            return
        for path in sorted(fragment_root.glob("rank*.json")):
            payload = _read_json(path, label=f"{artifact_id} fragment")
            if int(payload.get("schema_version", -1)) != CACHE_SCHEMA_VERSION:
                raise ValueError(f"{artifact_id} fragment schema mismatch: {path}")
            if str(payload.get("artifact_id")) != artifact_id:
                raise ValueError(f"{artifact_id} fragment artifact mismatch: {path}")
            if str(payload.get("build_id")) != build_id:
                raise ValueError(f"{artifact_id} fragment build_id mismatch: {path}")
            if payload.get("contract") != contract:
                raise ValueError(f"{artifact_id} fragment contract mismatch: {path}")
            if not isinstance(payload.get("entries"), dict):
                raise ValueError(f"{artifact_id} fragment entries are invalid: {path}")
            if not isinstance(payload.get("shards"), list):
                raise ValueError(f"{artifact_id} fragment shards are invalid: {path}")

    def _load_shard(self, artifact: _Artifact, shard_name: str) -> dict[str, Any]:
        cache_key = (artifact.artifact_id, shard_name)
        cached = self._shard_cache.pop(cache_key, None)
        if cached is not None:
            self._shard_cache[cache_key] = cached
            return cached
        metadata = artifact.shards[shard_name]
        path = artifact.root / "shards" / shard_name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {artifact.artifact_id} shard: {path}")
        if int(path.stat().st_size) != int(metadata["bytes"]):
            raise ValueError(f"{artifact.artifact_id} shard size mismatch: {path}")
        if self.require_checksums and _sha256_file(path) != str(metadata["sha256"]):
            raise ValueError(f"{artifact.artifact_id} shard checksum mismatch: {path}")
        payload = load_tensor_payload(path)
        if not isinstance(payload, dict):
            raise ValueError(f"{artifact.artifact_id} shard payload is not a dict: {path}")
        if int(payload.get("schema_version", -1)) != CACHE_SCHEMA_VERSION:
            raise ValueError(f"{artifact.artifact_id} shard schema mismatch: {path}")
        if str(payload.get("artifact_id")) != artifact.artifact_id:
            raise ValueError(f"{artifact.artifact_id} shard artifact mismatch: {path}")
        if str(payload.get("build_id")) != artifact.build_id:
            raise ValueError(f"{artifact.artifact_id} shard build_id mismatch: {path}")
        keys = payload.get("keys")
        values = payload.get("values")
        if not isinstance(keys, list) or not isinstance(values, dict):
            raise ValueError(f"{artifact.artifact_id} shard values are invalid: {path}")
        if len(keys) != int(metadata["rows"]):
            raise ValueError(f"{artifact.artifact_id} shard row count mismatch: {path}")

        storage_names = set(artifact.values)
        storage_names.update(name + _RAGGED_OFFSETS_SUFFIX for name, spec in artifact.values.items() if spec.ragged)
        if set(values) != storage_names:
            raise ValueError(f"{artifact.artifact_id} shard tensor names mismatch: {path}")
        normalized: dict[str, Any] = {"keys": [str(key) for key in keys]}
        for name, spec in artifact.values.items():
            tensor = values[name]
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"{artifact.artifact_id}.{name} is not a tensor")
            if spec.ragged:
                offsets = values[name + _RAGGED_OFFSETS_SUFFIX]
                if (
                    not isinstance(offsets, torch.Tensor)
                    or offsets.dtype != torch.int64
                    or tuple(offsets.shape) != (len(keys) + 1,)
                    or int(offsets[0]) != 0
                    or bool((offsets[1:] < offsets[:-1]).any().item())
                    or int(offsets[-1]) != int(tensor.shape[0])
                ):
                    raise ValueError(f"{artifact.artifact_id}.{name} ragged offsets are invalid")
                expected_shape = (int(offsets[-1]), *spec.shape[1:])
                normalized[name + _RAGGED_OFFSETS_SUFFIX] = offsets.contiguous()
            else:
                expected_shape = (len(keys), *spec.shape)
            if tuple(tensor.shape) != expected_shape or tensor.dtype != spec.dtype:
                raise ValueError(f"{artifact.artifact_id}.{name} shard tensor contract mismatch")
            normalized[name] = tensor.contiguous()
        self._shard_cache[cache_key] = normalized
        while len(self._shard_cache) > self.max_cached_shards:
            self._shard_cache.popitem(last=False)
        return normalized

    def get(self, artifact_id: str, index: int) -> dict[str, torch.Tensor] | None:
        """Load one sample row, returning ``None`` when the key is absent."""
        key = cache_key_for_sample(index)
        artifact = self._load_artifact(artifact_id)
        entry = artifact.index.get(key)
        if entry is None:
            return None
        shard = self._load_shard(artifact, str(entry["shard"]))
        offset = int(entry["offset"])
        if shard["keys"][offset] != key:
            raise ValueError(f"{artifact_id} index/shard key mismatch: {key!r} vs {shard['keys'][offset]!r}")
        output: dict[str, torch.Tensor] = {}
        for name, spec in artifact.values.items():
            if spec.ragged:
                offsets = shard[name + _RAGGED_OFFSETS_SUFFIX]
                start = int(offsets[offset])
                stop = int(offsets[offset + 1])
                output[name] = shard[name][start:stop].contiguous()
            else:
                output[name] = shard[name][offset].contiguous()
        return output

    def get_many(
        self,
        artifact_id: str,
        indices: Iterable[int],
    ) -> list[dict[str, torch.Tensor] | None]:
        """Load rows in input order while sharing loaded shard payloads."""
        return [self.get(artifact_id, index) for index in indices]
