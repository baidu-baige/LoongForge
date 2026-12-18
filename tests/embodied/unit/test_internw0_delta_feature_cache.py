# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the community InternW0 tensor-shard cache."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

from loongforge.embodied.data.datasets.internw0_delta.precomputed_cache import InternW0FeatureCache
from loongforge.embodied.data.datasets.internw0_delta.tensor_shard_cache import (
    TensorShardArtifactReader,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.data_configuration_internw0_delta import (
    InternW0DataConfig,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.internw0_delta_collator import (
    RAW_VIDEO_KEYS,
    VAE_LATENT_KEYS,
    InternW0DeltaPreprocessor,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.internw0_delta_transform import (
    InternW0KeyMappingTransform,
)
from loongforge.embodied.model.arch.factory.internw0_delta.config import InternW0DeltaConfig


def test_cache_build_id_requires_artifact_catalog(tmp_path):
    config = InternW0DataConfig(vae_cache_dir=str(tmp_path), vae_cache_build_id="build-a")
    with pytest.raises(ValueError, match="build_id requires a cache catalog"):
        InternW0FeatureCache(config)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dtype_name(dtype: torch.dtype) -> str:
    return {
        torch.bool: "bool",
        torch.float32: "float32",
    }[dtype]


def _write_artifact(
    root: Path,
    artifact_id: str,
    values: dict[str, torch.Tensor],
    *,
    keys: tuple[str, ...] = ("sample:0", "sample:1"),
    ragged_offsets: dict[str, torch.Tensor] | None = None,
    build_id: str = "build-a",
) -> None:
    artifact_root = root / "artifacts" / artifact_id / "builds" / build_id
    shard_root = artifact_root / "shards"
    shard_root.mkdir(parents=True)
    shard_path = shard_root / "shard-00000.pt"
    payload_values: dict[str, torch.Tensor] = dict(values)
    ragged_offsets = ragged_offsets or {}
    for name, offsets in ragged_offsets.items():
        payload_values[f"{name}.__offsets"] = offsets
    torch.save(
        {
            "schema_version": 3,
            "artifact_id": artifact_id,
            "build_id": build_id,
            "keys": list(keys),
            "values": payload_values,
        },
        shard_path,
    )

    contract_values: dict[str, dict[str, Any]] = {}
    for name, tensor in values.items():
        if name in ragged_offsets:
            shape = [-1, *tensor.shape[1:]]
        else:
            shape = list(tensor.shape[1:])
        contract_values[name] = {
            "dtype": _dtype_name(tensor.dtype),
            "shape": shape,
        }
    contract = {
        "artifact_id": artifact_id,
        "sample_count": len(keys),
        "keyspace_fingerprint": "test-keyspace",
        "key_codec": "sample_int@1",
        "dependencies": {"producer": "test-producer", "dataset": "test-dataset-order"},
        "values": contract_values,
        "value_codec": "raw",
    }
    entries = {key: {"shard": shard_path.name, "offset": offset} for offset, key in enumerate(keys)}
    index_path = artifact_root / "index.json"
    index_path.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "artifact_id": artifact_id,
                "build_id": build_id,
                "sample_count": len(keys),
                "entries": entries,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest_path = artifact_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "cache_type": "wam_artifact",
                "complete": True,
                "artifact_id": artifact_id,
                "backend": "tensor_shard_v3",
                "build_id": build_id,
                "contract": contract,
                "index_file": index_path.name,
                "index_sha256": _sha256(index_path),
                "shards": [
                    {
                        "file": shard_path.name,
                        "rows": len(keys),
                        "bytes": shard_path.stat().st_size,
                        "sha256": _sha256(shard_path),
                    }
                ],
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _write_catalog(root: Path, artifact_ids: tuple[str, ...]) -> None:
    artifacts = {}
    for artifact_id in artifact_ids:
        manifest = root / "artifacts" / artifact_id / "builds" / "build-a" / "manifest.json"
        artifacts[artifact_id] = {
            "backend": "tensor_shard_v3",
            "build_id": "build-a",
            "manifest": manifest.relative_to(root).as_posix(),
            "manifest_sha256": _sha256(manifest),
        }
    (root / "catalog.json").write_text(
        json.dumps(
            {
                "schema_version": 3,
                "cache_type": "wam_artifact_cache",
                "artifacts": artifacts,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _make_cache(root: Path) -> None:
    _write_artifact(
        root,
        "vae_latent.current",
        {"latent": torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2)},
    )
    _write_artifact(
        root,
        "vlm.current",
        {
            "context": torch.arange(12, dtype=torch.float32).reshape(3, 4),
            "mask": torch.tensor([True, True, True]),
        },
        keys=("sample:0", "sample:1"),
        ragged_offsets={
            "context": torch.tensor([0, 2, 3], dtype=torch.int64),
            "mask": torch.tensor([0, 2, 3], dtype=torch.int64),
        },
    )
    _write_catalog(root, ("vae_latent.current", "vlm.current"))


def test_reader_decodes_fixed_and_ragged_artifacts(tmp_path: Path) -> None:
    _make_cache(tmp_path)
    reader = TensorShardArtifactReader(tmp_path)

    latent = reader.get("vae_latent.current", 1)
    assert latent is not None
    assert tuple(latent["latent"].shape) == (1, 2, 2)
    torch.testing.assert_close(
        latent["latent"],
        torch.arange(4, 8, dtype=torch.float32).reshape(1, 2, 2),
    )

    vlm = reader.get("vlm.current", 0)
    assert vlm is not None
    assert tuple(vlm["context"].shape) == (2, 4)
    assert tuple(vlm["mask"].shape) == (2,)
    assert bool(vlm["mask"].all())

    rows = reader.get_many("vlm.current", [1, 0])
    assert rows[0] is not None and rows[1] is not None
    assert tuple(rows[0]["context"].shape) == (1, 4)
    assert tuple(rows[1]["context"].shape) == (2, 4)
    assert reader.get("vlm.current", 9) is None
    with pytest.raises(ValueError, match="non-negative integer index"):
        reader.get_many("vlm.current", [1.5])


def test_feature_cache_expands_home_paths_for_catalogs_and_sample_files(tmp_path):
    _make_cache(tmp_path)
    cache_path = "~/" + os.path.relpath(tmp_path, Path.home())
    config = InternW0DataConfig(vlm_cache_dir=cache_path, vlm_cache_build_id="build-a")
    cached = InternW0FeatureCache(config).load_vlm(1)
    assert cached["vlm_context_cache"].shape == (1, 4)

    samples = tmp_path / "samples"
    samples.mkdir()
    torch.save({"context": torch.ones(1, 4), "mask": torch.ones(1, dtype=torch.bool)}, samples / "sample:0.pt")
    config = InternW0DataConfig(vlm_cache_dir="~/" + os.path.relpath(samples, Path.home()))
    assert InternW0FeatureCache(config).load_vlm(0)["context"].shape == (1, 4)


def test_reader_accepts_uppercase_sha256_values(tmp_path):
    _make_cache(tmp_path)
    ids = ("vae_latent.current", "vlm.current")
    for artifact_id in ids:
        manifest = tmp_path / "artifacts" / artifact_id / "builds/build-a/manifest.json"
        payload = json.loads(manifest.read_text())
        payload["index_sha256"] = payload["index_sha256"].upper()
        for shard in payload["shards"]:
            shard["sha256"] = shard["sha256"].upper()
        manifest.write_text(json.dumps(payload))
    _write_catalog(tmp_path, ids)
    catalog = tmp_path / "catalog.json"
    payload = json.loads(catalog.read_text())
    for artifact in payload["artifacts"].values():
        artifact["manifest_sha256"] = artifact["manifest_sha256"].upper()
    catalog.write_text(json.dumps(payload))
    latent = TensorShardArtifactReader(tmp_path).get("vae_latent.current", 0)
    torch.testing.assert_close(latent["latent"], torch.arange(4, dtype=torch.float32).reshape(1, 2, 2))


@pytest.fixture
def raw_sample():
    return {"action": torch.zeros(32, 80), "observation.state": torch.zeros(80)}


def test_transform_checks_community_cache_dataset_fingerprint(tmp_path, raw_sample):
    _make_cache(tmp_path)
    model = InternW0DeltaConfig(action_vlm_context_width=4)
    sample = {**raw_sample, "index": 1}
    config = InternW0DataConfig(
        vlm_cache_dir=str(tmp_path),
        cache_dataset_fingerprint="test-dataset-order",
        require_text_embedding_cache=False,
    )
    assert InternW0KeyMappingTransform(model, config)(sample)["vlm_context_cache"].shape == (1, 4)

    wrong_order = InternW0DataConfig(
        vlm_cache_dir=str(tmp_path),
        cache_dataset_fingerprint="different-order",
        require_text_embedding_cache=False,
    )
    with pytest.raises(ValueError, match="dataset fingerprint mismatch"):
        InternW0KeyMappingTransform(model, wrong_order)(sample)


def test_file_cache_keeps_int64_sample_index(tmp_path, raw_sample):
    for index, marker in ((16777216, 16.0), (16777217, 17.0)):
        torch.save(
            {"context": torch.full((2, 4), marker), "mask": torch.ones(2, dtype=torch.bool)},
            tmp_path / f"sample_{index}.pt",
        )
    config = InternW0DataConfig(vlm_cache_dir=str(tmp_path), require_text_embedding_cache=False)
    transform = InternW0KeyMappingTransform(InternW0DeltaConfig(action_vlm_context_width=4), config)
    output = transform({**raw_sample, "index": torch.tensor(16777217, dtype=torch.int64)})
    assert output["vlm_context_cache"][0, 0].item() == 17.0


@pytest.mark.parametrize("index", [None, -1, 1.0, True, torch.tensor([1, 2])])
def test_file_cache_rejects_missing_or_invalid_index(tmp_path, raw_sample, index):
    config = InternW0DataConfig(vlm_cache_dir=str(tmp_path), require_text_embedding_cache=False)
    transform = InternW0KeyMappingTransform(InternW0DeltaConfig(action_vlm_context_width=4), config)
    with pytest.raises(ValueError, match="non-negative integer index"):
        transform({**raw_sample, "index": index})


@pytest.mark.parametrize("configured", [False, True])
def test_required_t5_cache_rejects_missing_context(tmp_path, raw_sample, configured):
    model = InternW0DeltaConfig(tokenizer_max_len=4)
    config = InternW0DataConfig(text_embedding_cache_dir=str(tmp_path) if configured else None)
    transform = InternW0KeyMappingTransform(model, config)
    with pytest.raises(FileNotFoundError, match="text_embedding_cache_dir|Missing InternW0 text cache"):
        transform(raw_sample)
    supplied = {**raw_sample, "context": torch.ones(4, 4096), "context_mask": torch.ones(4, dtype=torch.bool)}
    assert transform(supplied)["context_mask"].all()


def test_required_vlm_cache_rejects_misses_before_online_fallback(raw_sample):
    model = InternW0DeltaConfig(action_vlm_context_width=4)
    config = InternW0DataConfig(require_text_embedding_cache=False, require_vlm_cache=True)
    transform = InternW0KeyMappingTransform(model, config, defer_vlm_online_encoding=True)
    sample = {**raw_sample, "vlm_current_images": torch.zeros(2, 3, 4, 4)}
    with pytest.raises(FileNotFoundError, match="requires a complete VLM cache"):
        transform(sample)


def test_optional_vae_cache_uses_rgb_for_partial_or_mixed_hits(tmp_path, raw_sample):
    model = InternW0DeltaConfig()
    data = InternW0DataConfig(
        vae_cache_dir=str(tmp_path),
        require_text_embedding_cache=False,
        use_image_transform=False,
    )
    transform = InternW0KeyMappingTransform(model, data)
    raw = {**raw_sample, "observation.images.image": torch.zeros(11, 3, 384, 256, dtype=torch.uint8)}
    full = {key: torch.ones(1) for key in VAE_LATENT_KEYS}
    torch.save({"video_latents": full["video_latents"]}, tmp_path / "sample_0.pt")
    torch.save(full, tmp_path / "sample_1.pt")
    partial = transform({**raw, "index": 0})
    cached = transform({**raw, "index": 1})
    assert set(VAE_LATENT_KEYS).isdisjoint(partial)

    collate = InternW0DeltaPreprocessor(model, data)
    batch = collate([cached, partial]).to_sample()
    assert set(RAW_VIDEO_KEYS).issubset(batch)
    assert set(VAE_LATENT_KEYS).isdisjoint(batch)
    assert set(VAE_LATENT_KEYS).issubset(collate([cached, cached]).to_sample())
    latent_only = {key: value for key, value in cached.items() if key not in RAW_VIDEO_KEYS}
    assert set(RAW_VIDEO_KEYS).isdisjoint(collate([cached, latent_only]).to_sample())
    with pytest.raises(ValueError, match="complete RGB inputs"):
        collate([latent_only, partial])

    required = InternW0DataConfig(
        vae_cache_dir=str(tmp_path),
        require_vae_cache=True,
        require_text_embedding_cache=False,
        use_image_transform=False,
    )
    with pytest.raises(KeyError, match="VAE cache missing fields"):
        InternW0KeyMappingTransform(model, required)({**raw, "index": 0})


def test_collator_uses_sorted_pool_columns_for_mixed_action_policies():
    cfg = OmegaConf.to_object(
        OmegaConf.merge(
            OmegaConf.structured(InternW0DataConfig),
            OmegaConf.from_dotlist(["action_loss_pool_families=[robot_z,robot_a]"]),
        )
    )
    assert cfg.action_loss_pool_order == ("robot_a", "robot_z")
    collate = InternW0DeltaPreprocessor(None, cfg)
    weighted = {
        "sampling_family": "robot_z",
        "action_loss_weighted_valid_cells": True,
        "action_dim_loss_weight": torch.tensor([2.0, 3.0]),
        "action_loss_weight": 2.5,
    }
    explicit = {
        "sampling_family": "robot_a",
        "action_loss_weighted_valid_cells_pool": torch.tensor([True, False]),
    }
    batch = collate([weighted, {}, explicit])
    assert batch.action_loss_weighted_valid_cells_pool.tolist() == [[False, True], [False, False], [True, False]]
    assert batch.action_loss_weighted_valid_cells.tolist() == [True, False, True]
    assert batch.action_loss_weight.tolist() == [2.5, 1.0, 1.0]
    assert batch.action_dim_loss_weight.tolist() == [[2.0, 3.0], [1.0, 1.0], [1.0, 1.0]]

    assert batch.action_loss_pool_count == 2
    # A batch without pooled rows still reports every configured column.
    assert collate([{}]).action_loss_weighted_valid_cells_pool.tolist() == [[False, False]]
    assert collate([{}]).action_loss_pool_count == 2
    with pytest.raises(ValueError, match="must have 2 columns"):
        collate([{"action_loss_weighted_valid_cells_pool": torch.tensor([True])}])

    default = InternW0DeltaPreprocessor(None, InternW0DataConfig())
    assert default([weighted, {}]).action_loss_weighted_valid_cells_pool.tolist() == [[True], [False]]
    assert default([{}]).action_loss_weighted_valid_cells_pool is None
    assert default([{}]).action_loss_pool_count == 1
    for weight in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="action_loss_weight must be finite and positive"):
            default([{"action_loss_weight": weight}])


def test_reader_rejects_invalid_ragged_offsets(tmp_path: Path) -> None:
    _write_artifact(
        tmp_path,
        "vlm.current",
        {
            "context": torch.zeros(3, 4),
            "mask": torch.ones(3, dtype=torch.bool),
        },
        ragged_offsets={
            "context": torch.tensor([0, 2, 1], dtype=torch.int64),
            "mask": torch.tensor([0, 2, 3], dtype=torch.int64),
        },
    )
    _write_catalog(tmp_path, ("vlm.current",))

    with pytest.raises(ValueError, match="ragged offsets are invalid"):
        TensorShardArtifactReader(tmp_path).get("vlm.current", 0)


@pytest.mark.parametrize("failure,message", (("checksum", "manifest checksum mismatch"),
                                            ("build_id", "build_id mismatch"),
                                            ("completion", "manifest is incomplete")))
def test_reader_rejects_invalid_artifact_identity_and_completion(tmp_path, failure, message):
    _make_cache(tmp_path)
    manifest = tmp_path / "artifacts/vae_latent.current/builds/build-a/manifest.json"
    options = {}
    if failure == "checksum":
        manifest.write_text(manifest.read_text() + " ")
    elif failure == "build_id":
        options["expected_build_ids"] = {"vae_latent.current": "other-build"}
    else:
        payload = json.loads(manifest.read_text())
        payload["complete"] = "false"
        manifest.write_text(json.dumps(payload))
        _write_catalog(tmp_path, ("vae_latent.current", "vlm.current"))
    with pytest.raises(ValueError, match=message):
        TensorShardArtifactReader(tmp_path, **options).get("vae_latent.current", 0)


@pytest.mark.parametrize("payload", [
    {"context": torch.ones(2)}, {"mask": torch.ones(2)}, {}, {"typo": torch.ones(2)}, torch.ones(2),
    {"context": None, "mask": None},
])
def test_invalid_vlm_sample_file_is_not_a_cache_miss(tmp_path, payload):
    reader = InternW0FeatureCache(InternW0DataConfig(vlm_cache_dir=str(tmp_path), require_vlm_cache=False))
    assert reader.resolve_vlm({"index": 1}) == (None, None)
    torch.save(payload, tmp_path / "1.pt")
    with pytest.raises(ValueError, match=r"VLM.*1.*context.*mask"):
        reader.resolve_vlm({"index": 1})


def test_text_cache_prefers_the_configured_tag_and_falls_back_to_the_encoder_id(tmp_path, monkeypatch):
    from loongforge.embodied.data.datasets.transforms.utils.wan_text_cache import cache_path

    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = InternW0DataConfig(text_embedding_cache_dir="~", text_embedding_cache_tag="custom")
    reader = InternW0FeatureCache(cfg)
    prompt = "pick up the block"
    mask = torch.ones(2, dtype=torch.bool)
    old = torch.ones(2, 3)
    new = torch.full_like(old, 2.0)
    torch.save({"context": old, "mask": mask}, cache_path(tmp_path, prompt, 2, "wan22ti2v5b"))
    params = dict(length=2, width=3, encoder_id="wan22ti2v5b")
    assert torch.equal(reader.load_text(prompt, **params)[0], old)
    torch.save({"context": new, "mask": mask}, cache_path(tmp_path, prompt, 2, cfg.text_embedding_cache_tag))
    assert torch.equal(reader.load_text(prompt, **params)[0], new)


def test_community_t5_cache_clears_padding_and_exposes_all_slots(tmp_path, raw_sample):
    cfg = InternW0DeltaConfig(tokenizer_max_len=4)
    data_cfg = InternW0DataConfig(text_embedding_cache_dir=str(tmp_path), text_cache_attend_zero_padding=True)
    transform = InternW0KeyMappingTransform(cfg, data_cfg)
    text = transform._prompt({"task": "pick up the block"})
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    context = torch.ones(4, transform.text_width)
    torch.save({"context": context, "mask": torch.tensor([True, True, False, False])}, tmp_path / f"{digest}.pt")
    output = transform({**raw_sample, "task": "pick up the block"})
    actual, mask = output["context"], output["context_mask"]
    assert mask.tolist() == [True, True, True, True]
    assert torch.equal(actual[:2], context[:2]) and actual[2:].count_nonzero() == 0
