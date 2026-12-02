# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Resolve and validate a native InternW0 pretraining source manifest."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile

import numpy as np
import yaml

from loongforge.embodied.data.datasets.internw0_delta.pretrain_dataset import load_pretrain_manifest, read_source_tasks
from loongforge.embodied.data.datasets.internw0_delta.pretrain_sampler import PretrainMixtureConfig
from loongforge.embodied.data.datasets.internw0_delta.transforms.pretrain_fields import CanonicalPretrainFields
from loongforge.embodied.data.datasets.internw0_delta.transforms.pretrain_projection import PretrainProjection


def _episode_lengths(source):
    root = Path(source.root)
    if source.version == "v3.0":
        import pyarrow.parquet as pq

        return [
            int(length)
            for path in sorted((root / "meta/episodes").rglob("*.parquet"))
            for length in pq.read_table(path, columns=["length"])["length"].to_pylist()
        ]
    return [
        int(json.loads(line)["length"])
        for line in (root / "meta/episodes.jsonl").read_text().splitlines()
        if line.strip()
    ]


def _pair(value):
    left, separator, right = value.partition("=")
    if not separator or not left or not right:
        raise ValueError(f"Expected KEY=VALUE, got {value!r}")
    return left, right


def _remap_path(path, mappings):
    value = Path(path)
    for old, new in mappings:
        if value.is_relative_to(old):
            return str(new / value.relative_to(old))
    return str(value)


def _validate_source(source, horizon, stats_config, post_normalize):
    if horizon % source.slow_motion_factor:
        raise ValueError(f"Action horizon must be divisible by the retiming factor for {source.name}")
    info = json.loads((Path(source.root) / "meta/info.json").read_text())
    required = set(source.camera_keys)
    if source.projection is None:
        required.update(
            ("derived.state80", "derived.action80", "derived.state_mask80", "derived.action_mask80", "derived.contract")
        )
    else:
        projection = PretrainProjection(source.projection, retimed=source.slow_motion_factor != 1)
        required.update(projection.columns)
        if projection.required_semantics:
            required.add(projection.required_semantics["key"])
    missing = required - info["features"].keys()
    if missing:
        raise ValueError(f"{source.name} is missing source features: {sorted(missing)}")
    CanonicalPretrainFields(source.normalization_stats, source.stats_group, stats_config, post_normalize)
    if not read_source_tasks(source.root, source.version):
        raise ValueError(f"{source.name} contains no task metadata")
    lengths = _episode_lengths(source)
    capacity = (
        sum(lengths)
        if source.allow_padding_at_end
        else sum(max(0, length - horizon // source.slow_motion_factor) for length in lengths)
    )
    if capacity <= 0:
        raise ValueError(f"{source.name} has no valid pretraining windows")
    return capacity


def _rebalance(sources, capacities, mixture, family_weights):
    weights = np.asarray([source.sampling_weight for source in sources], dtype=np.float64)
    families = np.asarray([source.sampling_family for source in sources])
    if set(family_weights) - set(families):
        raise ValueError(f"Unknown InternW0 sampling families: {sorted(set(family_weights) - set(families))}")
    for family in sorted(set(families)):
        mask = families == family
        total = family_weights.get(family, float(weights[mask].sum()))
        relative = capacities[mask].astype(np.float64) if family == mixture.anchor_family else weights[mask]
        if total <= 0 or relative.sum() <= 0:
            raise ValueError(f"InternW0 family {family} requires positive sampling weights")
        weights[mask] = total * relative / relative.sum()
    return [replace(source, sampling_weight=float(weight)) for source, weight in zip(sources, weights)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--output-manifest")
    parser.add_argument("--path-map", action="append", default=[], metavar="OLD=NEW")
    parser.add_argument("--action-horizon", type=int, default=32)
    parser.add_argument("--epoch-length", type=int)
    parser.add_argument("--rebalance", action="store_true")
    parser.add_argument("--family-weight", action="append", default=[], metavar="FAMILY=WEIGHT")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not args.check_only and not args.output_manifest:
        parser.error("--output-manifest is required unless --check-only is set")
    if args.action_horizon <= 0:
        parser.error("--action-horizon must be positive")
    manifest, sources = load_pretrain_manifest(args.input_manifest)
    mappings = [
        (Path(old).expanduser().resolve(), Path(new).expanduser().resolve()) for old, new in map(_pair, args.path_map)
    ]
    sources = [
        replace(
            source,
            **{
                key: _remap_path(getattr(source, key), mappings)
                for key in ("root", "normalization_stats", "text_embedding_cache_dir")
            },
        )
        for source in sources
    ]
    if len({source.name for source in sources}) != len(sources):
        raise ValueError("InternW0 source names must be unique")
    capacities = np.asarray(
        [
            _validate_source(
                source, args.action_horizon, manifest.get("stats", {}), manifest.get("post_normalize_transforms", {})
            )
            for source in sources
        ],
        dtype=np.int64,
    )
    if manifest.get("mixture") or args.rebalance or args.family_weight or args.epoch_length is not None:
        mixture = PretrainMixtureConfig(**manifest.get("mixture", {}))
        if args.epoch_length is not None:
            mixture = replace(mixture, epoch_length=args.epoch_length)
        if args.rebalance or args.family_weight:
            weights = {name: float(weight) for name, weight in map(_pair, args.family_weight)}
            sources = _rebalance(sources, capacities, mixture, weights)
        anchor = np.asarray([source.sampling_family == mixture.anchor_family for source in sources])
        weights = np.asarray([source.sampling_weight for source in sources])
        if not anchor.any() or not np.allclose(
            weights[anchor] / weights[anchor].sum(), capacities[anchor] / capacities[anchor].sum(), rtol=0, atol=1e-12
        ):
            raise ValueError("Anchor weights do not match valid-window capacity; use --rebalance")
        manifest["mixture"] = asdict(mixture)
    manifest["sources"] = [asdict(source) for source in sources]
    print(f"Validated {len(sources)} sources, {int(capacities.sum())} valid windows")
    if not args.check_only:
        output = Path(args.output_manifest).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(yaml.safe_dump(manifest, sort_keys=False))
        try:
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Native source manifest: {output}")


if __name__ == "__main__":
    main()
