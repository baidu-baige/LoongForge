# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Assign exported RoboDojo episodes to train/val and fit train-only joint quantiles."""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np

from loongforge.embodied.data.datasets.robodojo_replay import (
    JOINT_DIM,
    MANIFEST_FORMAT,
    complete_rows,
    read_joint_columns,
)


def quantiles(values):
    lo, hi = np.quantile(np.concatenate(values), [0.01, 0.99], axis=0)
    return {"q01": lo.tolist(), "q99": hi.tolist()}


def build_manifest(index, output, val_fraction, seed):
    if not 0 < val_fraction < 1:
        raise ValueError("--val-fraction must be between 0 and 1")
    index, output = index.resolve(), output.resolve()
    records = json.loads(index.read_text())
    episodes, seen_paths, seen_sources = [], set(), set()
    skipped = 0
    for record in records:
        if not record.get("success") or "output" not in record:
            skipped += 1
            continue
        episode = index.parent / record["output"]
        shard = (episode / "loopengine_replay/replay.npz").resolve()
        source = Path(record["source"]).resolve()
        if shard in seen_paths or source in seen_sources:
            raise ValueError(f"Duplicate exported episode: {episode}")
        seen_paths.add(shard)
        seen_sources.add(source)
        report = json.loads((episode / "conversion_report.json").read_text())
        if report.get("action_encoding") != "robodojo_abs_joint14" or report.get("target_kind") != "executed_only":
            raise ValueError(f"Expected executed-only absolute joint14 export: {episode}")
        with np.load(shard, allow_pickle=False) as archive:
            executed = archive["executed"]
            rows = complete_rows(executed, shard)
            state, actions = read_joint_columns(archive, shard, len(executed))
        if len(rows) == 0:
            skipped += 1
            continue
        episodes.append((shard, record["output"], state[rows], actions[rows], len(executed)))

    if len(episodes) < 2:
        raise ValueError("Need at least two successful episodes with complete RPC chunks")
    episodes.sort(key=lambda ep: ep[1])
    n_val = min(len(episodes) - 1, max(1, round(len(episodes) * val_fraction)))
    val = set(random.Random(seed).sample(range(len(episodes)), n_val))
    entries, train_states, train_actions = [], [], []
    for i, (shard, episode_id, state, actions, n_total) in enumerate(episodes):
        split = "val" if i in val else "train"
        entries.append({
            "episode": episode_id,
            "path": os.path.relpath(shard, output.parent),
            "split": split,
            "complete_chunks": len(state),
            "partial_chunks": n_total - len(state),
        })
        if split == "train":
            train_states.append(state)
            train_actions.append(actions.reshape(-1, JOINT_DIM))

    manifest = {
        "format": MANIFEST_FORMAT,
        "split_seed": seed,
        "val_fraction": val_fraction,
        "episodes": entries,
        "stats": {"observation.state": quantiles(train_states), "action": quantiles(train_actions)},
    }
    with output.open("x") as file:
        json.dump(manifest, file, indent=2, allow_nan=False)
        file.write("\n")
    for split in ("train", "val"):
        selected = [entry for entry in entries if entry["split"] == split]
        print(f"{split}: {len(selected)} episodes, {sum(e['complete_chunks'] for e in selected)} complete chunks, "
              f"{sum(e['partial_chunks'] for e in selected)} partial chunks excluded")
    print(f"Manifest: {output}; skipped {skipped} failed/unavailable/no-complete-chunk episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path, help="index.json written by export_insert_tubes.py --batch")
    parser.add_argument("output", type=Path, help="New manifest JSON path; parent must already exist")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_manifest(args.index, args.output, args.val_fraction, args.seed)
