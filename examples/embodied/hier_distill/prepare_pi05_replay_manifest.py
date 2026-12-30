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
    array = np.concatenate(values)
    lo, hi = np.quantile(array, [0.01, 0.99], axis=0)
    # Replay uses float32. A rarely moving joint can have identical 1% and 99%
    # quantiles even though some commands differ. Preserve constant columns.
    collapsed = lo.astype(np.float32) == hi.astype(np.float32)
    if np.any(collapsed):
        lo[collapsed] = array[:, collapsed].min(axis=0)
        hi[collapsed] = array[:, collapsed].max(axis=0)
    return {"q01": lo.tolist(), "q99": hi.tolist()}


def build_manifest(index, output, val_fraction, seed, with_recovery=False, val_index=None):
    if not 0 < val_fraction < 1:
        raise ValueError("--val-fraction must be between 0 and 1")
    index, output = index.resolve(), output.resolve()
    records = [(index, r) for r in json.loads(index.read_text())]
    if val_index is not None:
        val_index = val_index.resolve()
        if val_index == index:
            raise ValueError("Train and validation indices must differ")
        records.extend((val_index, r) for r in json.loads(val_index.read_text()))
    episodes, seen_paths, seen_sources = [], set(), set()
    skipped = 0
    held_out = set()
    for origin, record in records:
        if not record.get("success") or "output" not in record:
            skipped += 1
            continue
        episode = origin.parent / record["output"]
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
        label = record["output"]
        if origin == val_index:
            held_out.add(shard)
            label = "val/" + label
        episodes.append((shard, label, state[rows], actions[rows], len(executed)))

    if len(episodes) < 2:
        raise ValueError("Need at least two successful episodes with complete RPC chunks")
    episodes.sort(key=lambda ep: ep[1])
    n_val = min(len(episodes) - 1, max(1, round(len(episodes) * val_fraction)))
    val = set(random.Random(seed).sample(range(len(episodes)), n_val))
    if val_index is not None:
        val = {i for i, ep in enumerate(episodes) if ep[0] in held_out}
        if not val or len(val) == len(episodes):
            raise ValueError("Both input indices must have complete episodes")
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
        if with_recovery:
            meta = json.loads(shard.with_name("recovery.json").read_text())
            if meta["format"] != "joint14-recovery-v1":
                raise ValueError(f"Unsupported recovery file for {shard}")
            entries[-1].update(recovery=meta["recovery"], handoff=meta["handoff"])
            if split == "train" and meta["recovery"]:
                extra = shard.with_name("recovery.npz")
                with np.load(extra, allow_pickle=False) as archive:
                    rec_state, rec_action = read_joint_columns(archive, extra, meta["recovery"])
                    if len(complete_rows(archive["executed"], extra)) != meta["recovery"]:
                        raise ValueError(f"Recovery windows must be complete: {extra}")
                    train_states.append(rec_state)
                    train_actions.append(rec_action.reshape(-1, JOINT_DIM))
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
    if val_index is not None:
        manifest.update(split_seed=None, val_fraction=None, split_method="explicit_indices")
    if with_recovery:
        manifest["source_format"] = "joint14-recovery-v1"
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
    parser.add_argument("--with-recovery", action="store_true")
    parser.add_argument("--val-index", type=Path, help="Use a separate validation export instead of a random split")
    args = parser.parse_args()
    build_manifest(args.index, args.output, args.val_fraction, args.seed, args.with_recovery, args.val_index)
