# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Combine disjoint action sources; all targets remain physical, executed joint14 commands."""

import json
import math
from collections import defaultdict

import numpy as np

from examples.embodied.hier_distill.turn_loss import TurnPlan

SOURCES = ("normal", "recovery", "handoff")
DEFAULT_MIX = (0.7, 0.2, 0.1)


def mix_groups(buckets, mix):
    if len(mix) != 3 or any(not math.isfinite(w) or w < 0 for w in mix) or mix[0] <= 0:
        raise ValueError("Use three finite, nonnegative weights and a positive normal weight")
    groups, kinds = [], []
    masses = [sum(w for _, w in buckets.get(src, ())) for src in SOURCES]
    denom = sum(w for w, mass in zip(mix, masses) if mass > 0)
    if not math.isfinite(denom) or denom <= 0:
        raise ValueError("No positively weighted action group in this episode")
    for src, coef, mass in zip(SOURCES, mix, masses):
        if mass <= 0 or coef <= 0:
            continue
        for rows, weight in buckets[src]:
            if weight > 0:
                groups.append((rows, coef / denom * weight / mass))
                kinds.append(src)
    return tuple(groups), tuple(kinds)


def add_sources(plan, replay_rows, indices, shard, mix):
    """Append extra references once. Validation and ordinary replay use the original shards."""
    meta = json.loads(shard.with_name("recovery.json").read_text())
    if meta["format"] != "joint14-recovery-v1":
        raise ValueError(f"Wrong recovery format in {shard}")
    mapping = {replay_rows[i][1]: i for i in indices}
    anchors = [a for e in meta["events"] for a in e["anchors"]]
    handoff = [e["handoff"] for e in meta["events"] if e["handoff"] is not None]
    if (len(anchors) != meta["recovery"] or len(handoff) != meta["handoff"]
            or len(set(handoff)) != len(handoff) or not set(handoff).issubset(mapping)
            or any(b - a < 10 for a, b in zip(anchors, anchors[1:]))):
        raise ValueError(f"Missing or duplicated windows in {shard}")
    for event in meta["events"]:
        start, stop = event["step_span"]
        if start < 0 or stop <= start or event["anchors"] != list(range(stop - 10, start - 1, -10))[::-1]:
            raise ValueError(f"Invalid takeover span in {shard}")
    if handoff:
        report = json.loads((shard.parents[1] / "conversion_report.json").read_text())
        first = {row["replay_span"][0]: row["step_span"][0] for row in report["handoffs"]
                 if row["replay_span"][0] < row["replay_span"][1]}
        with np.load(shard, allow_pickle=False) as archive:
            prompts = archive["prompt"]
        for event in meta["events"]:
            i = event["handoff"]
            if i is not None and (first.get(i) != event["step_span"][1] or prompts[i] != event["prompt"]):
                raise ValueError(f"Invalid first RPC after takeover in {shard}")
    refs = {mapping[i] for i in handoff}
    buckets = defaultdict(list)
    for group, weight in plan.actions:
        remaining = tuple(i for i in group if i not in refs)
        if remaining:
            buckets["normal"].append((remaining, weight))
        for i in group:
            if i in refs:
                buckets["handoff"].append(((i,), weight))
    if anchors:
        extra = shard.with_name("recovery.npz")
        with np.load(extra, allow_pickle=False) as data:
            if (data["anchor"].tolist() != anchors or data["executed"].tolist() != [10] * len(anchors)
                    or data["prompt"].tolist() != [e["prompt"] for e in meta["events"] for _ in e["anchors"]]):
                raise ValueError(f"Unexpected recovery rows: {extra}")
        raw = 0
        for event in meta["events"]:
            size = len(event["anchors"])
            if size:
                start = len(replay_rows)
                replay_rows.extend((extra, i) for i in range(raw, raw + size))
                buckets["recovery"].append((tuple(range(start, start + size)), 1.0))
                raw += size
    try:
        actions, kinds = mix_groups(buckets, mix)
    except ValueError as exc:
        raise ValueError(f"{shard}: {exc} (normal, recovery, handoff weights: {mix})") from exc
    return TurnPlan(plan.decisions, actions, kinds)
