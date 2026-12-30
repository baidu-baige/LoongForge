# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Index offline decision and execution supervision without changing the RPC horizon."""

import json
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TurnPlan:
    # Both sets of weights sum to one independently.
    decisions: tuple[float, ...]
    actions: tuple[tuple[tuple[int, ...], float], ...]
    kinds: tuple[str, ...] = ()


def read_credits(path):
    """Sparse JSON keyed by decisions.jsonl id. Omitted branch weights default to one."""
    if path is None:
        return {}
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("Expected an object keyed by decision id")
    for key, row in data.items():
        if not isinstance(row, dict) or not row or row.keys() - {"sys1", "sys2"}:
            raise ValueError(f"Expected sys1 and/or sys2 weights for {key}")
        if any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1 for x in row.values()):
            raise ValueError(f"Expected finite weights in [0, 1] for {key}")
    return data


def build_plan(decisions, replay_rows, indices, shard, credits):
    """Use *raw* replay indices, even if some turns contain only partial chunks."""
    report = json.loads((shard.parents[1] / "conversion_report.json").read_text())
    with np.load(shard, allow_pickle=False) as archive:
        executed = archive["executed"]
    raw_to_global = {}
    for i in indices:
        path, raw = replay_rows[i]
        if path != shard or raw in raw_to_global:
            raise ValueError(f"Duplicate or mismatched RPC reference in {shard}")
        raw_to_global[raw] = i

    links = report["handoffs"]
    if len(decisions) != report["sys2_rows"] or len(executed) != report["sys1_rows"]:
        raise ValueError(f"Decision or RPC count mismatch in {shard}")
    # Older exports use trace order. turn_idx can have a different origin from turn_index.
    pos = end = last_step = 0
    last_turn = None
    groups, weights = [], []
    for i, row in enumerate(decisions):
        if row["meta"]["turn_index"] != i:
            raise ValueError(f"Out-of-order decision {row['id']}")
        credit = credits.get(row["id"], {})
        weights.append(0.0 if row["meta"].get("skip_sys2") else credit.get("sys2", 1.0))
        calls = row["messages"][-1]["tool_calls"]
        delegations = sum(call["function"]["name"] == "vla_act" for call in calls)
        if not calls or delegations > 1:
            raise ValueError(f"Invalid delegation count for {row['id']}")
        if not delegations:
            if "sys1" in credit:
                raise ValueError(f"No action supervision for {row['id']}")
            continue
        if pos >= len(links):
            raise ValueError(f"Missing handoff for {row['id']}")
        link = links[pos]
        pos += 1
        a, b = link["replay_span"]
        start, stop = link["step_span"]
        if (link.get("decision_index", i) != i or (last_turn is not None and link["turn_idx"] <= last_turn)
                or not end == a <= b <= len(executed) or not last_step <= start <= stop
                or stop - start != int(executed[a:b].sum())):
            raise ValueError(f"Invalid handoff for {row['id']}")
        last_turn, end, last_step = link["turn_idx"], b, stop
        group = tuple(raw_to_global[j] for j in range(a, b) if j in raw_to_global)
        if not group and "sys1" in credit:
            raise ValueError(f"No complete RPC for {row['id']}")
        if group:
            groups.append((group, credit.get("sys1", 1.0)))
    if pos != len(links) or end != len(executed) or sum(len(g) for g, _ in groups) != len(indices):
        raise ValueError(f"Incomplete handoffs in {shard}")
    z2, z1 = sum(weights), sum(w for _, w in groups)
    if z2 <= 0 or z1 <= 0:
        raise ValueError(f"Each paired episode needs positive supervision on both branches: {shard}")
    return TurnPlan(tuple(w / z2 for w in weights), tuple((g, w / z1) for g, w in groups if w))
