# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Build one paired, episode-ordered OpenPI/Qwen plan from a batch export."""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from examples.embodied.hier_distill.prepare_recovery import camera_frames, candidates, read_source


def normal_windows(replay, report, supervised, steps, rng, limit):
    """Choose five consecutive 10-step RPCs entirely within one successful delegation."""
    anchors = report["anchors"]
    windows = []
    with np.load(replay, allow_pickle=False) as data:
        executed, prompts = data["executed"].tolist(), data["prompt"].tolist()
        if len(anchors) != len(executed) or len(prompts) != len(anchors):
            raise ValueError(f"Misaligned replay: {replay}")
        for link in report["handoffs"]:
            lo, hi = link["replay_span"]
            turn = link["decision_index"]
            if not 0 <= lo <= hi <= len(anchors):
                raise ValueError(f"Invalid replay span: {link}")
            if turn not in supervised:
                continue
            for k in range(lo, hi - 4):
                start = anchors[k]
                if (
                    executed[k : k + 5] == [10] * 5
                    and len(set(prompts[k : k + 5])) == 1
                    and anchors[k : k + 5] == list(range(start, start + 50, 10))
                    and link["step_span"][0] <= start
                    and start + 50 <= link["step_span"][1]
                ):
                    windows.append((k, turn))
        selected = sorted(rng.sample(windows, min(limit, len(windows))))
        rows = []
        actions, states = data["actions"], data["state"]
        for k, turn in selected:
            start = anchors[k]
            raw = steps[start : start + 50]
            if (
                len(raw) != 50
                or any(s["source"] != "vla_act" or s["instruction"] != prompts[k] for s in raw)
                or not np.array_equal(actions[k : k + 5].reshape(50, 14), np.float32([s["action_q14"] for s in raw]))
                or not np.array_equal(states[k : k + 5], np.float32([s["state_q14"] for s in raw[::10]]))
            ):
                raise ValueError(f"Source and replay disagree at {replay} row {k}")
            rows.append(
                dict(k=k, start=start, n=50, chunks=5, path=str(replay), prompt=prompts[k], decision_index=turn)
            )
    return rows


def recovery_windows(src, path, trace, steps, events):
    """Re-anchor each accepted move. Short RPC tails are padded but keep their valid lengths."""
    rows, anchors, lengths, prompts = [], [], [], []
    for event in events:
        if event["evidence"] != "move_progress":
            continue
        for call in event["move_decisions"]:
            lo, hi = trace[call]["sys1_span"]
            for start in range(lo, hi, 50):
                n = min(50, hi - start)
                rows.append(
                    dict(
                        path=str(path),
                        k=len(anchors),
                        chunks=(n + 9) // 10,
                        n=n,
                        start=start,
                        prompt=event["prompt"],
                        call=call,
                        step_span=[lo, hi],
                    )
                )
                for anchor in range(start, start + n, 10):
                    anchors.append(anchor)
                    lengths.append(min(10, hi - anchor))
                    prompts.append(event["prompt"])
    if rows:
        if anchors != sorted(set(anchors)):
            raise ValueError("Overlapping or unordered recovery events")
        actions = np.float32(
            [[steps[a + min(j, n - 1)]["action_q14"] for j in range(10)] for a, n in zip(anchors, lengths)]
        )
        state = np.float32([steps[a]["state_q14"] for a in anchors])
        if (
            actions.shape != (len(anchors), 10, 14)
            or state.shape != (len(anchors), 14)
            or not np.isfinite(actions).all()
            or not np.isfinite(state).all()
        ):
            raise ValueError(f"Invalid recovery data: {src}")
        frames = camera_frames(src, anchors, len(steps))
        with path.open("xb") as stream:
            np.savez_compressed(
                stream, anchor=anchors, executed=lengths, actions=actions, state=state, prompt=prompts, **frames
            )
    return rows


def build(index, output, *, samples=3, sample_seed=2412, seed=42, recovery=True):
    if samples < 1:
        raise ValueError("Expected a positive number of samples")
    index, output = index.resolve(), output.resolve()
    output.mkdir(parents=True)
    rng = random.Random(sample_seed)
    entries, sources, ids = [], set(), set()
    for record in json.loads(index.read_text()):
        if not record.get("success") or "output" not in record:
            continue
        src = (index.parent / record["source"]).resolve()
        folder = (index.parent / record["output"]).resolve()
        report = json.loads((folder / "conversion_report.json").read_text())
        episode = report["episode_id"]
        if type(episode) is not int or episode in ids or src in sources:
            raise ValueError(f"Duplicate source or invalid episode ID: {src}, {episode}")
        ids.add(episode)
        sources.add(src)
        decisions = folder / "fast_rua/decisions.jsonl"
        turns = [json.loads(line) for line in decisions.read_text().splitlines() if line.strip()]
        if len(turns) != report["sys2_rows"] or any(t["messages"][-1]["role"] != "assistant" for t in turns):
            raise ValueError(f"Invalid decisions: {decisions}")
        supervised = [i for i, t in enumerate(turns) if not t["meta"].get("skip_sys2")]
        trace, steps = read_source(src, report)
        events, _ = candidates(trace, steps, report)
        replay = folder / "loopengine_replay/replay.npz"
        normal = normal_windows(replay, report, supervised, steps, rng, samples)
        if not normal:
            continue
        extra = recovery_windows(src, output / f"{episode}.npz", trace, steps, events) if recovery else []
        entries.append(
            dict(
                episode=episode,
                task=turns[0]["meta"]["task"],
                decisions=str(decisions),
                supervised=supervised,
                path=str(replay),
                normal=normal,
                recovery=extra,
            )
        )
    if not entries:
        raise ValueError("No paired episodes with complete 50-step windows")
    # Stage 2 batches normal windows across episodes. Stage 3 has a separate order.
    stage2 = entries.copy()
    rng.shuffle(stage2)
    for order, row in enumerate(row for e in stage2 for row in e["normal"]):
        row["stage2_order"] = order
    random.Random(seed).shuffle(entries)
    # Exercise both sources early without changing the relative order of the remaining episodes.
    first = next((i for i, e in enumerate(entries) if e["recovery"] and len(e["supervised"]) <= 14), 0)
    entries.insert(0, entries.pop(first))
    with (output / "plan.json").open("x") as stream:
        json.dump(entries, stream, ensure_ascii=False, allow_nan=False, indent=1)
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path, help="Batch export index.json, in sampling order")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--sample-seed", type=int, default=2412)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-recovery", action="store_true")
    args = parser.parse_args()
    plan = build(
        args.index,
        args.output_dir,
        samples=args.samples,
        sample_seed=args.sample_seed,
        seed=args.seed,
        recovery=not args.no_recovery,
    )
    print("episodes", len(plan), {k: sum(len(e[k]) for e in plan) for k in ("supervised", "normal", "recovery")})
