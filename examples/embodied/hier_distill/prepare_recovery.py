# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Add progress-gated takeover candidates to an existing executed-only Tracer v2 export."""

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


def _progress(t):
    if t["result"].get("task_success") is True or t["result"].get("outcome") == "success":
        return True
    a, b = t.get("score_before"), t.get("score_after")
    return a is not None and b is not None and math.isfinite(a) and math.isfinite(b) and b > a


def candidates(trace, steps, report, horizon=10):
    """Use evidence local to the takeover, never the success of a distant turn."""
    links = iter(report["handoffs"])
    active = []
    end = 0
    for i, turn in enumerate(trace):
        a, b = turn["sys1_span"]
        if not end == a <= b <= len(steps):
            raise ValueError(f"Bad interval at turn {i}")
        end = b
        for j in range(a, b):
            s = steps[j]
            if (s["source"], s["step_idx"], s["turn_idx"]) != (turn["tool"], j, turn["turn_idx"]):
                raise ValueError(f"Misaligned action at {j}")
        link = None
        if turn["tool"] == "vla_act":
            link = next(links, None)
            if not link or link["turn_idx"] != turn["turn_idx"] or link["step_span"] != [a, b]:
                raise ValueError(f"Export and source differ at {i}")
        # A read-only locate call does not break a contiguous action interval.
        if a != b or turn["tool"] != "locate":
            active.append((i, turn, a, b, link))
    if end != len(steps) or next(links, None) is not None:
        raise ValueError("Incomplete episode alignment")

    audit = Counter()
    events = []
    for pos, (_, before, a, b, _) in enumerate(active):
        if before["tool"] != "vla_act" or b <= a:
            continue
        j = pos + 1
        while j < len(active) and active[j][1]["tool"] == "move_eef":
            j += 1
        moves = active[pos + 1:j]
        if not moves:
            continue
        if before["result"].get("outcome") not in {"chunk_budget", "contact_stall"}:
            audit["unsupported_predecessor"] += 1
            continue
        if any(x[1]["result"].get("outcome") not in {"reached", "success"} or x[2] == x[3] or
               x[1]["result"].get("executed_steps", x[3]-x[2]) != x[3]-x[2] for x in moves):
            audit["incomplete_move"] += 1
            continue
        if any(t.get("score_before") is not None and t.get("score_after") is not None
               and t["score_after"] < t["score_before"] for _, t, *_ in moves):
            audit["score_regression"] += 1
            continue
        stop = moves[-1][3]
        prompt = steps[b - 1].get("instruction")
        if not isinstance(prompt, str) or not prompt.strip():
            audit["missing_prior_intent"] += 1
            continue
        handoff = None
        if j < len(active) and active[j][1]["tool"] == "vla_act":
            _, after, c, d, link = active[j]
            if (d > c and c == stop and steps[c].get("instruction") == prompt and _progress(after)
                    and after["result"].get("outcome") in ("chunk_budget", "env_done", "success")):
                # Only the immediate first RPC, never a later RPC after an incomplete one.
                if (d-c >= horizon and all(s["rpc_chunk_id"] == 0 and s.get("instruction") == prompt
                                           for s in steps[c:c+horizon])
                        and (d-c == horizon or steps[c+horizon]["rpc_chunk_id"] != 0)):
                    handoff = link["replay_span"][0]
        if not _progress(moves[-1][1]) and handoff is None:
            audit["no_local_evidence"] += 1
            continue
        # Anchor at the end to retain the final corrective command. No window
        # crosses an intent change, an invalid motion or the boundary into VLA.
        anchors = list(range(stop - horizon, b - 1, -horizon))[::-1]
        audit["short_prefix_steps"] += (stop-b) % horizon
        if not anchors and handoff is None:
            audit["short_only"] += 1
            continue
        events.append(dict(decision=active[pos][0], move_decisions=[x[0] for x in moves],
                           step_span=[b, stop], anchors=anchors, handoff=handoff, prompt=prompt,
                           evidence="move_progress" if _progress(moves[-1][1]) else "continuation_progress"))
    return events, dict(audit)


def read_source(src, report):
    manifest = json.loads((src / "sys1/manifest.json").read_text())
    if (manifest.get("fps") != 25 or report["action_encoding"] != "robodojo_abs_joint14"
            or report.get("target_kind") != "executed_only" or not report.get("success")):
        raise ValueError(f"Expected 25 Hz joint14: {src}")
    trace = [json.loads(x) for x in (src / "trace.jsonl").read_text().splitlines() if x.strip()]
    with gzip.open(src / "sys1" / manifest["steps_file"], "rt") as stream:
        steps = [json.loads(x) for x in stream]
    if len(steps) != manifest["num_steps"] or len(trace) != report.get("trace_rows", report["sys2_rows"]):
        raise ValueError(f"Source and export counts disagree: {src}")
    return trace, steps


def camera_frames(src, anchors, total_steps):
    """Return RGB observations at sorted control-step indices."""
    import cv2

    cols = {}
    wanted = set(anchors)
    for cam in ("head", "left_wrist", "right_wrist"):
        cap = cv2.VideoCapture(str(src / "sys1" / f"cam_{cam}.mp4"))
        images = []
        try:
            for step in range(total_steps):
                if not cap.grab():
                    raise ValueError(f"Missing {cam} frame {step}")
                if step in wanted:
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise ValueError(f"Undecodable {cam} frame {step}")
                    images.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if cap.grab() or len(images) != len(anchors):
                raise ValueError(f"Unexpected {cam} frame count")
        finally:
            cap.release()
        cols[cam + "_image"] = np.stack(images)
    return cols


def prepare_one(src, dest):
    report = json.loads((dest / "conversion_report.json").read_text())
    trace, steps = read_source(src, report)
    folder = dest / "loopengine_replay"
    meta = folder / "recovery.json"
    path = folder / "recovery.npz"
    if path.exists() or meta.exists():
        raise FileExistsError(f"Use a fresh export directory: {folder}")
    events, audit = candidates(trace, steps, report)
    with np.load(folder / "replay.npz", allow_pickle=False) as main:
        prompts = main["prompt"]
        executed = main["executed"]
        if (len(prompts) != len(report["anchors"])
                or not np.array_equal(main["state"], np.array([steps[a]["state_q14"]
                                                               for a in report["anchors"]], dtype=np.float32))
                or any(prompts[i] != steps[a]["instruction"] for i, a in enumerate(report["anchors"]))):
            raise ValueError(f"Replay and source disagree: {src}")
        for event in events:
            k = event["handoff"]
            if k is not None and (executed[k] != 10 or prompts[k] != event["prompt"]
                                  or report["anchors"][k] != event["step_span"][1]):
                raise ValueError("Invalid handoff anchor")
    anchors = [a for e in events for a in e["anchors"]]
    n = len(anchors)
    if n:
        cols = dict(executed=np.full(n, 10, np.int64), anchor=np.array(anchors, np.int64),
                    prompt=np.array([e["prompt"] for e in events for _ in e["anchors"]], dtype=np.str_),
                    actions=np.asarray([[s["action_q14"] for s in steps[a:a+10]] for a in anchors], np.float32),
                    state=np.asarray([steps[a]["state_q14"] for a in anchors], np.float32))
        if (cols["actions"].shape != (n, 10, 14) or cols["state"].shape != (n, 14)
                or not np.isfinite(cols["actions"]).all() or not np.isfinite(cols["state"]).all()
                or np.any((cols["actions"][:, :, [6, 13]] < 0) | (cols["actions"][:, :, [6, 13]] > 1))):
            raise ValueError(f"Invalid physical command in {src}")
        cols.update(camera_frames(src, anchors, len(steps)))
        with path.open("xb") as stream:
            np.savez_compressed(stream, **cols)
    stats = dict(recovery=n, handoff=sum(e["handoff"] is not None for e in events))
    with meta.open("x") as f:
        json.dump(dict(format="joint14-recovery-v1", events=events, audit=audit, **stats), f, indent=2)
    return stats, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    total = Counter()
    for record in json.loads(args.index.read_text()):
        if record.get("success") and "output" in record:
            counts, audit = prepare_one(Path(record["source"]), args.index.parent / record["output"])
            print(record["output"], counts, audit, flush=True)
            total.update(counts)
    print("Accepted across all splits:", dict(total))


if __name__ == "__main__":
    main()
