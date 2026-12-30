# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Synchronize two policy workers sharing a fresh output directory, including across containers."""

import hashlib
import json
import math
import os
import time
from pathlib import Path


def add_run_args(parser):
    parser.add_argument("--plan", type=Path, help="Episode list from plan.py")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("joint", "standalone", "frozen"), default="joint")
    parser.add_argument("--limit", type=int, default=0, help="First N episodes (0 for all)")
    parser.add_argument("--sys1-weight", type=float, default=0.5)
    parser.add_argument("--sys2-weight", type=float, default=0.5)
    parser.add_argument("--timeout", type=float, default=1500, help="Maximum seconds per rendezvous")


def _publish(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def _append(path, row):
    with path.open("a") as stream:
        print(json.dumps(row, allow_nan=False), file=stream)


class EpisodeRun:
    """Check both inputs before either optimizer steps. Log a pair only after both workers record it."""

    def __init__(self, args, side):
        if side not in ("sys1", "sys2") or not args.plan:
            raise ValueError("Expected sys1 or sys2 and --plan")
        if args.limit < 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("Invalid limit or timeout")
        self.side = side
        self.peer = "sys1" if side == "sys2" else "sys2"
        self.mode = args.mode
        self.root = args.output_dir
        self.out = self.root / side
        self.timeout = args.timeout
        self.weights = {"sys1": args.sys1_weight, "sys2": args.sys2_weight}
        if not all(math.isfinite(v) and v > 0 for v in self.weights.values()):
            raise ValueError("Use positive branch weights; use --mode frozen to disable updates")
        self.weight = self.weights[side] if self.mode != "standalone" else 1.0
        raw = args.plan.read_bytes()
        self.entries = json.loads(raw)
        if not isinstance(self.entries, list) or not self.entries:
            raise ValueError("Expected a nonempty episode list")
        if len({r["episode"] for r in self.entries}) != len(self.entries):
            raise ValueError("Duplicate episode ID")
        if args.limit:
            self.entries = self.entries[: args.limit]
        self.config = dict(
            plan=hashlib.sha256(raw).hexdigest(), mode=self.mode, episodes=len(self.entries), weights=self.weights
        )
        self.count = 0
        self.pending = None

    def __enter__(self):
        self.out.mkdir(parents=True, exist_ok=False)
        try:
            if (self.root / "ABORT").exists() or (self.root / "joint.jsonl").exists():
                raise FileExistsError("Use a fresh output directory")
            _publish(self.out / "run.json", self.config)
            if self.mode != "standalone" and self._wait("run.json") != self.config:
                raise ValueError("Workers have different plans, limits, modes or weights")
        except BaseException:
            (self.root / "ABORT").touch()
            raise
        return self

    def _wait(self, name):
        path = self.root / self.peer / name
        deadline = time.monotonic() + self.timeout
        while True:
            if (self.root / "ABORT").exists():
                raise RuntimeError(f"{self.peer} aborted")
            if path.is_file():
                return json.loads(path.read_bytes())
            if time.monotonic() >= deadline:
                raise TimeoutError(path)
            time.sleep(0.05)

    def barrier(self, step, episode, loss, grad_norm, extra=None):
        if (
            self.pending is not None
            or step != self.count + 1
            or step > len(self.entries)
            or episode != self.entries[step - 1]["episode"]
        ):
            raise ValueError("Unexpected step or episode")
        loss, grad_norm = float(loss), float(grad_norm)
        if not math.isfinite(loss) or loss < 0 or not math.isfinite(grad_norm) or grad_norm < 0:
            raise ValueError("Invalid loss or gradient norm")
        if self.mode == "frozen" and grad_norm != 0:
            raise ValueError("Frozen worker returned a gradient")
        self.pending = dict(step=step, episode=episode, loss=loss, grad_norm=grad_norm, extra=extra)
        if self.mode != "standalone":
            name = f"{step}.ready"
            _publish(self.out / name, self.pending)
            peer = self._wait(name)
            if (peer["step"], peer["episode"]) != (step, episode):
                raise ValueError("Mismatched episode order")
            self.losses = {self.side: loss, self.peer: peer["loss"]}

    def record(self, step, episode, loss, **kwargs):
        if not self.pending or (step, episode, float(loss)) != tuple(
            self.pending[k] for k in ("step", "episode", "loss")
        ):
            raise ValueError("Missing or mismatched pre-update loss")
        _append(self.out / "metrics.jsonl", {**self.pending, **kwargs})
        if self.mode != "standalone":
            name = f"{step}.done"
            _publish(self.out / name, episode)
            if self._wait(name) != episode:
                raise ValueError("Mismatched completed episode")
            if self.side == "sys2":
                _append(
                    self.root / "joint.jsonl",
                    dict(
                        step=step,
                        episode=episode,
                        sys1_loss=self.losses["sys1"],
                        sys2_loss=self.losses["sys2"],
                        joint_loss=sum(self.losses[s] * self.weights[s] for s in self.weights),
                    ),
                )
        self.count = step
        self.pending = None

    def __exit__(self, kind, *unused):
        if kind is not None or self.count != len(self.entries):
            (self.root / "ABORT").touch()
            if kind is None:
                raise RuntimeError("Incomplete episode run")
        else:
            _publish(
                self.out / "complete.json",
                dict(episodes=self.config["episodes"], updates=0 if self.mode == "frozen" else self.count),
            )
