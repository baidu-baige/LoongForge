# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Build the calibration report for the embodied eval N-sweep.

The calibration sweep runs one policy server against N sims for several N and
records, per N, the throughput and resource occupancy. This module turns that
sweep plus the server service-time distribution into the report that drives the
parallel-config decision (report.json / report.md / env.json).

Design notes:
- The **primary** saturation signal is the throughput curve plus ``slot_wait_frac``
  -- the share of a sim slot's time spent waiting for the server
  (``requests x mean service time / wall / N``, in 0..1). ``inflight_per_server``
  is the same quantity before dividing by N, i.e. the mean number of requests in
  flight per server; it can exceed 1 and is not a fraction (``server_busy_frac``
  remains as a deprecated alias). ``nvidia-smi`` GPU utilization is reported only
  as a side signal: it is the fraction of time during which a kernel was
  executing, not how many SMs were busy.
- Input format is decoupled from any particular sweep harness: ``--sweep`` is a
  JSON list of per-N records, ``--timing`` is the policy server's timing JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def build_report(
    sweep: List[Dict[str, Any]],
    service_time: Dict[str, Any],
    env: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Attach derived fields (server busy fraction) and assemble the report dict."""
    default_ms = float(service_time.get("mean") or 0.0)
    rows: List[Dict[str, Any]] = []
    for record in sweep:
        row = dict(record)
        requests = row.get("requests")
        wall = row.get("wall_sec") or 0.0
        # Prefer the row's own measured service time (each N has its own timing).
        mean_ms = float(row.get("service_mean_ms") or default_ms)
        # ``requests`` is summed across servers, so divide by the server count to
        # keep the busy fraction a per-server 0..1 quantity. The harness records
        # total workers and N, so servers = workers / N.
        n_servers = 1.0
        if row.get("workers") and row.get("N"):
            n_servers = max(1.0, int(row["workers"]) / int(row["N"]))
        row["inflight_per_server"] = (
            round(requests * mean_ms / 1000.0 / wall / n_servers, 3)
            if requests and wall
            else None
        )
        # Deprecated alias: the value is a concurrency, not a fraction. Kept so
        # existing readers keep working for one release.
        row["server_busy_frac"] = row["inflight_per_server"]
        # What the N decision actually needs: the share of a sim slot's time
        # spent waiting for the server. A serial server gives RTT ~= N x service,
        # so dividing the in-flight count by N lands in 0..1.
        n_sims = row.get("N")
        row["slot_wait_frac"] = (
            round(row["inflight_per_server"] / float(n_sims), 3)
            if row["inflight_per_server"] is not None and n_sims
            else None
        )
        rows.append(row)
    return {
        "kind": "m0_calibration",
        "service_time_ms": service_time,
        "sweep": rows,
        "env": env or {},
    }


def _ms(value: Any, digits: int = 0) -> str:
    """Render a millisecond figure, or ``n/a`` when it was not measured."""
    return f"{float(value):.{digits}f}" if isinstance(value, (int, float)) else "n/a"


def _peak_str(peak: Any) -> str:
    """Render the GPU peak, which is per-card or grouped by what runs on it."""
    if isinstance(peak, (int, float)):
        return f"{peak:.0f}"
    if isinstance(peak, dict):
        groups = []
        for name, value in peak.items():
            if isinstance(value, dict):
                # ``placement: separate`` nests one map per group of cards.
                worst = max((float(v) for v in value.values()), default=0.0)
                groups.append(f"{name} {worst:.0f}")
            else:
                groups.append(f"{name} {float(value):.0f}")
        return "/".join(groups) if groups else "n/a"
    return "n/a"


def _row_line(row: Dict[str, Any]) -> str:
    inflight = row.get("inflight_per_server")
    inflight_str = f"{inflight:.2f}" if isinstance(inflight, (int, float)) else "n/a"
    slot_wait = row.get("slot_wait_frac")
    slot_str = f"{slot_wait:.0%}" if isinstance(slot_wait, (int, float)) else "n/a"
    peak_str = _peak_str(row.get("gpu_peak_mb"))
    return (
        f"| {row.get('N')} | {row.get('wall_sec')} | {row.get('throughput_ep_per_min')} | "
        f"{peak_str} | {inflight_str} | {slot_str} | {_ms(row.get('service_mean_ms'), 1)} | "
        f"{_ms(row.get('client_rtt_p95_ms'), 1)} |"
    )


def render_markdown(report: Dict[str, Any]) -> str:
    """Render the report as a human/agent-readable markdown summary."""
    st = report.get("service_time_ms", {})
    lines = [
        "# Calibration report (M0 N-sweep)",
        "",
        f"- server service time: `mean={_ms(st.get('mean'), 1)}ms max={_ms(st.get('max'))}ms`",
        "- server p50/p95/p99: `n/a` -- a resident service accumulates one summary across "
        "every sweep point, so only count and mean can be attributed to a point",
        "",
        "| N | wall(s) | throughput(ep/min) | gpu peak (MB) | inflight/server | slot wait frac | "
        "service mean (ms) | client rtt p95 (ms) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines += [_row_line(r) for r in report.get("sweep", [])]
    lines += [
        "",
        "## How to read",
        "",
        "- Primary signal: **throughput plateau** + **server busy fraction**.",
        "- Do NOT use `nvidia-smi utilization.gpu` as saturation: it is the fraction of time "
        "a kernel was executing, not SM occupancy.",
        "- The binding resource is whichever approaches 100% first as N grows.",
        "- Size `timeouts.policy_call_ms` from the **client rtt p95**: a serial server makes "
        "the round trip roughly N x service time, so the service mean must not be "
        "substituted there.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run main."""
    parser = argparse.ArgumentParser(description="Build the M0 calibration report.")
    parser.add_argument("--sweep", required=True, help="JSON list of per-N sweep records")
    parser.add_argument("--timing", required=True, help="policy server timing JSON")
    parser.add_argument("--env", default="", help="optional env facts JSON")
    parser.add_argument("--out", required=True, help="output directory")
    args = parser.parse_args()

    sweep = json.loads(Path(args.sweep).read_text())
    service_time = json.loads(Path(args.timing).read_text())
    env = json.loads(Path(args.env).read_text()) if args.env else {}

    report = build_report(sweep, service_time, env)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "report.md").write_text(render_markdown(report), encoding="utf-8")
    (out / "env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    print(render_markdown(report))


if __name__ == "__main__":
    main()
