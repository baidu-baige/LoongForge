# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Framework-agnostic WebSocket policy client."""

from __future__ import annotations

import atexit
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import websockets.sync.client

from loongforge.evaluation.embodied.protocol import PROTOCOL_VERSION
from . import msgpack_numpy
from .timing import summarize

INFERENCE_TYPES = ("infer", "predict_action")


class ClientLatency:
    """Collect per-request round-trip times and export the raw samples.

    The policy server records *service* time, which is only attributable to one
    calibration point while the server is owned by that point. A resident server
    is shared, so its cumulative summary cannot be split per point. The client
    side has no such problem: every unit is a short-lived process, so it can
    keep the raw samples and let the caller compute exact percentiles.

    Samples are written every ``flush_every`` requests (and at exit) because a
    unit killed for blowing its budget never runs the ``finally`` path. The file
    holds every sample so far, so the writes are batched: flushing per request
    would make a long unit O(n^2) I/O.
    """

    def __init__(self, enabled: bool, path: str, flush_every: int = 1) -> None:
        """Run __init__."""
        self.enabled = enabled
        self.path = path
        self.flush_every = max(1, int(flush_every or 1))
        self._samples: List[float] = []
        self._since_flush = 0
        if self.enabled and self.path:
            atexit.register(self.flush)

    @classmethod
    def from_env(cls) -> "ClientLatency":
        """Build a recorder from the ``LOONGFORGE_EVAL_TIMING*`` variables."""
        enabled = os.environ.get("LOONGFORGE_EVAL_TIMING", "").strip().lower() in {"1", "true", "yes", "on"}
        return cls(
            enabled=enabled,
            path=os.environ.get("LOONGFORGE_EVAL_TIMING_PATH", ""),
            flush_every=int(os.environ.get("LOONGFORGE_EVAL_TIMING_FLUSH_EVERY", "1") or 1),
        )

    def record(self, ms: float) -> None:
        """Append one round-trip sample; no-op when disabled."""
        if not self.enabled:
            return
        self._samples.append(float(ms))
        self._since_flush += 1
        if self._since_flush >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        """Atomically write the raw samples (no-op if unset)."""
        if not self.enabled or not self.path:
            return
        out = Path(self.path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"samples": self._samples}), encoding="utf-8")
        os.replace(tmp, out)
        self._since_flush = 0


def merge_client_samples(paths: List[Path]) -> Dict[str, Any]:
    """Merge per-unit sample files into one distribution (empty when none)."""
    samples: List[float] = []
    for path in paths:
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        samples.extend(float(value) for value in (data.get("samples") or []))
    return summarize(samples)


class PolicyClient:
    """Provide PolicyClient behavior."""

    def __init__(self, host: str = "127.0.0.1", port: int = 10093, timeout: float = 300) -> None:
        """Run __init__."""
        self._uri = f"ws://{host}:{port}"
        self._packer = msgpack_numpy.Packer()
        self._ws, self._server_metadata = self._wait_for_server(timeout=timeout)
        # Monotonic per-request identity. Every message on the wire carries a
        # unique id so a reply can be matched to the request that awaited it;
        # without this, an abandoned request (policy-call timeout) leaves its
        # late reply queued on the connection and the next call reads it as if
        # it were its own.
        self._request_seq = 0
        self._latency = ClientLatency.from_env()

    @property
    def metadata(self) -> Dict[str, Any]:
        """Run metadata."""
        return self._server_metadata

    def _wait_for_server(self, timeout: float) -> Tuple[websockets.sync.client.ClientConnection, Dict[str, Any]]:
        """Run _wait_for_server."""
        for key in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
            os.environ.pop(key, None)

        start_time = time.time()
        while True:
            remaining = timeout - (time.time() - start_time)
            if remaining <= 0:
                raise TimeoutError(f"Failed to connect to server within {timeout} seconds")
            try:
                conn = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    open_timeout=min(30.0, remaining),
                )
            except (ConnectionRefusedError, TimeoutError, OSError):
                # A server that is still loading (or briefly saturated by other
                # clients) refuses or stalls the upgrade; retry within the budget.
                time.sleep(min(1.0, max(0.0, remaining)))
                continue
            try:
                # A stopped-but-listening server still accepts the TCP connect, so
                # this read must be bounded too -- otherwise a hung server blocks the
                # watchdog forever waiting for metadata that will never arrive.
                metadata = msgpack_numpy.unpackb(conn.recv(timeout=remaining))
            except TimeoutError:
                conn.close()
                time.sleep(min(1.0, max(0.0, remaining)))
                continue
            if metadata.get("protocol_version") != PROTOCOL_VERSION:
                conn.close()
                raise RuntimeError(
                    f"protocol_version mismatch: {metadata.get('protocol_version')} != {PROTOCOL_VERSION}"
                )
            return conn, metadata

    def close(self) -> None:
        """Run close."""
        self._ws.close()

    def request(
        self,
        message_type: str,
        payload: Optional[Dict[str, Any]] = None,
        request_id: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Send a request and read the reply. ``timeout`` bounds the wait for the reply."""
        if request_id is None:
            self._request_seq += 1
            request_id = str(self._request_seq)
        message = {
            "type": message_type,
            "request_id": request_id,
            "protocol_version": PROTOCOL_VERSION,
            "payload": payload or {},
        }
        self._ws.send(self._packer.pack(message))
        started = time.perf_counter()
        try:
            response = self._ws.recv() if timeout is None else self._ws.recv(timeout=timeout)
        except TimeoutError:
            # The reply is still on its way (or the request was abandoned), so the
            # stream is now out of sync: the next recv() on this connection would
            # return *this* request's late reply. Drop the connection so a later
            # call fails fast (ConnectionClosed) and the caller rebuilds, instead
            # of silently accepting a reply that belongs to another request.
            try:
                self._ws.close()
            except Exception:
                pass
            raise
        finally:
            if message_type in INFERENCE_TYPES:
                # Round trip = queue wait + service + transport. The server is
                # serial, so this is roughly N x service time -- useful for
                # sizing ``timeouts.policy_call_ms``, not for the busy fraction.
                self._latency.record((time.perf_counter() - started) * 1000.0)
        if isinstance(response, str):
            raise RuntimeError(response)
        result = msgpack_numpy.unpackb(response)
        if result.get("request_id") != request_id:
            raise RuntimeError(
                f"request_id mismatch: sent {request_id!r}, got {result.get('request_id')!r}"
            )
        return result

    def ping(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Round-trip a ``ping``. ``timeout`` bounds the wait for the pong."""
        return self.request("ping", timeout=timeout)

    def reset(self, episode_id: str) -> Dict[str, Any]:
        """Run reset."""
        return self.request("reset", {"episode_id": episode_id})

    def predict_action(self, **payload: Any) -> Dict[str, Any]:
        """Run predict_action."""
        return self.request("infer", payload)
