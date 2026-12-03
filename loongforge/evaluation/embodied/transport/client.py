# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Framework-agnostic WebSocket policy client."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional, Tuple

import websockets.sync.client

from loongforge.evaluation.embodied.protocol import PROTOCOL_VERSION
from . import msgpack_numpy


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
