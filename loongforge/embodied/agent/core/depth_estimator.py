# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Client of the local monocular depth service (``services/depth_server.py``)."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import urllib.error
import urllib.request
import zlib
from typing import Optional

import numpy as np

DEFAULT_ENDPOINT = "http://127.0.0.1:8798"


class DepthEstimatorUnavailable(RuntimeError):
    """The monocular depth service did not answer: an infrastructure failure, not a task failure."""


def fov_x_from_intrinsic(intrinsic: np.ndarray, width: int) -> Optional[float]:
    """Compute horizontal field of view in degrees from camera intrinsic matrix ``K`` and image width."""
    arr = np.asarray(intrinsic, dtype=np.float64)
    if arr.shape != (3, 3) or width <= 0:
        return None
    fx = float(arr[0, 0])
    if not np.isfinite(fx) or fx <= 0.0:
        return None
    return float(math.degrees(2.0 * math.atan(float(width) / (2.0 * fx))))


def decode_depth(payload: dict) -> np.ndarray:
    """Decode zlib-compressed float depth bytes returned by ``services/depth_server.py``."""
    shape = payload.get("shape")
    if not isinstance(shape, list) or len(shape) != 2:
        raise ValueError(f"invalid depth shape in response: {shape!r}")
    dtype = np.dtype(payload.get("dtype") or "float32")
    raw = zlib.decompress(base64.b64decode(payload["depth_b64"]))
    arr = np.frombuffer(raw, dtype=dtype).reshape(int(shape[0]), int(shape[1]))
    return np.ascontiguousarray(arr, dtype=np.float32)


class DepthEstimatorClient:
    """Monocular metric depth estimation over HTTP; proxies are bypassed (the service is local)."""

    def __init__(self, endpoint: str | None = None, timeout_s: float = 60.0) -> None:
        self.endpoint = (endpoint or os.environ.get("LOONGFORGE_DEPTH_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")
        self.timeout_s = timeout_s
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def healthy(self) -> bool:
        """Whether the depth service answers."""
        try:
            with self._opener.open(self.endpoint + "/health", timeout=5.0) as response:
                return bool(json.loads(response.read()).get("ok"))
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def estimate(self, rgb: np.ndarray, fov_x: Optional[float] = None) -> np.ndarray:
        """Estimate metric depth ``(H, W)`` float32 in metres from an upright RGB array."""
        from PIL import Image

        buffer = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(rgb)).save(buffer, format="PNG")
        req_payload = {"image": base64.b64encode(buffer.getvalue()).decode()}
        if fov_x is not None and np.isfinite(fov_x):
            req_payload["fov_x"] = round(float(fov_x), 4)
        body = json.dumps(req_payload).encode()
        request = urllib.request.Request(
            self.endpoint + "/depth", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with self._opener.open(request, timeout=self.timeout_s) as response:
                payload = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            raise DepthEstimatorUnavailable(f"depth service error {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise DepthEstimatorUnavailable(f"depth service unreachable at {self.endpoint}: {exc}") from exc
        try:
            depth = decode_depth(payload)
        except Exception as exc:
            raise DepthEstimatorUnavailable(f"invalid depth payload from {self.endpoint}: {exc}") from exc
        if depth.shape != rgb.shape[:2]:
            raise DepthEstimatorUnavailable(
                f"depth shape {depth.shape} does not match rgb shape {rgb.shape[:2]}"
            )
        return depth
