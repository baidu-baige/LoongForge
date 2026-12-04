# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Client of the SAM3 segmentation service (``services/sam3_server.py``)."""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import List

import numpy as np

DEFAULT_ENDPOINT = "http://127.0.0.1:8791"


class SegmenterUnavailable(RuntimeError):
    """The segmentation service did not answer: an infrastructure failure, not a task failure."""


@dataclass
class Instance:
    """One segmented object in an image."""

    score: float
    box: List[float]  # [x0, y0, x1, y1] in pixels (x = column, y = row)
    mask: np.ndarray  # (H, W) bool


class SegmenterClient:
    """Text-prompted instance segmentation over HTTP; proxies are bypassed (the service is local)."""

    def __init__(self, endpoint: str | None = None, timeout_s: float = 60.0) -> None:
        self.endpoint = (endpoint or os.environ.get("LOONGFORGE_SAM3_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")
        self.timeout_s = timeout_s
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def healthy(self) -> bool:
        """Whether the service answers."""
        try:
            with self._opener.open(self.endpoint + "/health", timeout=5.0) as response:
                return bool(json.loads(response.read()).get("ok"))
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def segment(self, rgb: np.ndarray, prompt: str, threshold: float = 0.3, max_instances: int = 8) -> List[Instance]:
        """Instances of ``prompt`` in ``rgb`` scoring above ``threshold``, best first."""
        from PIL import Image

        buffer = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(rgb)).save(buffer, format="PNG")
        body = json.dumps(
            {
                "image": base64.b64encode(buffer.getvalue()).decode(),
                "prompt": prompt,
                "threshold": threshold,
                "max_instances": max_instances,
            }
        ).encode()
        request = urllib.request.Request(
            self.endpoint + "/segment", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with self._opener.open(request, timeout=self.timeout_s) as response:
                payload = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            raise SegmenterUnavailable(f"segmentation service error {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise SegmenterUnavailable(f"segmentation service unreachable at {self.endpoint}: {exc}") from exc
        instances = []
        for item in payload.get("instances", []):
            mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(item["mask"]))).convert("L")) > 127
            instances.append(Instance(float(item["score"]), [float(v) for v in item["box"]], mask))
        return instances
