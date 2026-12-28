# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Monocular metric depth estimation as a small local HTTP service.

One model instance serves every episode process on the machine, so the
simulator environment does not need the depth model's dependencies and parallel
runs do not each load a copy. This file imports nothing from LoongForge: run it
with any Python that has ``torch`` and the chosen depth backend (e.g. ``moge``).

    python depth_server.py --backend moge2 --model microsoft/moge-2-vitl --port 8798

Endpoints:
- ``GET  /health`` -> ``{"ok": true, "backend": str, "model": str}``
- ``POST /depth`` with ``{"image": <base64 PNG/JPEG>, "fov_x": float | null}`` ->
  ``{"depth_b64": <base64 zlib float32 bytes>, "shape": [H, W], "dtype": "float32", "seconds": float}``
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image


def _resolve_moge_checkpoint(model_id: str) -> str:
    """Resolve a local snapshot directory containing ``model.pt`` to the checkpoint file."""
    path = Path(model_id)
    if path.is_dir():
        candidate = path / "model.pt"
        if candidate.is_file():
            return str(candidate)
    return model_id


class MonocularDepthEstimator:
    """Thread-safe monocular metric depth model behind a single GPU lock."""

    def __init__(
        self,
        backend: str = "moge2",
        model_id: Optional[str] = None,
        device: str = "cuda",
        fp16: bool = True,
        resolution_level: int = 9,
    ) -> None:
        import torch

        self._torch = torch
        self._backend = backend.strip().lower()
        self._device = torch.device(device)
        self._fp16 = bool(fp16) and self._device.type == "cuda"
        self._resolution_level = int(resolution_level)
        self._lock = threading.Lock()
        self._cache_key: Optional[tuple] = None
        self._cache_depth: Optional[np.ndarray] = None

        if self._backend == "moge2":
            from moge.model.v2 import MoGeModel

            self._model_id = model_id or "microsoft/moge-2-vitl"
            model = MoGeModel.from_pretrained(_resolve_moge_checkpoint(self._model_id))
        elif self._backend == "moge3":
            from moge.model.v3 import MoGeModel

            self._model_id = model_id or "microsoft/moge-3-vitl"
            model = MoGeModel.from_pretrained(_resolve_moge_checkpoint(self._model_id))
        elif self._backend == "da3":
            from depth_anything_3.api import DepthAnything3

            self._model_id = model_id or "depth-anything/DA3METRIC-LARGE"
            model = DepthAnything3.from_pretrained(self._model_id)
        else:
            raise ValueError(f"unsupported depth backend {backend!r}; expected 'moge2', 'moge3', or 'da3'")

        self._model = model.to(self._device).eval()

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def model_id(self) -> str:
        return self._model_id

    def estimate(self, image: Image.Image, fov_x: Optional[float] = None) -> np.ndarray:
        """Predict metric depth map ``(H, W)`` float32 in metres (invalid pixels as NaN)."""
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        fov_key = None if fov_x is None else round(float(fov_x), 4)
        cache_key = (rgb.shape, hashlib.sha256(rgb.tobytes()).digest(), fov_key)

        with self._lock:
            if cache_key == self._cache_key and self._cache_depth is not None:
                return self._cache_depth

            torch = self._torch
            if self._backend in ("moge2", "moge3"):
                tensor = torch.from_numpy(rgb.copy()).to(self._device, dtype=torch.float32).permute(2, 0, 1) / 255.0
                infer_kwargs: Dict[str, Any] = {
                    "resolution_level": self._resolution_level,
                    "use_fp16": self._fp16,
                }
                if fov_x is not None and np.isfinite(fov_x) and 1.0 <= float(fov_x) <= 175.0:
                    infer_kwargs["fov_x"] = float(fov_x)
                with torch.inference_mode():
                    out = self._model.infer(tensor, **infer_kwargs)
                depth = out["depth"].detach().float().cpu().numpy()
                mask = out.get("mask")
                if mask is not None:
                    valid = mask.detach().cpu().numpy().astype(bool)
                    depth = np.where(valid, depth, np.nan)
            else:
                with torch.inference_mode():
                    pred = self._model.inference([image.convert("RGB")])
                depth = np.asarray(pred.depth[0], dtype=np.float32)

            depth = np.ascontiguousarray(depth, dtype=np.float32)
            depth = np.where(np.isfinite(depth) & (depth > 0.0), depth, np.nan).astype(np.float32)
            self._cache_key = cache_key
            self._cache_depth = depth
            return depth


def encode_depth(depth: np.ndarray) -> Dict[str, Any]:
    """Compress a ``(H, W)`` float32 depth array into a JSON-friendly payload."""
    arr = np.ascontiguousarray(depth, dtype=np.float32)
    raw = zlib.compress(arr.tobytes(), level=1)
    return {
        "depth_b64": base64.b64encode(raw).decode(),
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "dtype": "float32",
    }


def make_handler(estimator: Any):
    """Request handler bound to one loaded monocular depth model."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # keep stdout clean for ready line and errors
            pass

        def _reply(self, status: int, payload: Dict[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            if self.path == "/health":
                self._reply(200, {"ok": True, "backend": estimator.backend, "model": estimator.model_id})
            else:
                self._reply(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802 - http.server naming
            if self.path != "/depth":
                self._reply(404, {"error": "not found"})
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                image = Image.open(io.BytesIO(base64.b64decode(body["image"]))).convert("RGB")
                fov_raw = body.get("fov_x")
                fov_x = None if fov_raw is None else float(fov_raw)
                started = time.time()
                depth = estimator.estimate(image, fov_x=fov_x)
                payload = encode_depth(depth)
                payload["seconds"] = round(time.time() - started, 3)
                self._reply(200, payload)
            except Exception as exc:  # client surfaces the error; server stays alive
                self._reply(500, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def main() -> None:
    """Load the depth model and serve until killed."""
    parser = argparse.ArgumentParser(description="Local HTTP monocular metric depth service.")
    parser.add_argument("--backend", choices=("moge2", "moge3", "da3"), default="moge2")
    parser.add_argument("--model", default=None, help="Hugging Face model id or local checkpoint path")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8798)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-fp16", action="store_true", help="disable FP16 inference on CUDA")
    parser.add_argument("--resolution-level", type=int, default=9, help="MoGe resolution level in [0, 9]")
    args = parser.parse_args()
    estimator = MonocularDepthEstimator(
        backend=args.backend,
        model_id=args.model,
        device=args.device,
        fp16=not args.no_fp16,
        resolution_level=args.resolution_level,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(estimator))
    print(f"Depth server ({estimator.backend}: {estimator.model_id}) ready on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
