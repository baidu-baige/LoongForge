# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""SAM3 text-prompted segmentation as a small local HTTP service.

One model instance serves every episode process on the machine, so the
simulator environment does not need the ``sam3`` package and parallel runs
do not each load a copy. This file imports nothing from LoongForge: run it
with any Python that has ``torch`` and the official ``sam3`` package.

    python sam3_server.py --checkpoint /path/to/sam3.pt --port 8791

Endpoints:
- ``GET  /health`` -> ``{"ok": true}``
- ``POST /segment`` with ``{"image": <base64 PNG/JPEG>, "prompt": str,
  "threshold": float, "max_instances": int}`` ->
  ``{"instances": [{"score", "box": [x0, y0, x1, y1], "mask": <base64 1-bit PNG>}], "seconds"}``
  sorted by score, best first.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

import numpy as np
from PIL import Image


class Sam3Segmenter:
    """The official image model behind a lock (one request at a time on the GPU)."""

    def __init__(self, checkpoint: str, device: str = "cuda") -> None:
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self._torch = torch
        self._device = device
        build_device = device
        if device.startswith("cuda:"):
            target_device = torch.device(device)
            torch.cuda.set_device(target_device)
            build_device = "cuda"
        model = build_sam3_image_model(device=build_device, checkpoint_path=checkpoint, load_from_HF=False)
        if device.startswith("cuda:") and hasattr(model, "to"):
            model = model.to(target_device)
        self._processor = Sam3Processor(model, device=device, confidence_threshold=0.5)
        self._lock = threading.Lock()
        self._image_key = None
        self._image_state = None

    def segment(self, image: Image.Image, prompt: str, threshold: float, max_instances: int) -> List[Dict[str, Any]]:
        """Every instance matching ``prompt`` scoring above ``threshold``, best first."""
        torch = self._torch
        with self._lock, torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            self._processor.confidence_threshold = float(threshold)
            image_key = (image.mode, image.size, hashlib.sha256(image.tobytes()).digest())
            if image_key != self._image_key:
                # Keep only the most recent frame's image features, never prompt outputs.
                self._image_state = self._processor.set_image(image)
                self._image_key = image_key
            state = {
                key: value for key, value in self._image_state.items()
                if key not in ("masks", "masks_logits", "boxes", "scores", "geometric_prompt")
            }
            # Sam3Processor.set_text_prompt updates this nested dict with text features.
            # Copy the dict as well as the state, while sharing the read-only image tensors.
            state["backbone_out"] = state["backbone_out"].copy()
            state = self._processor.set_text_prompt(prompt=prompt, state=state)
            masks = state["masks"].float().cpu().numpy()  # (N, 1, H, W)
            boxes = state["boxes"].float().cpu().numpy()
            scores = state["scores"].float().cpu().numpy()
        order = np.argsort(-scores)[: max(1, int(max_instances))]
        instances = []
        for index in order:
            mask = masks[index].reshape(masks.shape[-2], masks.shape[-1]) > 0.5
            if not mask.any():
                continue
            buffer = io.BytesIO()
            Image.fromarray(mask.astype(np.uint8) * 255).convert("1").save(buffer, format="PNG")
            instances.append(
                {
                    "score": round(float(scores[index]), 4),
                    "box": [round(float(v), 1) for v in boxes[index]],
                    "mask": base64.b64encode(buffer.getvalue()).decode(),
                }
            )
        return instances


def make_handler(segmenter: Sam3Segmenter):
    """Request handler bound to one loaded model."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # keep stdout for the ready line and errors
            pass

        def _reply(self, status: int, payload: Dict[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            self._reply(200, {"ok": True}) if self.path == "/health" else self._reply(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802 - http.server naming
            if self.path != "/segment":
                self._reply(404, {"error": "not found"})
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                image = Image.open(io.BytesIO(base64.b64decode(body["image"]))).convert("RGB")
                prompt = str(body["prompt"]).strip()
                if not prompt:
                    raise ValueError("prompt is empty")
                started = time.time()
                instances = segmenter.segment(
                    image, prompt, float(body.get("threshold", 0.3)), int(body.get("max_instances", 8))
                )
                self._reply(200, {"instances": instances, "seconds": round(time.time() - started, 3)})
            except Exception as exc:  # the client reads the error; the server keeps serving
                self._reply(500, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def main() -> None:
    """Load the model, then serve until killed."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    segmenter = Sam3Segmenter(args.checkpoint, device=args.device)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(segmenter))
    print(f"SAM3 ready on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
