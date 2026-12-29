# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run a LoongForge-backed policy server for standalone eval."""

from __future__ import annotations

import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import yaml

from loongforge.evaluation.embodied.factories.registry import build_model_spec
from loongforge.evaluation.embodied.servers.eval_server_config import parse_eval_server_config
from loongforge.evaluation.embodied.servers.loongforge_policy import GenericPredictActionPolicy
from loongforge.evaluation.embodied.transport.rpc_server import PolicyServer


class ReusableHTTPServer(HTTPServer):
    """HTTPServer variant that can rebind immediately after short smoke runs."""

    allow_reuse_address = True


class HealthHandler(BaseHTTPRequestHandler):
    """Provide HealthHandler behavior."""

    ckpt_path = ""

    def do_GET(self) -> None:
        """Run do_GET."""
        if self.path == "/healthz":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"ready": True, "ckpt_path": self.ckpt_path}).encode())
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        """Run log_message."""
        return


def _warmup_model(model_spec: Any) -> None:
    """Run a single dummy predict_action call to trigger all lazy imports before serving."""
    import numpy as np

    logging.info("Warming up model to resolve lazy imports...")
    # Models that need more than one camera view reject the single-view dummy;
    # the factory reports how many views the model consumes so the warmup can
    # be shaped correctly instead of failing into the ignored-exception path.
    metadata = getattr(model_spec, "metadata", {})
    n_views = max(1, int(metadata.get("num_camera_views", 1) or 1))
    state_dim = int(metadata.get("state_dim", 0) or 0)
    # Keep the warmup compatible with older factories that do not expose
    # state_dim yet: RoboTwin's 3-camera layout always uses 14D proprio.
    if state_dim == 0 and n_views == 3:
        state_dim = 14
    try:
        dummy_image = np.zeros((224, 224, 3), dtype=np.uint8)
        model_spec.model.predict_action(
            images=[[dummy_image] * n_views],
            instructions=["warmup"],
            state=np.zeros(state_dim, dtype=np.float32) if state_dim > 0 else None,
            dataset_stats=None,
        )
        logging.info("Model warmup complete.")
    except Exception as exc:
        logging.warning("Model warmup call raised an exception (ignored): %s", exc)


def start_health_server(port: int, ckpt_path: str) -> None:
    """Run start_health_server."""
    HealthHandler.ckpt_path = ckpt_path
    server = ReusableHTTPServer(("0.0.0.0", port), HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()


def _release_loader_cached_memory() -> None:
    """Return allocator-cached blocks left over by model loading to the driver.

    Several factories build in fp32 and cast to bf16 at the end (pi05, xvla,
    GR00T, DreamZero), and some stage the checkpoint tensors on the GPU before
    copying them into the parameters. PyTorch keeps those freed blocks in its
    caching allocator, so ``nvidia-smi`` shows the transient high-water mark
    instead of the live weight size. On a shared card that memory is invisible
    to other processes (e.g. a co-located simulator) until it is released.

    Only cached blocks are freed; live parameters are untouched. Called before
    warmup so the warmup activations populate a clean cache.
    """
    import torch

    if not torch.cuda.is_available():
        return
    reserved_before = torch.cuda.memory_reserved()
    torch.cuda.empty_cache()
    reserved_after = torch.cuda.memory_reserved()
    if reserved_after != reserved_before:
        logging.info(
            "Released allocator-cached memory after model load: reserved %.2f GiB -> %.2f GiB",
            reserved_before / 2**30,
            reserved_after / 2**30,
        )


def main() -> None:
    """Run main."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to eval YAML config file")
    parser.add_argument(
        "--exit-when-idle-sec",
        type=float,
        default=0.0,
        help="Shut the server down after this many seconds with no client connected "
        "(0 keeps it running until killed). Overrides server.exit_when_idle_sec.",
    )
    cli = parser.parse_args()

    server_args, raw_model_dict = parse_eval_server_config(cli.config)
    with open(cli.config, "r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file) or {}
    batching = (raw_config.get("server") or {}).get("batching") or {}

    if server_args.loongforge_root:
        os.chdir(server_args.loongforge_root)
    if not server_args.ckpt_path and not server_args.random_init:
        raise SystemExit("checkpoint must be set by server.ckpt_path in YAML unless server.random_init is true")

    logging.basicConfig(level=logging.INFO, force=True)
    model_spec = build_model_spec(server_args, raw_model_dict)
    _release_loader_cached_memory()
    warmup_enabled = bool((raw_config.get("server") or {}).get("warmup", True))
    if warmup_enabled:
        _warmup_model(model_spec)
    else:
        logging.info("Skipping model warmup (server.warmup=false).")
    policy = GenericPredictActionPolicy(
        model=model_spec.model,
        metadata=model_spec.metadata,
        dataset_statistics_path=server_args.dataset_statistics_path,
        action_dim=model_spec.metadata.get("action_dim", 7),
        request_id_prefix=f"loongforge-{server_args.model_type}",
    )
    start_health_server(server_args.health_port, server_args.ckpt_path)
    PolicyServer(
        policy=policy,
        port=server_args.port,
        metadata=policy.metadata,
        batching=batching,
        exit_when_idle_sec=cli.exit_when_idle_sec or float(server_args.exit_when_idle_sec or 0.0),
        idle_exit=dict(server_args.idle_exit or {}),
    ).serve_forever()


if __name__ == "__main__":
    main()
