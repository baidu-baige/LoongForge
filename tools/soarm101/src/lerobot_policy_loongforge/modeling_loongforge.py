# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Thin synchronous Policy using the existing LoongForge client, never local weights."""

from __future__ import annotations

import logging
from pathlib import Path
from threading import RLock
from typing import Any, NoReturn
from uuid import uuid4
import weakref

import torch
from lerobot.configs import PreTrainedConfig
from lerobot.policies.pretrained import PreTrainedPolicy
from loongforge.evaluation.embodied.transport.client import PolicyClient

from .configuration_loongforge import LoongForgeConfig
from .conversion import observation_to_payload, response_to_action, validate_reset_response

logger = logging.getLogger(__name__)


def _close_client(client: PolicyClient) -> None:
    """A finalizer must own only the resource, never a bound method retaining Policy."""
    try:
        client.close()
    except Exception:
        logger.warning("LoongForge client close failed", exc_info=True)


class LoongForgePolicy(PreTrainedPolicy):
    config_class = LoongForgeConfig
    name = "loongforge"

    def __init__(self, config: LoongForgeConfig) -> None:
        if not isinstance(config, LoongForgeConfig):
            raise ValueError("LoongForgePolicy requires LoongForgeConfig")
        config.validate_features()
        super().__init__(config)
        # One sync client has one response stream: serialize its calls, not actions.
        self._lock = RLock()
        self._closed = False
        self._client: PolicyClient | None = None
        self._finalizer: weakref.finalize | None = None
        self.reset()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_name_or_path: str | Path,
        *,
        config: PreTrainedConfig | None = None,
        **kwargs: Any,
    ) -> LoongForgePolicy:
        path = Path(pretrained_name_or_path)
        if not path.is_dir() or not (path / "config.json").is_file():
            raise ValueError("bridge --policy.path must be a local directory containing config.json; Hub downloads are disabled")
        if kwargs.get("trust_remote_code"):
            raise ValueError("the bridge does not support trust_remote_code")
        if config is None:
            config = LoongForgeConfig.from_pretrained(path, local_files_only=True)
        if not isinstance(config, LoongForgeConfig):
            raise ValueError("config must be LoongForgeConfig")
        config.validate_features()
        # Do NOT call PreTrainedPolicy.from_pretrained: it resolves safetensors
        # and weights, whereas this local package contains only connection config.
        return cls(config).eval()

    def _reset_remote(self) -> None:
        if self._client is None:
            return
        self.config.validate_features()
        response = self._client.request(
            "reset", {"episode_id": self.episode_id}, timeout=self.config.request_timeout_s,
        )
        validate_reset_response(response, self.episode_id)

    def reset(self) -> None:
        """Clear the old episode remotely before rotating its local identity.

        Before the first inference there is no remote cache or connection to clear.
        Closed/faulted policies stay closed; reset never silently reconnects.
        """
        with self._lock:
            if self._closed:
                return
            try:
                self._reset_remote()
                self.episode_id = str(uuid4())
                self.episode_step = 0
                self._episode_task: str | None = None
            except BaseException:
                self.close()
                raise

    def drop_queued_actions(self) -> None:
        """Native task-change hook: flush server chunk, keep episode identity/step."""
        with self._lock:
            if self._closed:
                raise RuntimeError("LoongForge policy is closed")
            try:
                self._reset_remote()
                self._episode_task = None
            except BaseException:
                self.close()
                raise

    def close(self) -> None:
        """Close once; finalizer covers GC and graceful process exit, not engine.stop."""
        with self._lock:
            self._closed = True
            client, self._client = self._client, None
            finalizer, self._finalizer = self._finalizer, None
            if finalizer is not None:
                finalizer()
            elif client is not None:
                _close_client(client)

    @torch.inference_mode()
    def select_action(self, batch: dict, **kwargs: Any) -> torch.Tensor:
        with self._lock:
            if self._closed:
                raise RuntimeError("LoongForge policy is closed; create a new policy after resolving the fault")
            try:
                if kwargs:
                    raise ValueError("the bridge does not support additional inference options")
                # Loading is safe with an incomplete example, but inference is not.
                self.config.validate_features()
                self.config.validate_deployment_contract()
                payload = observation_to_payload(batch, self.config, self.episode_id, self.episode_step)
                task = payload["instructions"][0]
                if self._episode_task is not None and task != self._episode_task:
                    self.drop_queued_actions()
                # Lazily connect only after validating config and the entire observation.
                if self._client is None:
                    self._client = PolicyClient(
                        host=self.config.host, port=self.config.port, timeout=self.config.connect_timeout_s,
                    )
                    # weakref.finalize also runs at graceful interpreter exit. Capturing
                    # only client allows an otherwise unreferenced Policy to be collected.
                    self._finalizer = weakref.finalize(self, _close_client, self._client)
                    if self.config.expected_checkpoint_sha256 is not None:
                        meta = self._client.metadata
                        if (meta.get("checkpoint_sha256") != self.config.expected_checkpoint_sha256
                                or meta.get("random_init") is not False or meta.get("action_dim") != 6):
                            raise ValueError("RPC checkpoint identity or action dimension mismatch")
                timeout = self.config.request_timeout_s if self.config.use_infer_timeout else None
                response = self._client.request("infer", payload, timeout=timeout)
                action = response_to_action(response, self.config)
                self.episode_step += 1  # Successful returns, not physical execution acknowledgements.
                self._episode_task = task
                return action
            except BaseException:
                # Includes Ctrl+C: no action, fallback, retry, or automatic reconnection.
                self.close()
                raise

    def predict_action_chunk(self, batch: dict, **kwargs: Any) -> NoReturn:
        raise NotImplementedError("the bridge supports sync only; local chunking/RTC is not supported")

    def forward(self, batch: dict) -> NoReturn:
        raise NotImplementedError("LoongForge bridge is inference-only; no local training forward")

    def get_optim_params(self) -> NoReturn:
        raise NotImplementedError("LoongForge bridge has no trainable local model")
