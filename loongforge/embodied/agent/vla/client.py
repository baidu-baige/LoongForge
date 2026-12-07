# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Lazy bindings to the eval policy RPC, payload builders and action decoders."""

import logging
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from loongforge.embodied.agent.core.types import Obs
from loongforge.embodied.agent.vla.obs_adapter import ACTION_DIM, observation_to_eval

logger = logging.getLogger(__name__)

_ALIASES = {"gr00t_n1_7": "gr00tn1d7", "gr00t_n1_6": "gr00tn1d6"}
_STATE_ENCODINGS = {
    "pi05": "passthrough",
    "fastwam": "robotwin_joint14",
    "gr00tn1d7": "robotwin_joint14",
}


class VLAPolicyError(RuntimeError):
    """Policy setup, inference or decoding failed."""


class VLAPolicyClient:
    """Run an eval policy that produces bimanual absolute joint14 commands.

    An injected infer callable accepts RPC kwargs and returns an eval response
    or its data mapping. An injected transport supplies predict_action(**kwargs).
    The endpoint transport is created on first use and is owned by this client.
    """

    def __init__(
        self,
        endpoint: str | None = None,
        model_type: str = "pi05",
        *,
        model_options: Mapping[str, Any] | None = None,
        decoder_key: str | None = None,
        transport: Any = None,
        infer: Callable[..., Mapping[str, Any]] | None = None,
        timeout: float = 30.0,
    ) -> None:
        if transport is not None and infer is not None:
            raise ValueError("Provide transport or infer")
        if timeout <= 0:
            raise ValueError("Policy timeout must be positive")
        self.endpoint = endpoint
        self.model_type = model_type.lower()
        self._registered_type = _ALIASES.get(self.model_type, self.model_type)
        self.timeout = timeout
        self._options = dict(model_options or {})
        encoding = _STATE_ENCODINGS.get(self._registered_type)
        if encoding:
            self._options = {
                "state_encoding": encoding,
                "action_encoding": "joint14",
                "action_dim": ACTION_DIM,
                **self._options,
            }
        self._decoder_key = decoder_key
        self._transport = transport
        self._infer = infer
        self._connection = None
        self._connection_factory = None
        if endpoint is not None and transport is None and infer is None:
            # Resolve the installed WebSocket transport before Isaac Sim adds
            # its bundled dependencies to the import path.
            from loongforge.embodied.eval.transport.client import PolicyClient

            self._connection_factory = PolicyClient
        self._builder = self._decoder = None
        self._episode_id = None

    def _configure(self) -> None:
        from loongforge.embodied.eval.action_decoders import build_action_decoder
        from loongforge.embodied.eval.payload_builders.registry import build_payload_builder

        builder = build_payload_builder(self._registered_type, yaml_model=self._options)
        decoder_key = self._decoder_key
        if decoder_key is None and self._registered_type == "pi05" and builder.state_encoding == "aloha_pi":
            decoder_key = "pi05_aloha_robotwin"
        if not decoder_key and builder.action_encoding != "joint14":
            raise ValueError(f"{self.model_type} requires a decoder from {builder.action_encoding!r} to joint14")
        decoder = build_action_decoder(decoder_key)
        self._builder, self._decoder = builder, decoder

    def _request(self, payload: dict[str, Any]) -> Mapping[str, Any]:
        if self._infer is not None:
            return self._infer(**payload)
        if self._transport is not None:
            return self._transport.predict_action(**payload)
        if self._connection is None:
            if self._connection_factory is None:
                raise ValueError("A VLA endpoint is required")
            endpoint = self.endpoint or ""
            address = urlsplit(endpoint if "://" in endpoint else f"ws://{endpoint}")
            if (
                address.scheme != "ws" or not address.hostname or address.port is None
                or address.path not in ("", "/") or address.username or address.query or address.fragment
            ):
                raise ValueError("VLA endpoint must be ws://host:port or host:port")
            host = f"[{address.hostname}]" if ":" in address.hostname else address.hostname
            self._connection = self._connection_factory(host=host, port=address.port, timeout=self.timeout)
        return self._connection.request("infer", payload, timeout=self.timeout)

    def predict(self, obs: Obs, instruction: str, episode_id: str) -> np.ndarray:
        """Request and decode a fresh chunk against the observation at inference time."""
        try:
            from loongforge.embodied.eval.orchestrator.config import build_rpc_payload

            if self._builder is None:
                self._configure()
            if self._episode_id != episode_id:
                self._builder.reset(episode_id)
                self._decoder.reset()
                self._episode_id = episode_id
            canonical = observation_to_eval(obs, instruction)
            ctx = {"episode_id": episode_id, "episode_step": obs.steps, "is_fresh_chunk": True}
            payload = build_rpc_payload(
                self._builder, canonical, ctx, disable_action_cache=True, return_action_chunk=True
            )
            if self._builder.state_encoding == "aloha_pi":
                ctx["pi_state"] = payload["state"]
            response = self._request(payload)
            if response.get("ok") is False or response.get("status") == "error":
                error = response.get("error")
                raise ValueError(error.get("message", error) if isinstance(error, Mapping) else error)
            data = response.get("data", response)
            self._builder.update_from_response(data)
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.ndim == 3 and actions.shape[0] == 1:
                actions = actions[0]
            if actions.ndim == 1:
                actions = actions[None, :]
            if actions.ndim != 2 or not actions.size or not np.isfinite(actions).all():
                raise ValueError(f"Invalid action chunk with shape {actions.shape}")
            decoded = np.asarray(self._decoder(actions, ctx), dtype=np.float32)
            if decoded.shape != (len(actions), ACTION_DIM) or not np.isfinite(decoded).all():
                raise ValueError(f"Invalid decoded joint14 chunk with shape {decoded.shape}")
            return decoded
        except (Exception, SystemExit) as exc:
            # The eval builder registry raises SystemExit for an unknown model name.
            self.close()
            if isinstance(exc, VLAPolicyError):
                raise
            raise VLAPolicyError(f"{self.model_type}: {type(exc).__name__}: {exc}") from exc

    def note_env_action(self, action: np.ndarray) -> None:
        """Inform stateful eval builders about each action actually executed."""
        try:
            self._builder.note_env_action(action)
        except Exception as exc:
            raise VLAPolicyError(f"{self.model_type}: action feedback failed: {exc}") from exc

    def close(self) -> None:
        """Release the owned connection. Injected transports remain caller-owned."""
        connection, self._connection = self._connection, None
        if connection is not None:
            try:
                connection.close()
            except Exception:
                logger.debug("Could not close VLA policy connection", exc_info=True)
