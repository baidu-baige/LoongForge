# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""MolmoSpaces official-evaluator policy bridge.

MolmoSpaces' ``run_evaluation`` owns the episode loop (scene rebuild from
``benchmark.json``, physics, success judging, h5 output) and reverse-calls an
``InferencePolicy``. This module is the thin policy shell injected through
``preloaded_policy``: every request goes through the shared LoongForge chain
(adapter -> PayloadBuilder -> PolicyClient -> ActionDecoder); no official
policy or model code is used.

Only importable inside the MolmoSpaces environment (depends on ``molmo_spaces``).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np
from molmo_spaces.configs.policy_configs import BasePolicyConfig
from molmo_spaces.configs.robot_configs import FrankaRobotConfig
from molmo_spaces.evaluation.configs.evaluation_configs import JsonBenchmarkEvalConfig
from molmo_spaces.policy.base_policy import InferencePolicy, PolicyFactory

from loongforge.evaluation.embodied.orchestrator.config import build_rpc_payload


class LoongForgeMolmoSpacesPolicy(InferencePolicy):
    """Serve MolmoSpaces action chunks from a LoongForge policy server."""

    def __init__(
        self,
        exp_config: Any,
        *,
        adapter: Any,
        payload_builder: Any,
        action_decoder: Any,
        client: Any,
        episode_id: str,
        chunk_execute_steps: int = 0,
        disable_action_cache: bool = False,
        save_trace: bool = False,
    ) -> None:
        super().__init__(exp_config)
        self.adapter = adapter
        self.payload_builder = payload_builder
        self.action_decoder = action_decoder
        self.client = client
        self.episode_id = episode_id
        self.chunk_execute_steps = max(0, int(chunk_execute_steps or 0))
        # Closed-loop-within-chunk models must be queried on every env step.
        self.disable_action_cache = bool(
            disable_action_cache or getattr(payload_builder, "disable_action_cache", False)
        )
        self.save_trace = bool(save_trace)
        self.trace: List[Dict[str, Any]] = []
        self.requests = 0
        self.episode_step = 0
        self._instruction = ""

    def reset(self) -> None:
        """Start a new episode on the server and in the client-side stack."""
        self.episode_step = 0
        self.client.reset(self.episode_id)
        self.payload_builder.reset(self.episode_id)
        self.action_decoder.reset()

    def get_action_chunk(self, observation: Any) -> List[Dict[str, np.ndarray]]:
        """Run one inference and return the actions to execute before the next observation."""
        self._instruction = str(self.task.get_task_description())
        canonical_obs = self.adapter.obs_to_canonical(
            observation,
            {
                "instruction": self._instruction,
                "episode_id": self.episode_id,
                "episode_step": self.episode_step,
            },
        )
        ctx = {
            "benchmark_name": "molmospaces",
            "episode_id": self.episode_id,
            "episode_step": self.episode_step,
            "instruction": self._instruction,
        }
        request_start = time.perf_counter()
        response = self.client.predict_action(
            **build_rpc_payload(
                self.payload_builder,
                canonical_obs,
                ctx,
                disable_action_cache=self.disable_action_cache,
                return_action_chunk=not self.disable_action_cache,
            )
        )
        latency_ms = (time.perf_counter() - request_start) * 1000.0
        if not response.get("ok", False):
            raise RuntimeError(f"Policy error: {response}")
        self.requests += 1

        actions = np.asarray(response["data"]["actions"], dtype=np.float32)
        if actions.ndim == 1:
            actions = actions.reshape(1, -1)
        limit = 1 if self.disable_action_cache else (self.chunk_execute_steps or actions.shape[0])
        actions = actions[: max(1, min(limit, actions.shape[0]))]
        processed = np.asarray(self.action_decoder(actions, {"benchmark_name": "molmospaces"}))
        chunk = [self.adapter.action_from_canonical({"actions": row}) for row in processed]

        if self.save_trace:
            for offset, env_action in enumerate(chunk):
                self.trace.append(
                    {
                        "episode_id": self.episode_id,
                        "step": self.episode_step + offset,
                        "state": canonical_obs["state_raw"]["joint"].tolist() if offset == 0 else None,
                        "raw_action": processed[offset].tolist(),
                        "env_action": {key: value.tolist() for key, value in env_action.items()},
                        "inference_latency_ms": latency_ms if offset == 0 else None,
                    }
                )
        self.episode_step += len(chunk)
        return chunk

    def get_action(self, observation: Any) -> Dict[str, np.ndarray]:
        """Single-action fallback; the official loop prefers ``get_action_chunk``."""
        return self.get_action_chunk(observation)[0]

    # InferencePolicy abstract hooks: the whole request path lives in
    # get_action_chunk, so these are never reached by the evaluator.
    def prepare_model(self, model_name: str = "") -> None:
        """No local model: inference runs on the LoongForge policy server."""

    def obs_to_model_input(self, obs: Any) -> Any:
        """Unused (see get_action_chunk)."""
        raise NotImplementedError

    def inference_model(self, model_input: Any) -> Any:
        """Unused (see get_action_chunk)."""
        raise NotImplementedError

    def model_output_to_action(self, model_output: Any) -> Any:
        """Unused (see get_action_chunk)."""
        raise NotImplementedError

    def get_info(self) -> Dict[str, Any]:
        """Policy metadata stored by the evaluator in each episode's h5."""
        info = super().get_info()
        info["policy_name"] = "loongforge"
        info["prompt"] = self._instruction
        info["policy_requests"] = self.requests
        info["server_model_type"] = str(self.client.metadata.get("model_type", ""))
        return info


class LoongForgeMolmoSpacesPolicyConfig(BasePolicyConfig):
    """Policy interface the evaluator sees (cameras / move groups / action spec)."""

    policy_cls: type = None
    policy_factory: PolicyFactory | None = None
    policy_type: str = "learned"
    camera_names: list[str] = ["exo_camera_1", "wrist_camera"]
    action_move_group_names: list[str] = ["arm", "gripper"]
    action_spec: dict[str, int] = {"arm": 7, "gripper": 1}

    def model_post_init(self, __context: Any) -> None:
        """Point the config at the bridge (only used via ``preloaded_policy``)."""
        super().model_post_init(__context)
        if self.policy_cls is None:
            self.policy_cls = LoongForgeMolmoSpacesPolicy
            self.policy_factory = LoongForgeMolmoSpacesPolicy


class LoongForgeMolmoSpacesEvalConfig(JsonBenchmarkEvalConfig):
    """Same evaluation settings as the official ``PiPolicyEvalConfig``."""

    robot_config: FrankaRobotConfig = FrankaRobotConfig()
    policy_config: LoongForgeMolmoSpacesPolicyConfig = LoongForgeMolmoSpacesPolicyConfig()
    policy_dt_ms: float = 66.0  # ~15 Hz, DROID control rate
    end_on_success: bool = True

    def model_post_init(self, __context: Any) -> None:
        """Disable action noise for evaluation, as the official configs do."""
        super().model_post_init(__context)
        self.robot_config.action_noise_config.enabled = False


class LoongForgeMolmoSpacesEvalConfigDt(LoongForgeMolmoSpacesEvalConfig):
    """Config with an overridden ``policy_dt_ms`` (see ``make_eval_config_cls``).

    Defined at module level so the official evaluator can pickle it.
    """


def make_eval_config_cls(policy_dt_ms: float = 0.0) -> type:
    """Evaluator config, optionally with a non-default policy control period.

    ``policy_dt_ms`` is how long each predicted action is held (benchmark default
    66 ms = 15 Hz). MolmoSpaces treats it as a per-policy setting, not part of
    the benchmark.
    """
    if not policy_dt_ms:
        return LoongForgeMolmoSpacesEvalConfig
    LoongForgeMolmoSpacesEvalConfigDt.model_fields["policy_dt_ms"].default = float(policy_dt_ms)
    LoongForgeMolmoSpacesEvalConfigDt.model_rebuild(force=True)
    return LoongForgeMolmoSpacesEvalConfigDt
