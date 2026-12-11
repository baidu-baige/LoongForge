# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LeRobot configuration for the configuration-only LoongForge policy bridge."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NoReturn

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig

from .contract import ACTION_NAMES, validate_config


def _input_features() -> dict[str, PolicyFeature]:
    return {
        "observation.state": PolicyFeature(FeatureType.STATE, (6,)),
        "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 480, 640)),
    }


def _action_limits() -> dict[str, list[float] | None]:
    return {name: [0.0, 100.0] if name == "gripper.pos" else None for name in ACTION_NAMES}


@PreTrainedConfig.register_subclass("loongforge")
@dataclass
class LoongForgeConfig(PreTrainedConfig):
    device: str | None = "cpu"
    push_to_hub: bool = False
    input_features: dict[str, PolicyFeature] | None = field(default_factory=_input_features)
    output_features: dict[str, PolicyFeature] | None = field(
        default_factory=lambda: {"action": PolicyFeature(FeatureType.ACTION, (6,))},
    )
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {key: NormalizationMode.IDENTITY for key in ("STATE", "VISUAL", "ACTION")},
    )
    host: str = "127.0.0.1"
    port: int = 10093
    connect_timeout_s: float = 5.0
    request_timeout_s: float = 2.0
    use_infer_timeout: bool = True  # Only infer can opt out; reset always uses request_timeout_s.
    camera_keys: list[str] = field(default_factory=lambda: ["observation.images.front"])
    action_feature_names: list[str] = field(default_factory=lambda: list(ACTION_NAMES))
    joint_unit: str = "degrees"
    gripper_range: list[float] = field(default_factory=lambda: [0.0, 100.0])
    action_semantics: str = "absolute_joint_position"
    action_limits: dict[str, list[float] | None] = field(default_factory=_action_limits)
    checkpoint_contract_verified: bool = False
    # A known checkpoint can be matched on the actual RPC connection instead
    # of trusting an operator declaration. Unset preserves legacy strict mode.
    expected_checkpoint_sha256: str | None = None

    def __post_init__(self) -> None:
        # Validate before the base class can silently choose an accelerator.
        self.validate_features()
        super().__post_init__()

    def contract_dict(self) -> dict[str, Any]:
        def features(values: dict[str, PolicyFeature] | None) -> dict[str, Any]:
            if values is None:
                return {}
            return {key: {"type": feature.type.value, "shape": list(feature.shape)} for key, feature in values.items()}

        return {
            "type": self.type,
            "device": self.device,
            "use_amp": self.use_amp,
            "use_peft": self.use_peft,
            "push_to_hub": self.push_to_hub,
            "n_obs_steps": self.n_obs_steps,
            "input_features": features(self.input_features),
            "output_features": features(self.output_features),
            "normalization_mapping": {key: value.value for key, value in self.normalization_mapping.items()},
            "host": self.host,
            "port": self.port,
            "connect_timeout_s": self.connect_timeout_s,
            "request_timeout_s": self.request_timeout_s,
            "use_infer_timeout": self.use_infer_timeout,
            "camera_keys": self.camera_keys,
            "action_feature_names": self.action_feature_names,
            "joint_unit": self.joint_unit,
            "gripper_range": self.gripper_range,
            "action_semantics": self.action_semantics,
            "action_limits": self.action_limits,
            "checkpoint_contract_verified": self.checkpoint_contract_verified,
            "expected_checkpoint_sha256": self.expected_checkpoint_sha256,
        }

    def validate_features(self) -> None:
        validate_config(self.contract_dict())
        if self.dtype is not None:
            raise ValueError("bridge dtype must be unset; the remote model owns its parameter dtype")
        if self.trust_remote_code:
            raise ValueError("the bridge does not support trust_remote_code")

    def validate_deployment_contract(self) -> None:
        validate_config(self.contract_dict(), deployment_ready=True)

    @property
    def observation_delta_indices(self) -> list[int]:
        return [0]

    @property
    def action_delta_indices(self) -> list[int]:
        return [0]

    @property
    def reward_delta_indices(self) -> None:
        return None

    def get_optimizer_preset(self) -> NoReturn:
        raise NotImplementedError("LoongForge bridge is inference-only; train the model in LoongForge")

    def get_scheduler_preset(self) -> NoReturn:
        raise NotImplementedError("LoongForge bridge is inference-only; no local training scheduler")
