# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU regressions for the GR00T statistics passed through eval RPC."""

import inspect
import json
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch import nn

from loongforge.evaluation.embodied.orchestrator.config import build_rpc_payload
from loongforge.evaluation.embodied.payload_builders.registry import build_payload_builder
from loongforge.evaluation.embodied.protocol import PROTOCOL_VERSION
from loongforge.evaluation.embodied.servers.eval_server_config import EvalServerArgs
from loongforge.evaluation.embodied.servers.loongforge_policy import GenericPredictActionPolicy
from loongforge.evaluation.embodied.transport import msgpack_numpy
from loongforge.evaluation.embodied.transport.rpc_server import PolicyServer


class _NoWeightsModel(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.device = torch.device("cpu")
        self.backbone = nn.Identity()
        self.action_head = nn.Identity()


@pytest.fixture(params=[6, 7], ids=["n1.6", "n1.7"])
def gr00t_factory(request, monkeypatch):
    version = request.param
    if version == 6:
        from loongforge.evaluation.embodied.factories import gr00t_n1_6_factory as factory_module
        from loongforge.models.embodied.gr00t_n1_6 import modeling_gr00t_n1_6 as modeling

        factory = factory_module.GrootN1d6ModelFactory
        policy_cls = modeling.GrootN1d6Policy
    else:
        from loongforge.evaluation.embodied.factories import gr00t_n1_7_factory as factory_module
        from loongforge.models.embodied.gr00t_n1_7 import modeling_gr00t_n1_7 as modeling

        factory = factory_module.GrootN1d7ModelFactory
        policy_cls = modeling.GrootN1d7Policy

    def sample_actions(policy, inputs):
        # Deterministic normalized actions, with different values at each time step.
        steps = torch.arange(policy.action_horizon, dtype=torch.float32) / 16
        return steps.view(1, -1, 1).expand(inputs["state"].shape[0], -1, policy.action_dim)

    # Keep the real policy, configure/predict_action, and state/action processors.
    # Replace only weights, tokenizer/vision collator construction and neural sampling.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(modeling, f"Gr00tN1d{version}", _NoWeightsModel)
    monkeypatch.setattr(modeling, f"Gr00tN1d{version}DataCollator", lambda **kwargs: None)
    monkeypatch.setattr(policy_cls, "_sample_normalized_actions", sample_actions)
    monkeypatch.setattr(factory_module, "build_model", policy_cls)

    def build(stats_path, embodiment_tag, horizon):
        config_kwargs = {"action_dim": 14} if version == 6 and embodiment_tag == "robodojo_arx_x5" else {}
        return factory.build(
            factory.model_config_cls(**config_kwargs),
            EvalServerArgs(
                model_type=f"gr00tn1d{version}",
                device="cpu",
                use_bf16=False,
                random_init=True,
                dataset_statistics_path=str(stats_path),
                embodiment_tag=embodiment_tag,
                chunk_execute_steps=horizon,
            ),
        )

    return version, build


def _box(width, center):
    return {
        "min": [center - 1] * width,
        "max": [center + 1] * width,
        "mean": [center] * width,
        "std": [1.0] * width,
    }


def _robodojo_stats(center):
    arms = ("left_arm", "right_arm")
    return {
        "state": {arm: _box(7, 0.0) for arm in arms},
        "action": {arm: _box(7, 0.0) for arm in arms},
        "relative_action": {arm: _box(7, center) for arm in arms},
    }


def _write_stats(path, stats):
    path.write_text(json.dumps(stats), encoding="utf-8")
    return path


def _rpc_server(spec, stats_path):
    return PolicyServer(
        GenericPredictActionPolicy(
            model=spec.model,
            metadata=spec.metadata,
            dataset_statistics_path=str(stats_path),
        )
    )


def _predict(server, payload):
    # Exercise the actual RPC route and GenericPredictActionPolicy without opening a socket.
    request = msgpack_numpy.packb({
        "type": "predict_action",
        "protocol_version": PROTOCOL_VERSION,
        "request_id": "gr00t-test",
        "payload": payload,
    })
    response = server._route_message(msgpack_numpy.unpackb(request))
    response = msgpack_numpy.unpackb(msgpack_numpy.packb(response))
    assert response["ok"], response.get("error")
    return response["data"]["actions"]


@pytest.mark.parametrize(("horizon", "expected_steps"), [(0, 16), (4, 4)])
@pytest.mark.parametrize("has_real_tag", [False, True], ids=["alias-only", "real-tag-wins"])
def test_robodojo_rpc_uses_the_request_statistics(
    gr00t_factory, tmp_path, horizon, expected_steps, has_real_tag,
):
    version, build = gr00t_factory
    tag = "robodojo_arx_x5"
    statistics = {"new_embodiment": _robodojo_stats(2.0)}
    override_statistics = {"new_embodiment": _robodojo_stats(4.0)}
    if has_real_tag:
        statistics[tag] = _robodojo_stats(3.0)
        override_statistics[tag] = _robodojo_stats(5.0)
    path = _write_stats(tmp_path / "statistics.json", statistics)
    override_path = _write_stats(tmp_path / "override.json", override_statistics)
    spec = build(path, tag, horizon)
    state = np.arange(14, dtype=np.float32) / 16
    image = np.zeros((16, 24, 3), dtype=np.uint8)
    builder = build_payload_builder(spec.metadata["model_type"], yaml_model={
        "state_encoding": "robodojo_joint14",
        "letterbox_pad": version == 7,
    })
    payload = build_rpc_payload(builder, {
        "images": {"primary": image, "left": image, "right": image},
        "instruction": "pick up the cube",
        "state_raw": {"joint": state},
    }, {}, return_action_chunk=True)

    # The server's stats may differ from those used to configure the model.
    # Without per-request stats, the model should use its configured processor.
    for request_stats, center in (
        (path, 3.0 if has_real_tag else 2.0),
        (override_path, 5.0 if has_real_tag else 4.0),
        ("", 3.0 if has_real_tag else 2.0),
    ):
        actions = _predict(_rpc_server(spec, request_stats), payload)
        expected = state[None, :] + center + np.arange(expected_steps)[:, None] / 16
        np.testing.assert_array_equal(actions, expected)


@pytest.mark.parametrize("truncate", [False, True], ids=["full", "truncate"])
@pytest.mark.parametrize("benchmark", ["libero", "simplerenv"])
def test_non_robodojo_rpc_preserves_statistics_and_horizon_contract(
    gr00t_factory, tmp_path, monkeypatch, caplog, benchmark, truncate,
):
    version, build = gr00t_factory
    images = {"primary": np.zeros((16, 24, 3), dtype=np.uint8)}
    if benchmark == "libero":
        tag = "libero_panda" if version == 6 else "libero_sim"
        full_steps, execute_steps = 16, 8
        images["wrist"] = images["primary"]
        state_raw = {"eef_pos": [0, 0, 0], "eef_quat": [0, 0, 0, 1]}
    else:
        tag = "oxe_widowx" if version == 6 else "simpler_env_widowx"
        full_steps, execute_steps = 8, 4

    # The generic policy re-reads the same JSON. Matching contents must still be
    # passed through to the real model, including the raw LeRobot keys.
    stats = {"observation.state": _box(8, 0.0), "action": _box(7, 3.0), "new_embodiment": _robodojo_stats(-4.0)}
    path = _write_stats(tmp_path / "statistics.json", stats)
    spec = build(path, tag, execute_steps if truncate else 0)
    coerce = Mock(wraps=spec.model._coerce_statistics)
    monkeypatch.setattr(spec.model, "_coerce_statistics", coerce)
    if benchmark == "libero":
        builder = build_payload_builder(spec.metadata["model_type"])
        payload = build_rpc_payload(builder, {
            "images": images,
            "instruction": "pick up the cube",
            "state_raw": state_raw,
        }, {}, return_action_chunk=True)
    else:
        # Start with the encoded WidowX request; its client-side euler conversion
        # depends on optional transforms3d, which the policy server does not need.
        payload = {
            "images": [np.zeros((256, 256, 3), dtype=np.uint8)],
            "instructions": ["pick up the cube"],
            "state": np.array([0, 0, 0, 0, 0, 0, 0, 0.5], dtype=np.float32),
            "cfg_scale": 1.5,
            "return_action_chunk": True,
        }

    actions = _predict(_rpc_server(spec, path), payload)

    coerce.assert_called_once_with(stats)
    steps = execute_steps if truncate else full_steps
    np.testing.assert_array_equal(actions, np.repeat(3.0 + np.arange(steps)[:, None] / 16, 7, axis=1))
    params = tuple(inspect.signature(spec.model.predict_action).parameters.values())
    assert tuple(param.name for param in params[:4]) == ("images", "instructions", "state", "dataset_stats")
    assert tuple(param.kind for param in params[4:]) == ((inspect.Parameter.VAR_KEYWORD,) if truncate else ())
    if benchmark == "simplerenv":
        assert ("dropped unsupported kwarg 'cfg_scale'" in caplog.text) == (not truncate)
