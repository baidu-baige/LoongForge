# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Phase-2 conversions and loopback RPC; no model weights, Robot, or real endpoint."""

from __future__ import annotations

import asyncio
import importlib.util
import threading
import time
import unittest
from unittest.mock import Mock, patch

CONTROL_AVAILABLE = importlib.util.find_spec("lerobot") is not None

if CONTROL_AVAILABLE:
    import numpy as np
    import socket
    import torch
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.utils import make_robot_action, prepare_observation_for_inference
    from loongforge.evaluation.embodied.protocol import PROTOCOL_VERSION
    from loongforge.evaluation.embodied.servers.loongforge_policy import GenericPredictActionPolicy
    from loongforge.evaluation.embodied.transport import msgpack_numpy
    from loongforge.evaluation.embodied.transport.rpc_server import PolicyServer
    from websockets.asyncio.server import serve

    from lerobot_policy_loongforge.configuration_loongforge import LoongForgeConfig
    from lerobot_policy_loongforge.conversion import observation_to_payload, response_to_action
    from lerobot_policy_loongforge.modeling_loongforge import LoongForgePolicy


def unverified_config(**kwargs):
    return LoongForgeConfig(**({
        "port": 10093,
        "camera_keys": ["observation.images.front"],
        "input_features": {
            "observation.state": PolicyFeature(FeatureType.STATE, (6,)),
            "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 8, 16)),
        },
    } | kwargs))


def synthetic_config(**kwargs):
    """All limits and checkpoint flag below are synthetic test declarations only."""
    config = unverified_config(**kwargs)
    for name in config.action_feature_names[:-1]:
        config.action_limits[name] = [-90.0, 90.0]
    config.checkpoint_contract_verified = True
    return config


def native_batch(config, task="pick the test block"):
    raw = {"observation.state": np.array([-11, 22, -33, 44, -55, 66], dtype=np.float32)}
    for index, key in enumerate(config.camera_keys):
        _, height, width = config.input_features[key].shape
        raw[key] = ((np.arange(height * width * 3).reshape(height, width, 3) + index * 17) % 256).astype(np.uint8)
    reference = {key: value.copy() for key, value in raw.items()}
    batch = prepare_observation_for_inference(raw, torch.device("cpu"), task=task, robot_type="so101_follower")
    return batch, reference


def success_response(actions=None):
    if actions is None:
        actions = np.array([[10, 20, 30, 40, 50, 60]], dtype=np.float32)
    return {
        "status": "ok", "ok": True, "type": "inference_result", "request_id": "1",
        "data": {"actions": actions, "request_id": "model-episode-step"},
    }


class FakePolicy:
    """A deterministic response producer, not a model or hardware controller."""

    def __init__(self, actions=None, error=None, gate=None):
        self.calls = []
        self.resets = []
        self.actions = actions
        self.error = error
        self.gate = gate

    def reset(self, episode_id):
        self.resets.append(episode_id)
        return {"episode_id": episode_id}

    def predict_action(self, **payload):
        self.calls.append(payload)
        if self.gate is not None and not self.gate.wait(timeout=5):
            raise TimeoutError("test gate was not released")
        if self.error is not None:
            raise self.error
        return success_response(self.actions)["data"]


class LoopbackServer:
    """Manage the native RPC handler on an ephemeral loopback port for tests only."""

    def __init__(self, policy, mutate=None, metadata=None, handler=None):
        self.handler = handler
        self.ready = threading.Event()
        self.errors = []
        self.port = None
        self.loop = None
        self.stop = None
        self.thread = threading.Thread(target=self._thread_main, daemon=True)
        # Fault injection is confined to a test subclass; the native handler,
        # codec, routing and success/error envelope remain the original code.
        class Router(PolicyServer):
            def _route_message(self, message):
                response = super()._route_message(message)
                return mutate(response) if mutate is not None else response
        self.router = Router(policy, metadata=metadata or {"protocol_version": PROTOCOL_VERSION, "action_dim": 6})

    async def _run(self):
        self.loop = asyncio.get_running_loop()
        self.stop = asyncio.Event()
        handler = self.handler or self.router._handler
        async with serve(handler, "127.0.0.1", 0, compression=None, ping_interval=None) as server:
            self.port = server.sockets[0].getsockname()[1]
            self.ready.set()
            await self.stop.wait()

    def _thread_main(self):
        try:
            asyncio.run(self._run())
        except BaseException as exc:
            self.errors.append(exc)
            self.ready.set()

    def __enter__(self):
        self.thread.start()
        if not self.ready.wait(timeout=5):
            raise RuntimeError("loopback test server did not start")
        if self.errors:
            raise self.errors[0]
        return self

    def __exit__(self, *args):
        self.loop.call_soon_threadsafe(self.stop.set)
        self.thread.join(timeout=7)
        if self.thread.is_alive():
            raise RuntimeError("loopback test server did not stop")
        if self.errors:
            raise self.errors[0]


@unittest.skipUnless(CONTROL_AVAILABLE, "install the locked control extra for phase-2 acceptance")
class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.config = synthetic_config()
        self.batch, self.reference = native_batch(self.config)

    def payload(self):
        return observation_to_payload(self.batch, self.config, "test-episode", 3)

    def test_native_rgb_roundtrip_all_uint8_values(self):
        payload = self.payload()
        np.testing.assert_array_equal(payload["images"][0], self.reference["observation.images.front"])
        self.assertEqual(payload["images"][0].dtype, np.uint8)
        self.assertTrue(payload["images"][0].flags.c_contiguous)
        self.assertEqual(len(np.unique(payload["images"][0])), 256)
        self.assertEqual(self.batch["observation.images.front"].shape, (1, 3, 8, 16))

    def test_state_task_episode_and_cache_contract(self):
        payload = self.payload()
        np.testing.assert_array_equal(payload["state"], self.reference["observation.state"])
        self.assertEqual(payload["state"].shape, (6,))
        self.assertEqual(payload["state"].dtype, np.float32)
        self.assertEqual(payload["instructions"], ["pick the test block"])
        self.assertEqual(payload["episode_id"], "test-episode")
        self.assertEqual(payload["episode_step"], 3)
        self.assertIs(payload["return_action_chunk"], False)
        self.assertIs(payload["disable_action_cache"], False)
        self.assertNotIn("dataset_stats", payload)

    def test_camera_order_not_dictionary_order(self):
        wrist = "observation.images.wrist"
        self.config.input_features[wrist] = PolicyFeature(FeatureType.VISUAL, (3, 4, 5))
        self.config.camera_keys = [wrist, "observation.images.front"]
        self.batch, self.reference = native_batch(self.config)
        self.batch = dict(reversed(list(self.batch.items())))
        payload = self.payload()
        for index, key in enumerate(self.config.camera_keys):
            np.testing.assert_array_equal(payload["images"][index], self.reference[key])

    def test_string_and_one_item_task_batch(self):
        for task in ("  keep task spaces  ", ["one task"], ("one task",)):
            self.batch["task"] = task
            expected = task if isinstance(task, str) else task[0]
            self.assertEqual(self.payload()["instructions"], [expected])

    def test_invalid_tasks(self):
        for task in (None, "", "   ", [], ["a", "b"], [None], 3, True):
            with self.subTest(task=task), self.assertRaisesRegex(ValueError, "task"):
                self.batch["task"] = task
                self.payload()

    def test_missing_or_extra_features(self):
        for key in ("observation.state", "observation.images.front"):
            batch = self.batch.copy()
            del batch[key]
            with self.assertRaisesRegex(ValueError, "features"):
                observation_to_payload(batch, self.config, "episode", 0)
        batch = {**self.batch, "observation.images.unconfigured": self.batch["observation.images.front"]}
        with self.assertRaisesRegex(ValueError, "features"):
            observation_to_payload(batch, self.config, "episode", 0)

    def test_invalid_state_shapes_and_types(self):
        for state in (torch.zeros(6), torch.zeros(2, 6), torch.zeros(1, 7), torch.zeros(1, 1, 6),
                      torch.zeros(1, 6, dtype=torch.int64), torch.zeros(1, 6, dtype=torch.bool), np.zeros((1, 6))):
            with self.subTest(shape=state.shape), self.assertRaises(ValueError):
                self.batch["observation.state"] = state
                self.payload()

    def test_non_cpu_and_sparse_tensors_rejected_without_gpu(self):
        for state in (torch.zeros(1, 6, device="meta"), torch.zeros(1, 6).to_sparse()):
            self.batch["observation.state"] = state
            with self.assertRaisesRegex(ValueError, "strided.*CPU"):
                self.payload()

    def test_float_state_conversion_does_not_normalize(self):
        state = torch.tensor([[1.25, -2.5, 3.75, -4.25, 5.5, 66]], dtype=torch.float64)
        self.batch["observation.state"] = state
        np.testing.assert_array_equal(self.payload()["state"], state.numpy()[0].astype(np.float32))

    def test_state_nonfinite_and_float32_overflow(self):
        for value in (float("nan"), float("inf"), -float("inf"), 1e300):
            self.batch["observation.state"] = torch.tensor([[value, 0, 0, 0, 0, 50]], dtype=torch.float64)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                self.payload()

    def test_state_gripper_must_use_zero_to_one_hundred_range(self):
        for value in (-0.1, 100.1, -1e-50, 100 + 1e-9):
            self.batch["observation.state"] = torch.tensor([[0, 0, 0, 0, 0, value]], dtype=torch.float64)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "state gripper"):
                self.payload()

    def test_invalid_image_shapes_and_types(self):
        for image in (torch.zeros(8, 16, 3), torch.zeros(1, 8, 16, 3), torch.zeros(2, 3, 8, 16),
                      torch.zeros(1, 3, 4, 5), torch.zeros(1, 3, 8, 16, dtype=torch.uint8)):
            with self.subTest(shape=image.shape), self.assertRaises(ValueError):
                self.batch["observation.images.front"] = image
                self.payload()

    def test_invalid_image_range_and_nonfinite(self):
        for value in (-0.01, 1.01, float("nan"), float("inf")):
            self.batch["observation.images.front"] = torch.full((1, 3, 8, 16), value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.payload()

    def test_noncontiguous_input_is_owned_and_unmodified(self):
        image = self.batch["observation.images.front"]
        self.batch["observation.images.front"] = image.transpose(2, 3).contiguous().transpose(2, 3)
        self.assertFalse(self.batch["observation.images.front"].is_contiguous())
        before = self.batch["observation.images.front"].clone()
        payload = self.payload()
        payload["state"][:] = 0
        payload["images"][0][:] = 0
        np.testing.assert_array_equal(self.batch["observation.state"].numpy()[0], self.reference["observation.state"])
        self.assertTrue(torch.equal(before, self.batch["observation.images.front"]))

    def test_action_order_dtype_shape_and_no_normalization(self):
        response = success_response()
        action = response_to_action(response, self.config)
        self.assertEqual(action.shape, (1, 6))
        self.assertEqual(action.dtype, torch.float32)
        self.assertEqual(action.device.type, "cpu")
        np.testing.assert_array_equal(action.numpy(), response["data"]["actions"])
        named = make_robot_action(action, {"action": {"names": self.config.action_feature_names}})
        self.assertEqual(list(named), self.config.action_feature_names)
        self.assertEqual(list(named.values()), [10, 20, 30, 40, 50, 60])
        self.assertFalse(action.requires_grad)

    def test_readonly_wire_array_is_copied(self):
        response = msgpack_numpy.unpackb(msgpack_numpy.packb(success_response()))
        self.assertFalse(response["data"]["actions"].flags.writeable)
        action = response_to_action(response, self.config)
        action[0, 0] = 1
        self.assertEqual(response["data"]["actions"][0, 0], 10)

    def test_action_limits_inclusive_and_no_clipping(self):
        action = np.array([[-90, 90, -90, 90, 0, 100]], dtype=np.float32)
        np.testing.assert_array_equal(response_to_action(success_response(action), self.config).numpy(), action)
        for index, name in enumerate(self.config.action_feature_names):
            for value in (-90.1, 90.1) if index < 5 else (-0.1, 100.1):
                invalid = success_response()["data"]["actions"].copy()
                invalid[0, index] = value
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    response_to_action(success_response(invalid), self.config)

    def test_limit_comparison_does_not_round_configured_bounds(self):
        self.config.action_limits["shoulder_pan.pos"] = [0, 0.99999999]
        action = success_response()["data"]["actions"].copy()
        action[0, 0] = 1
        with self.assertRaisesRegex(ValueError, "shoulder_pan"):
            response_to_action(success_response(action), self.config)

    def test_invalid_actions_not_coerced_trimmed_or_queued(self):
        for actions in (np.zeros((0, 6), dtype=np.float32), np.zeros(6, dtype=np.float32),
                        np.zeros((2, 6), dtype=np.float32), np.zeros((1, 7), dtype=np.float32),
                        np.zeros((1, 1, 6), dtype=np.float32), np.zeros((1, 6), dtype=np.float64),
                        np.zeros((1, 6), dtype=np.int64), [[0] * 6], None):
            response = success_response()
            response["data"]["actions"] = actions
            with self.subTest(actions=type(actions).__name__), self.assertRaisesRegex(ValueError, "float32"):
                response_to_action(response, self.config)

    def test_nonfinite_actions(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            actions = success_response()["data"]["actions"].copy()
            actions[0, 0] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                response_to_action(success_response(actions), self.config)

    def test_missing_actions_and_bad_envelopes(self):
        responses = [None, [], {}, {"status": "ok", "ok": False}, {"status": "error", "ok": True},
                     {"status": "ok", "ok": 1}, {"status": "ok", "ok": True, "type": "pong", "data": {}},
                     {"status": "ok", "ok": True, "type": "inference_result", "data": None}]
        for response in responses:
            with self.subTest(response=response), self.assertRaises(RuntimeError):
                response_to_action(response, self.config)
        response = success_response()
        del response["data"]["actions"]
        with self.assertRaises(ValueError):
            response_to_action(response, self.config)


@unittest.skipUnless(CONTROL_AVAILABLE, "install the locked control extra for phase-2 acceptance")
class PolicyRpcTests(unittest.TestCase):
    def test_pinned_checkpoint_no_joint_table(self):
        digest = 'a' * 64
        meta = dict(checkpoint_sha256=digest, random_init=False, action_dim=6)
        for changes, expected in [({}, 'ok'), ({'checkpoint_sha256': 'b' * 64}, 'mismatch'),
                                  ({'random_init': True}, 'mismatch'), ({'action_dim': 7}, 'mismatch')]:
            fake = FakePolicy()
            with self.subTest(changes=changes), LoopbackServer(fake, metadata=meta | changes) as server:
                cfg = unverified_config(port=server.port, expected_checkpoint_sha256=digest)
                policy = LoongForgePolicy(cfg)
                try:
                    batch, _ = native_batch(cfg)
                    if expected == 'ok':
                        self.assertEqual(policy.select_action(batch).tolist(), [[10, 20, 30, 40, 50, 60]])
                        cfg.action_limits['shoulder_pan.pos'] = [-5, 5]
                        with self.assertRaisesRegex(ValueError, 'shoulder_pan.pos'):
                            policy.select_action(batch)
                    else:
                        with self.assertRaisesRegex(ValueError, 'mismatch'):
                            policy.select_action(batch)
                        self.assertFalse(fake.calls)
                finally:
                    policy.close()

    def test_loading_and_reset_do_not_connect(self):
        with patch("lerobot_policy_loongforge.modeling_loongforge.PolicyClient") as factory:
            policy = LoongForgePolicy(synthetic_config())
            policy.reset()
            policy.close()
            factory.assert_not_called()

    def test_unverified_config_rejected_before_network(self):
        with patch("lerobot_policy_loongforge.modeling_loongforge.PolicyClient") as factory:
            policy = LoongForgePolicy(unverified_config())
            with self.assertRaisesRegex(ValueError, "unconfirmed action limit"):
                policy.select_action({})
            self.assertTrue(policy._closed)
            factory.assert_not_called()

    def test_unverified_checkpoint_rejected_with_all_limits_declared(self):
        config = synthetic_config()
        config.checkpoint_contract_verified = False
        with patch("lerobot_policy_loongforge.modeling_loongforge.PolicyClient") as factory:
            policy = LoongForgePolicy(config)
            batch, _ = native_batch(config)
            with self.assertRaisesRegex(ValueError, "checkpoint contract"):
                policy.select_action(batch)
            factory.assert_not_called()

    def test_invalid_observation_rejected_before_network(self):
        with patch("lerobot_policy_loongforge.modeling_loongforge.PolicyClient") as factory:
            policy = LoongForgePolicy(synthetic_config())
            with self.assertRaisesRegex(ValueError, "features"):
                policy.select_action({})
            self.assertEqual(policy.episode_step, 0)
            factory.assert_not_called()

    def test_native_client_receives_configured_timeouts(self):
        config = synthetic_config(connect_timeout_s=0.4, request_timeout_s=0.2)
        client = Mock()
        client.request.return_value = success_response()
        with patch("lerobot_policy_loongforge.modeling_loongforge.PolicyClient", return_value=client) as factory:
            policy = LoongForgePolicy(config)
            batch, _ = native_batch(config)
            policy.select_action(batch)
            factory.assert_called_once_with(host=config.host, port=config.port, timeout=0.4)
            self.assertEqual(client.request.call_args.args[0], "infer")
            self.assertEqual(client.request.call_args.kwargs, {"timeout": 0.2})
            policy.close()
            policy.close()
            client.close.assert_called_once()

    def test_exception_latches_closed_and_reset_cannot_reopen(self):
        for error in (TimeoutError("test timeout"), RuntimeError("request_id mismatch"), KeyboardInterrupt()):
            client = Mock()
            client.request.side_effect = error
            with self.subTest(error=type(error).__name__), patch(
                "lerobot_policy_loongforge.modeling_loongforge.PolicyClient", return_value=client,
            ) as factory:
                config = synthetic_config()
                policy = LoongForgePolicy(config)
                batch, _ = native_batch(config)
                with self.assertRaises(type(error)):
                    policy.select_action(batch)
                self.assertEqual(policy.episode_step, 0)
                self.assertTrue(policy._closed)
                self.assertIsNone(policy._client)
                policy.reset()
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    policy.select_action(batch)
                client.request.assert_called_once()
                client.close.assert_called_once()
                factory.assert_called_once()

    def test_close_failure_does_not_mask_inference_error(self):
        client = Mock()
        client.request.side_effect = TimeoutError("original timeout")
        client.close.side_effect = RuntimeError("test close failure")
        config = synthetic_config()
        with patch("lerobot_policy_loongforge.modeling_loongforge.PolicyClient", return_value=client):
            with self.assertLogs("lerobot_policy_loongforge.modeling_loongforge", level="WARNING"):
                policy = LoongForgePolicy(config)
                batch, _ = native_batch(config)
                with self.assertRaisesRegex(TimeoutError, "original timeout"):
                    policy.select_action(batch)

    def test_invalid_reply_closes_no_action_no_step(self):
        client = Mock()
        client.request.return_value = success_response(np.full((1, 6), np.nan, dtype=np.float32))
        config = synthetic_config()
        with patch("lerobot_policy_loongforge.modeling_loongforge.PolicyClient", return_value=client):
            policy = LoongForgePolicy(config)
            batch, _ = native_batch(config)
            with self.assertRaises(ValueError):
                policy.select_action(batch)
            self.assertEqual(policy.episode_step, 0)
            client.close.assert_called_once()

    def test_additional_inference_options_rejected(self):
        policy = LoongForgePolicy(synthetic_config())
        with self.assertRaisesRegex(ValueError, "additional inference"):
            policy.select_action({}, noise="not supported")

    def test_in_episode_task_switching_resets_before_second_infer(self):
        client = Mock()
        config = synthetic_config(use_infer_timeout=False)
        with patch("lerobot_policy_loongforge.modeling_loongforge.PolicyClient", return_value=client):
            policy = LoongForgePolicy(config)
            episode = policy.episode_id
            client.request.side_effect = [
                success_response(),
                {"status": "ok", "ok": True, "type": "reset", "data": {"episode_id": episode}},
                success_response(),
            ]
            batch, _ = native_batch(config)
            policy.select_action(batch)
            batch["task"] = "a different task"
            policy.select_action(batch)
            self.assertEqual(policy.episode_step, 2)
            self.assertEqual(policy.episode_id, episode)
            self.assertEqual([call.args[0] for call in client.request.call_args_list], ["infer", "reset", "infer"])
            self.assertEqual([call.kwargs['timeout'] for call in client.request.call_args_list],
                             [None, config.request_timeout_s, None])
            self.assertEqual(client.request.call_args_list[1].args[1], {"episode_id": episode})
            policy.close()
            client.close.assert_called_once()

    def test_loopback_native_client_handler_and_wire_payload(self):
        fake = FakePolicy()
        with LoopbackServer(fake) as server:
            config = synthetic_config(port=server.port)
            policy = LoongForgePolicy(config)
            self.addCleanup(policy.close)
            batch, reference = native_batch(config)
            try:
                first = policy.select_action(batch)
                second = policy.select_action(batch)
                self.assertEqual(policy.episode_step, 2)
                self.assertEqual(policy.count_queued_actions(), 0)
                self.assertEqual([call["episode_step"] for call in fake.calls], [0, 1])
                np.testing.assert_array_equal(first.numpy(), success_response()["data"]["actions"])
                self.assertTrue(torch.equal(first, second))
                np.testing.assert_array_equal(fake.calls[0]["state"], reference["observation.state"])
                np.testing.assert_array_equal(fake.calls[0]["images"][0], reference["observation.images.front"])
                self.assertEqual(fake.calls[0]["instructions"], [batch["task"]])
                self.assertEqual(policy._client._request_seq, 2)
            finally:
                policy.close()

    def test_native_generic_policy_wraps_views_once_and_leaves_model_stats_server_side(self):
        class Model:
            def predict_action(self, images, instructions, state=None, dataset_stats=None, **kwargs):
                self.received = {"images": images, "instructions": instructions,
                                 "state": state, "dataset_stats": dataset_stats, **kwargs}
                return success_response()["data"]["actions"]
        model = Model()
        generic = GenericPredictActionPolicy(model, metadata={"action_dim": 6}, action_dim=6)
        with LoopbackServer(generic) as server:
            config = synthetic_config(port=server.port)
            policy = LoongForgePolicy(config)
            batch, reference = native_batch(config)
            try:
                action = policy.select_action(batch)
                np.testing.assert_array_equal(action.numpy(), success_response()["data"]["actions"])
                self.assertEqual(len(model.received["images"]), 1)
                self.assertEqual(len(model.received["images"][0]), 1)
                np.testing.assert_array_equal(model.received["images"][0][0], reference["observation.images.front"])
                self.assertIn("dataset_stats", model.received)
                self.assertIsNone(model.received["dataset_stats"])
            finally:
                policy.close()

    def test_loopback_native_service_error(self):
        with LoopbackServer(FakePolicy(error=ValueError("test model failure"))) as server:
            config = synthetic_config(port=server.port)
            policy = LoongForgePolicy(config)
            batch, _ = native_batch(config)
            with self.assertLogs("loongforge.evaluation.embodied.transport.rpc_server", level="ERROR"):
                with self.assertRaisesRegex(RuntimeError, "test model failure"):
                    policy.select_action(batch)
            self.assertTrue(policy._closed)
            self.assertEqual(policy.episode_step, 0)

    def test_loopback_request_id_mismatch_is_not_inner_model_id(self):
        def wrong_id(response):
            response["request_id"] = "late-or-different-request"
            return response
        with LoopbackServer(FakePolicy(), mutate=wrong_id) as server:
            config = synthetic_config(port=server.port)
            policy = LoongForgePolicy(config)
            batch, _ = native_batch(config)
            with self.assertRaisesRegex(RuntimeError, "request_id mismatch"):
                policy.select_action(batch)
            self.assertTrue(policy._closed)
            self.assertEqual(policy.episode_step, 0)

    def test_unbounded_infer_accepts_reply_after_three_seconds(self):
        class SlowPolicy(FakePolicy):
            def predict_action(self, **payload):
                time.sleep(3.2)  # Begin the delay only after the request reaches the server.
                return super().predict_action(**payload)

        with LoopbackServer(SlowPolicy()) as server:
            config = synthetic_config(port=server.port, request_timeout_s=3.0, use_infer_timeout=False)
            policy = LoongForgePolicy(config)
            try:
                batch, _ = native_batch(config)
                action = policy.select_action(batch)
                np.testing.assert_array_equal(action.numpy(), success_response()["data"]["actions"])
                self.assertEqual(policy.episode_step, 1)
            finally:
                policy.close()

    def test_loopback_timeout_no_retry_or_late_action(self):
        gate = threading.Event()
        fake = FakePolicy(gate=gate)
        with LoopbackServer(fake) as server:
            config = synthetic_config(port=server.port, request_timeout_s=0.1)
            policy = LoongForgePolicy(config)
            batch, _ = native_batch(config)
            started = time.monotonic()
            try:
                with self.assertRaises(TimeoutError):
                    policy.select_action(batch)
                self.assertLess(time.monotonic() - started, 2.0)
                self.assertTrue(policy._closed)
                self.assertEqual(policy.episode_step, 0)
                gate.set()
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    policy.select_action(batch)
                self.assertEqual(len(fake.calls), 1)
            finally:
                gate.set()
                policy.close()

    def test_loopback_invalid_actions_close_without_returning_or_retrying(self):
        variants = (np.zeros((0, 6), dtype=np.float32), np.zeros((1, 7), dtype=np.float32),
                    np.zeros((2, 6), dtype=np.float32), np.zeros((1, 6), dtype=np.float64),
                    np.full((1, 6), np.inf, dtype=np.float32), np.full((1, 6), 101, dtype=np.float32))
        for actions in variants:
            with self.subTest(shape=actions.shape, dtype=actions.dtype), LoopbackServer(FakePolicy(actions)) as server:
                config = synthetic_config(port=server.port)
                policy = LoongForgePolicy(config)
                batch, _ = native_batch(config)
                with self.assertRaises(ValueError):
                    policy.select_action(batch)
                self.assertTrue(policy._closed)
                self.assertEqual(policy.episode_step, 0)
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    policy.select_action(batch)

    def test_loopback_missing_success_data(self):
        def missing_data(response):
            del response["data"]
            return response
        with LoopbackServer(FakePolicy(), mutate=missing_data) as server:
            config = synthetic_config(port=server.port)
            policy = LoongForgePolicy(config)
            batch, _ = native_batch(config)
            with self.assertRaisesRegex(RuntimeError, "inference_result data"):
                policy.select_action(batch)
            self.assertTrue(policy._closed)

    def test_loopback_text_error_frame(self):
        async def error_handler(connection):
            await connection.send(msgpack_numpy.packb({"protocol_version": PROTOCOL_VERSION}))
            await connection.recv()
            await connection.send("synthetic server traceback")
            await connection.wait_closed()
        with LoopbackServer(FakePolicy(), handler=error_handler) as server:
            config = synthetic_config(port=server.port)
            policy = LoongForgePolicy(config)
            batch, _ = native_batch(config)
            with self.assertRaisesRegex(RuntimeError, "synthetic server traceback"):
                policy.select_action(batch)
            self.assertTrue(policy._closed)

    def test_loopback_metadata_timeout(self):
        async def no_metadata(connection):
            await connection.wait_closed()
        fake = FakePolicy()
        with LoopbackServer(fake, handler=no_metadata) as server:
            config = synthetic_config(port=server.port, connect_timeout_s=0.1)
            policy = LoongForgePolicy(config)
            batch, _ = native_batch(config)
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                policy.select_action(batch)
            self.assertLess(time.monotonic() - started, 2.0)
            self.assertTrue(policy._closed)
            self.assertEqual(fake.calls, [])

    def test_loopback_connection_refusal_times_out(self):
        # Reserve a local port without listening; never probe an external endpoint.
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            config = synthetic_config(port=reserved.getsockname()[1], connect_timeout_s=0.1)
            policy = LoongForgePolicy(config)
            batch, _ = native_batch(config)
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                policy.select_action(batch)
            self.assertLess(time.monotonic() - started, 2.0)
            self.assertTrue(policy._closed)

    def test_loopback_protocol_version_rejected(self):
        with LoopbackServer(FakePolicy(), metadata={"protocol_version": "unsupported"}) as server:
            config = synthetic_config(port=server.port)
            policy = LoongForgePolicy(config)
            batch, _ = native_batch(config)
            with self.assertRaisesRegex(RuntimeError, "protocol_version mismatch"):
                policy.select_action(batch)
            self.assertTrue(policy._closed)


if __name__ == "__main__":
    unittest.main()
