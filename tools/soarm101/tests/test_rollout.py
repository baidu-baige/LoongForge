# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Phase-3 native sync/rollout integration with software-only robot and loopback RPC.

These tests invoke LeRobot's real inference, strategy, and dispatch entry points.
They never build a hardware context, load weights, or contact an external service.
Native sync stop/strategy teardown do not own policy.close(); tests explicitly do.
"""

from __future__ import annotations

import threading
import unittest
from unittest.mock import patch

from test_rpc import CONTROL_AVAILABLE, LoopbackServer, native_batch, synthetic_config

if CONTROL_AVAILABLE:
    import numpy as np
    import torch
    from lerobot.inference.sync import SyncInferenceEngine
    from lerobot.processor import make_default_processors, transition_to_robot_action
    from lerobot.robots import Robot
    from lerobot.robots.so_follower import SO101FollowerConfig
    from lerobot.rollout.configs import BaseStrategyConfig, RolloutConfig
    from lerobot.rollout.context import (
        DatasetContext,
        HardwareContext,
        PolicyContext,
        ProcessorContext,
        RolloutContext,
        RuntimeContext,
        _align_to_checkpoint_order,
        _assert_state_matches_action_order,
    )
    from lerobot.rollout.robot_wrapper import ThreadSafeRobot
    from lerobot.rollout.strategies.base import BaseStrategy
    from lerobot.rollout.strategies.core import send_next_action
    from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

    from lerobot_policy_loongforge.modeling_loongforge import LoongForgePolicy
    from lerobot_policy_loongforge.processor_loongforge import make_loongforge_pre_post_processors

    class SoftwareRobot(Robot):
        """In-memory Robot implementing the native ABC without constructing any driver.

        Deliberately bypass Robot.__init__: even calibration file lookup is unnecessary.
        The SO101 configuration is a declaration only; no SO101 robot is instantiated.
        """

        config_class = SO101FollowerConfig
        name = "so101_follower"

        def __init__(self, config, reference, joint_names, events):
            self.config = config
            self.id = config.id
            self.robot_type = self.name
            self.cameras = {}
            self._connected = False
            self.connect_count = 0
            self.disconnect_count = 0
            self.observation_count = 0
            self.actions = []
            self.on_send = None
            self.events = events
            # Neither state flattening nor action labeling may follow this permutation.
            self.hardware_order = [joint_names[index] for index in (2, 5, 0, 4, 1, 3)]
            state = dict(zip(joint_names, reference["observation.state"].tolist(), strict=True))
            self._observation = {key: state[key] for key in self.hardware_order}
            self._observation["front"] = reference["observation.images.front"].copy()

        @property
        def action_features(self):
            return dict.fromkeys(self.hardware_order, float)

        @property
        def observation_features(self):
            return {**self.action_features, "front": self._observation["front"].shape}

        @property
        def is_connected(self):
            return self._connected

        @property
        def is_calibrated(self):
            return True

        def connect(self, calibrate=True):
            self.connect_count += 1
            self._connected = True

        def calibrate(self):
            pass

        def configure(self):
            pass

        def get_observation(self):
            if not self.is_connected:
                raise RuntimeError("software robot is disconnected")
            self.observation_count += 1
            return {key: value.copy() if isinstance(value, np.ndarray) else value
                    for key, value in self._observation.items()}

        def send_action(self, action):
            if not self.is_connected:
                raise RuntimeError("software robot is disconnected")
            if set(action) != set(self.action_features):
                raise ValueError("software robot requires every joint")
            owned = dict(action)
            self.actions.append(owned)
            self.events.append({"kind": "send", "action": owned})
            if self.on_send is not None:
                self.on_send()
            return owned.copy()

        def disconnect(self):
            self.disconnect_count += 1
            self._connected = False

    class RolloutService:
        """Single-action deterministic RPC fixture, not a chunk-cache implementation."""

        def __init__(self):
            self.calls = []
            self.resets = []
            self.events = []
            self.on_reset = None
            self.error_on_call = None

        def predict_action(self, **payload):
            self.calls.append(payload)
            self.events.append({"kind": "infer", "episode_id": payload["episode_id"],
                                "episode_step": payload["episode_step"],
                                "task": payload["instructions"][0]})
            if len(self.calls) == self.error_on_call:
                raise ValueError("synthetic rollout inference failure")
            actions = np.array([[10, 20, 30, 40, 50, 60]], dtype=np.float32) + len(self.calls)
            return {"actions": actions, "episode_id": payload["episode_id"],
                    "request_id": "synthetic-model-id-not-transport-id"}

        def reset(self, episode_id):
            self.resets.append(episode_id)
            self.events.append({"kind": "reset", "episode_id": episode_id})
            if self.on_reset is not None:
                self.on_reset(episode_id)
            return {"episode_id": episode_id}


@unittest.skipUnless(CONTROL_AVAILABLE, "install the locked control extra for phase-3 native acceptance")
class NativeRolloutTests(unittest.TestCase):
    def make_context(self, service, port, *, multiplier=1):
        """Manually assemble the real native context, never call its hardware builder."""
        config = synthetic_config(port=port)
        batch, reference = native_batch(config)
        policy = LoongForgePolicy(config)
        self.addCleanup(policy.close)
        robot_config = SO101FollowerConfig(port="software-only-no-device", id="software-only")
        robot = SoftwareRobot(robot_config, reference, config.action_feature_names, service.events)
        robot.connect()
        self.addCleanup(robot.disconnect)
        wrapper = ThreadSafeRobot(robot)
        action_hw = _align_to_checkpoint_order(robot.action_features, config.action_feature_names, what="action")
        observation_hw = _align_to_checkpoint_order(robot.observation_features, config.action_feature_names, what="state")
        features = {**hw_to_dataset_features(action_hw, "action"),
                    **hw_to_dataset_features(observation_hw, "observation")}
        ordered_keys = list(action_hw)
        _assert_state_matches_action_order(features, ordered_keys)
        preprocessor, postprocessor = make_loongforge_pre_post_processors(config)
        engine = SyncInferenceEngine(
            policy=policy, preprocessor=preprocessor, postprocessor=postprocessor,
            dataset_features=features, ordered_action_keys=ordered_keys, task=batch["task"],
            device="cpu", robot_type=robot.robot_type,
        )
        cfg = RolloutConfig(
            robot=robot_config, policy=config, strategy=BaseStrategyConfig(), task=batch["task"],
            device="cpu", fps=100, duration=2, status_interval_s=0,
            interpolation_multiplier=multiplier, return_to_initial_position=False,
            use_torch_compile=False, display_data=False, tf32=None,
        )
        ctx = RolloutContext(
            runtime=RuntimeContext(cfg=cfg, shutdown_event=threading.Event()),
            hardware=HardwareContext(robot_wrapper=wrapper, teleop=None),
            policy=PolicyContext(policy, preprocessor, postprocessor, engine),
            processors=ProcessorContext(*make_default_processors()),
            data=DatasetContext(dataset=None, dataset_features=features,
                                hw_features=hw_to_dataset_features(observation_hw, "observation"),
                                ordered_action_keys=ordered_keys),
        )
        return ctx, robot, reference

    def setup_strategy(self, ctx):
        strategy = BaseStrategy(ctx.runtime.cfg.strategy)
        # Registered before assertions so assertion failures still disconnect the fake.
        self.addCleanup(strategy.teardown, ctx)
        strategy.setup(ctx)
        return strategy

    def tick(self, ctx, strategy):
        obs = ctx.hardware.robot_wrapper.get_observation()
        processed = ctx.processors.robot_observation_processor(obs)
        return send_next_action(processed, obs, ctx, strategy._require_interpolator())

    def test_software_robot_and_native_base_loop_do_not_construct_hardware_or_load_weights(self):
        service = RolloutService()
        with LoopbackServer(service) as server, \
                patch("lerobot.rollout.context.make_robot_from_config", side_effect=AssertionError("hardware factory called")) as robots, \
                patch("lerobot.rollout.context.make_teleoperator_from_config", side_effect=AssertionError("teleop factory called")) as teleops, \
                patch("lerobot.rollout.context._load_pretrained_policy", side_effect=AssertionError("weights loader called")) as weights:
            ctx, robot, _ = self.make_context(service, server.port)
            strategy = self.setup_strategy(ctx)
            self.assertIsInstance(robot, Robot)
            self.assertIsNone(ctx.policy.policy._client)
            self.assertEqual(service.calls, [])
            self.assertEqual(service.resets, [])
            robot.on_send = lambda: ctx.runtime.shutdown_event.set() if len(robot.actions) == 3 else None
            strategy.run(ctx)
            self.assertEqual(len(robot.actions), 3)
            self.assertEqual([call["episode_step"] for call in service.calls], [0, 1, 2])
            self.assertEqual(robot.connect_count, 1)
            self.assertEqual(robot.cameras, {})
            self.assertFalse(hasattr(robot, "bus"))
            robots.assert_not_called()
            teleops.assert_not_called()
            weights.assert_not_called()
            strategy.teardown(ctx)
            self.assertFalse(robot.is_connected)
            # Baseline native teardown stops the engine, not its bridge transport.
            self.assertFalse(ctx.policy.policy._closed)
            self.assertIsNotNone(ctx.policy.policy._client)
            ctx.policy.policy.close()

    def test_sync_engine_none_and_initial_reset_are_network_free(self):
        service = RolloutService()
        with LoopbackServer(service) as server:
            ctx, _, _ = self.make_context(service, server.port)
            engine = ctx.policy.inference
            with patch.object(ctx.policy.preprocessor, "reset", wraps=ctx.policy.preprocessor.reset) as pre_reset, \
                    patch.object(ctx.policy.postprocessor, "reset", wraps=ctx.policy.postprocessor.reset) as post_reset:
                engine.start()
                engine.reset()
                self.assertIsNone(engine.get_action(None))
                pre_reset.assert_called_once()
                post_reset.assert_called_once()
            self.assertIsNone(ctx.policy.policy._client)
            self.assertEqual(service.events, [])

    def test_native_frame_sync_pipeline_and_dispatch_keep_checkpoint_joint_and_camera_order(self):
        service = RolloutService()
        with LoopbackServer(service) as server:
            ctx, robot, reference = self.make_context(service, server.port)
            strategy = self.setup_strategy(ctx)
            policy = ctx.policy.policy
            self.assertNotEqual(robot.hardware_order, policy.config.action_feature_names)
            step = self.tick(ctx, strategy)
            self.assertIsNotNone(step)
            self.assertEqual(list(robot.actions[0]), policy.config.action_feature_names)
            self.assertEqual(list(robot.actions[0].values()), [11, 21, 31, 41, 51, 61])
            self.assertEqual(transition_to_robot_action(step), robot.actions[0])
            np.testing.assert_array_equal(service.calls[0]["state"], reference["observation.state"])
            np.testing.assert_array_equal(service.calls[0]["images"][0], reference["observation.images.front"])
            self.assertEqual(service.calls[0]["instructions"], [ctx.runtime.cfg.task])
            self.assertIs(service.calls[0]["return_action_chunk"], False)
            self.assertIs(service.calls[0]["disable_action_cache"], False)
            self.assertEqual(policy.count_queued_actions(), 0)
            frame = build_dataset_frame(ctx.data.dataset_features, robot.get_observation(), prefix="observation")
            action = ctx.policy.inference.get_action(frame)
            self.assertEqual(action.shape, (6,))
            self.assertEqual(action.dtype, torch.float32)
            self.assertEqual(action.device.type, "cpu")
            self.assertFalse(action.requires_grad)
            np.testing.assert_array_equal(frame["observation.state"], reference["observation.state"])
            np.testing.assert_array_equal(frame["observation.images.front"], reference["observation.images.front"])

    def test_native_task_update_flushes_same_episode_before_infer_and_dispatch(self):
        service = RolloutService()
        with LoopbackServer(service) as server:
            ctx, robot, _ = self.make_context(service, server.port)
            strategy = self.setup_strategy(ctx)
            engine, policy = ctx.policy.inference, ctx.policy.policy
            episode = policy.episode_id
            reset_snapshots = []
            service.on_reset = lambda received: reset_snapshots.append((received, policy.episode_id, policy.episode_step))
            changed = []

            def after_send():
                if len(robot.actions) <= 2:
                    changed.append(engine.set_task("place the test block"))
                else:
                    ctx.runtime.shutdown_event.set()

            robot.on_send = after_send
            with patch.object(policy, "drop_queued_actions", wraps=policy.drop_queued_actions) as drop, \
                    patch.object(ctx.policy.postprocessor, "reset", wraps=ctx.policy.postprocessor.reset) as post_reset:
                strategy.run(ctx)
                drop.assert_called_once()
                post_reset.assert_called_once()
            self.assertEqual(changed, [True, False])
            self.assertEqual([event["kind"] for event in service.events],
                             ["infer", "send", "reset", "infer", "send", "infer", "send"])
            self.assertEqual(service.resets, [episode])
            self.assertEqual(reset_snapshots, [(episode, episode, 1)])
            self.assertEqual([call["episode_id"] for call in service.calls], [episode] * 3)
            self.assertEqual([call["episode_step"] for call in service.calls], [0, 1, 2])
            self.assertEqual([call["instructions"][0] for call in service.calls],
                             [ctx.runtime.cfg.task, "place the test block", "place the test block"])
            self.assertEqual(engine.dispatched_task, "place the test block")
            self.assertEqual(policy.episode_step, 3)

    def test_native_control_reset_isolates_episode_and_clears_interpolated_motion(self):
        service = RolloutService()
        with LoopbackServer(service) as server:
            ctx, robot, _ = self.make_context(service, server.port, multiplier=3)
            strategy = self.setup_strategy(ctx)
            policy = ctx.policy.policy
            old_episode = policy.episode_id
            self.tick(ctx, strategy)
            self.tick(ctx, strategy)
            self.assertFalse(strategy._require_interpolator().needs_new_action())
            self.assertEqual(policy.episode_step, 2)
            snapshots = []
            service.on_reset = lambda received: snapshots.append((received, policy.episode_id, policy.episode_step))
            with patch.object(ctx.policy.preprocessor, "reset", wraps=ctx.policy.preprocessor.reset) as pre_reset, \
                    patch.object(ctx.policy.postprocessor, "reset", wraps=ctx.policy.postprocessor.reset) as post_reset:
                strategy.reset_control_state()
                pre_reset.assert_called_once()
                post_reset.assert_called_once()
            self.assertEqual(snapshots, [(old_episode, old_episode, 2)])
            self.assertEqual(service.resets, [old_episode])
            self.assertNotEqual(policy.episode_id, old_episode)
            self.assertEqual(policy.episode_step, 0)
            self.assertTrue(strategy._require_interpolator().needs_new_action())
            self.tick(ctx, strategy)
            self.assertEqual(list(robot.actions[-1].values()), [13, 23, 33, 43, 53, 63])
            self.assertEqual([call["episode_step"] for call in service.calls], [0, 1, 0])
            self.assertEqual([call["episode_id"] for call in service.calls],
                             [old_episode, old_episode, policy.episode_id])
            self.assertEqual([event["kind"] for event in service.events],
                             ["infer", "send", "infer", "send", "reset", "infer", "send"])

    def test_native_loop_inference_fault_or_invalid_reply_cannot_send_again(self):
        for fault in ("service-error", "nonfinite", "wrong-shape", "invalid-envelope"):
            with self.subTest(fault=fault):
                service = RolloutService()
                if fault == "service-error":
                    service.error_on_call = 2

                def mutate(response):
                    if response["type"] == "inference_result" and len(service.calls) == 2:
                        if fault == "nonfinite":
                            response["data"]["actions"][0, 0] = np.nan
                        elif fault == "wrong-shape":
                            response["data"]["actions"] = np.zeros((2, 6), dtype=np.float32)
                        elif fault == "invalid-envelope":
                            response["ok"] = False
                    return response

                with LoopbackServer(service, mutate=mutate) as server:
                    ctx, robot, _ = self.make_context(service, server.port)
                    strategy = self.setup_strategy(ctx)
                    expected = RuntimeError if fault in ("service-error", "invalid-envelope") else ValueError
                    with self.assertRaises(expected):
                        strategy.run(ctx)
                    self.assertEqual(len(robot.actions), 1)
                    self.assertEqual(len(service.calls), 2)
                    self.assertEqual(ctx.policy.policy.episode_step, 1)
                    self.assertTrue(ctx.policy.policy._closed)
                    # Sync faults propagate out of the real loop; reset/resume never reconnect.
                    strategy.reset_control_state()
                    with self.assertRaisesRegex(RuntimeError, "closed"):
                        strategy.run(ctx)
                    self.assertEqual(len(service.calls), 2)
                    self.assertEqual(len(robot.actions), 1)
                    self.assertEqual(service.resets, [])
                    strategy.teardown(ctx)
                    self.assertFalse(robot.is_connected)

    def test_native_reset_invalid_ack_blocks_next_inference_and_robot_dispatch(self):
        for fault in ("error-envelope", "wrong-type", "missing-data", "missing-episode", "wrong-episode"):
            with self.subTest(fault=fault):
                service = RolloutService()

                def mutate(response):
                    if response["type"] == "reset":
                        if fault == "error-envelope":
                            response.update(status="error", ok=False, error={"message": "synthetic reset failure"})
                        elif fault == "wrong-type":
                            response["type"] = "pong"
                        elif fault == "missing-data":
                            del response["data"]
                        elif fault == "missing-episode":
                            response["data"] = {}
                        else:
                            response["data"]["episode_id"] = "stale-other-episode"
                    return response

                with LoopbackServer(service, mutate=mutate) as server:
                    ctx, robot, _ = self.make_context(service, server.port)
                    strategy = self.setup_strategy(ctx)
                    self.tick(ctx, strategy)
                    episode = ctx.policy.policy.episode_id
                    with self.assertRaises(RuntimeError):
                        strategy.reset_control_state()
                    self.assertEqual(service.resets, [episode])
                    self.assertEqual(ctx.policy.policy.episode_id, episode)
                    self.assertEqual(ctx.policy.policy.episode_step, 1)
                    self.assertTrue(ctx.policy.policy._closed)
                    with self.assertRaisesRegex(RuntimeError, "closed"):
                        self.tick(ctx, strategy)
                    self.assertEqual(len(service.calls), 1)
                    self.assertEqual(len(robot.actions), 1)
                    strategy.reset_control_state()
                    self.assertEqual(service.resets, [episode])


if __name__ == "__main__":
    unittest.main()
