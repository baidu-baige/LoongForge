# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Phase-3 server-owned chunks, bounded reset, and bridge resource lifecycle."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import threading
import unittest
import weakref
from unittest.mock import Mock, patch

from test_rpc import CONTROL_AVAILABLE, FakePolicy, LoopbackServer, native_batch, success_response, synthetic_config

if CONTROL_AVAILABLE:
    import numpy as np
    from loongforge.evaluation.embodied.servers.loongforge_policy import GenericPredictActionPolicy
    from lerobot_policy_loongforge.conversion import validate_reset_response
    from lerobot_policy_loongforge.modeling_loongforge import LoongForgePolicy


class ChunkModel:
    """Return identifiable synthetic chunks; cache ownership stays in the native wrapper."""

    def __init__(self):
        self.calls = []

    def predict_action(self, images, instructions, state=None, dataset_stats=None, **kwargs):
        self.calls.append({"images": images, "instructions": instructions, "state": state,
                           "dataset_stats": dataset_stats, **kwargs})
        start = len(self.calls) * 10
        return np.array([[start + step] * 6 for step in (0, 1, 2)], dtype=np.float32)


def reset_response(episode):
    return {"status": "ok", "ok": True, "type": "reset", "data": {"episode_id": episode}}


@unittest.skipUnless(CONTROL_AVAILABLE, "install locked control extra for phase-3 acceptance")
class RemoteEpisodeTests(unittest.TestCase):
    def new_policy(self, port):
        policy = LoongForgePolicy(synthetic_config(port=port))
        self.addCleanup(policy.close)
        batch, _ = native_batch(policy.config)
        return policy, batch

    def test_native_server_chunk_is_consumed_once_without_local_queue(self):
        model = ChunkModel()
        remote = GenericPredictActionPolicy(model, metadata={"action_dim": 6}, action_dim=6)
        with LoopbackServer(remote) as server:
            policy, batch = self.new_policy(server.port)
            try:
                values = [float(policy.select_action(batch)[0, 0]) for _ in range(7)]
                self.assertEqual(values, [10, 11, 12, 20, 21, 22, 30])
                self.assertEqual(len(model.calls), 3)
                self.assertEqual([call["episode_step"] for call in model.calls], [0, 3, 6])
                self.assertEqual(policy.episode_step, 7)
                self.assertEqual(policy._client._request_seq, 7)
                self.assertEqual(policy.count_queued_actions(), 0)
                self.assertFalse(hasattr(policy, "_queues"))
            finally:
                policy.close()

    def test_reset_clears_old_chunk_before_local_episode_rotation(self):
        model = ChunkModel()
        remote = GenericPredictActionPolicy(model, metadata={"action_dim": 6}, action_dim=6)
        with LoopbackServer(remote) as server:
            policy, batch = self.new_policy(server.port)
            try:
                old = policy.episode_id
                self.assertEqual(float(policy.select_action(batch)[0, 0]), 10)
                self.assertIn(old, remote._chunk_cache)
                snapshots = []
                original = remote.reset
                def reset(episode):
                    snapshots.append((episode, policy.episode_id, policy.episode_step))
                    return original(episode)
                with patch.object(remote, "reset", side_effect=reset):
                    policy.reset()
                self.assertEqual(snapshots, [(old, old, 1)])
                self.assertNotIn(old, remote._chunk_cache)
                self.assertNotEqual(policy.episode_id, old)
                self.assertEqual(policy.episode_step, 0)
                self.assertEqual(float(policy.select_action(batch)[0, 0]), 20)
                self.assertEqual(model.calls[-1]["episode_id"], policy.episode_id)
                self.assertEqual(model.calls[-1]["episode_step"], 0)
                self.assertEqual(policy._client._request_seq, 3)
            finally:
                policy.close()

    def test_direct_task_change_drops_old_chunk_not_episode_step(self):
        model = ChunkModel()
        remote = GenericPredictActionPolicy(model, metadata={"action_dim": 6}, action_dim=6)
        with LoopbackServer(remote) as server:
            policy, batch = self.new_policy(server.port)
            try:
                episode = policy.episode_id
                self.assertEqual(float(policy.select_action(batch)[0, 0]), 10)
                batch["task"] = "new synthetic instruction"
                self.assertEqual(float(policy.select_action(batch)[0, 0]), 20)
                self.assertEqual(float(policy.select_action(batch)[0, 0]), 21)
                self.assertEqual(policy.episode_id, episode)
                self.assertEqual(policy.episode_step, 3)
                self.assertEqual(policy._client._request_seq, 4)  # infer, reset, infer, infer
                self.assertEqual([call["episode_step"] for call in model.calls], [0, 1])
                self.assertEqual(model.calls[-1]["instructions"], [batch["task"]])
            finally:
                policy.close()

    def test_explicit_drop_flushes_chunk_but_keeps_episode(self):
        model = ChunkModel()
        remote = GenericPredictActionPolicy(model, metadata={"action_dim": 6}, action_dim=6)
        with LoopbackServer(remote) as server:
            policy, batch = self.new_policy(server.port)
            try:
                policy.select_action(batch)
                episode = policy.episode_id
                policy.drop_queued_actions()
                self.assertEqual(policy.episode_id, episode)
                self.assertEqual(policy.episode_step, 1)
                self.assertNotIn(episode, remote._chunk_cache)
                self.assertEqual(float(policy.select_action(batch)[0, 0]), 20)
            finally:
                policy.close()

    def test_two_instances_isolate_chunks_and_reset(self):
        model = ChunkModel()
        remote = GenericPredictActionPolicy(model, metadata={"action_dim": 6}, action_dim=6)
        with LoopbackServer(remote) as server:
            first, first_batch = self.new_policy(server.port)
            second, second_batch = self.new_policy(server.port)
            try:
                self.assertNotEqual(first.episode_id, second.episode_id)
                self.assertEqual(float(first.select_action(first_batch)[0, 0]), 10)
                self.assertEqual(float(second.select_action(second_batch)[0, 0]), 20)
                first.reset()
                self.assertEqual(float(second.select_action(second_batch)[0, 0]), 21)
                self.assertEqual(float(first.select_action(first_batch)[0, 0]), 30)
                self.assertEqual(len(model.calls), 3)
            finally:
                first.close()
                second.close()

    def test_unconnected_reset_and_drop_remain_network_free(self):
        with patch("lerobot_policy_loongforge.modeling_loongforge.PolicyClient") as factory:
            policy = LoongForgePolicy(synthetic_config())
            old = policy.episode_id
            policy.drop_queued_actions()
            self.assertEqual(policy.episode_id, old)
            policy.reset()
            self.assertNotEqual(policy.episode_id, old)
            factory.assert_not_called()
            policy.close()
            policy.reset()  # no-op, never reconnect
            with self.assertRaisesRegex(RuntimeError, "closed"):
                policy.drop_queued_actions()

    def test_reset_uses_bounded_request_not_convenience_method(self):
        client = Mock()
        with patch("lerobot_policy_loongforge.modeling_loongforge.PolicyClient", return_value=client):
            policy = LoongForgePolicy(synthetic_config(request_timeout_s=0.25))
            batch, _ = native_batch(policy.config)
            client.request.return_value = success_response()
            policy.select_action(batch)
            old = policy.episode_id
            client.request.return_value = reset_response(old)
            policy.reset()
            client.request.assert_called_with("reset", {"episode_id": old}, timeout=0.25)
            client.reset.assert_not_called()
            policy.close()

    def test_invalid_reset_envelopes_or_episode_ids_are_rejected(self):
        episode = "synthetic-episode"
        for reply in (None, {}, {"status": "error", "ok": False},
                      {"status": "ok", "ok": 1, "type": "reset", "data": {"episode_id": episode}},
                      {"status": "ok", "ok": True, "type": "pong", "data": {"episode_id": episode}},
                      {"status": "ok", "ok": True, "type": "reset", "data": None},
                      reset_response("wrong-episode"), reset_response(None)):
            with self.subTest(reply=reply), self.assertRaises(RuntimeError):
                validate_reset_response(reply, episode)
        validate_reset_response(reset_response(episode), episode)

    def test_reset_failure_preserves_local_state_and_latches_closed(self):
        for method in ("reset", "drop_queued_actions"):
            for error in (TimeoutError("synthetic reset timeout"), KeyboardInterrupt()):
                client = Mock()
                with self.subTest(method=method, error=type(error).__name__), patch(
                    "lerobot_policy_loongforge.modeling_loongforge.PolicyClient", return_value=client,
                ):
                    policy = LoongForgePolicy(synthetic_config())
                    batch, _ = native_batch(policy.config)
                    client.request.return_value = success_response()
                    policy.select_action(batch)
                    old = policy.episode_id
                    client.request.side_effect = error
                    with self.assertRaises(type(error)):
                        getattr(policy, method)()
                    self.assertEqual(policy.episode_id, old)
                    self.assertEqual(policy.episode_step, 1)
                    self.assertTrue(policy._closed)
                    policy.reset()
                    with self.assertRaisesRegex(RuntimeError, "closed"):
                        policy.select_action(batch)
                    self.assertEqual(client.request.call_count, 2)
                    client.close.assert_called_once()

    def test_task_flush_error_never_sends_new_infer(self):
        client = Mock()
        with patch("lerobot_policy_loongforge.modeling_loongforge.PolicyClient", return_value=client):
            policy = LoongForgePolicy(synthetic_config())
            batch, _ = native_batch(policy.config)
            client.request.return_value = success_response()
            policy.select_action(batch)
            client.request.return_value = reset_response("wrong-episode")
            batch["task"] = "changed task"
            with self.assertRaisesRegex(RuntimeError, "episode_id mismatch"):
                policy.select_action(batch)
            self.assertEqual([call.args[0] for call in client.request.call_args_list], ["infer", "reset"])
            self.assertEqual(policy.episode_step, 1)
            self.assertTrue(policy._closed)

    def test_loopback_reset_timeout_no_rotation_retry_or_late_action(self):
        gate = threading.Event()
        class SlowReset(FakePolicy):
            def reset(self, episode_id):
                self.resets.append(episode_id)
                if not gate.wait(timeout=5):
                    raise TimeoutError("test gate not released")
                return {"episode_id": episode_id}
        remote = SlowReset()
        with LoopbackServer(remote) as server:
            policy, batch = self.new_policy(server.port)
            policy.config.request_timeout_s = 0.1
            try:
                policy.select_action(batch)
                old = policy.episode_id
                # The native router executes reset synchronously on its event loop.
                # Release the fake reset when the *real* client timeout starts close,
                # allowing a late successful reply and its close handshake to drain.
                # This is a test-only observer, not a transport replacement.
                socket = policy._client._ws
                original_close = socket.close
                def close_after_timeout(*args, **kwargs):
                    gate.set()
                    return original_close(*args, **kwargs)
                with patch.object(socket, "close", side_effect=close_after_timeout) as observed_close:
                    with self.assertRaises(TimeoutError):
                        policy.reset()
                    self.assertGreaterEqual(observed_close.call_count, 1)
                self.assertTrue(gate.is_set())
                self.assertEqual(policy.episode_id, old)
                self.assertEqual(policy.episode_step, 1)
                self.assertTrue(policy._closed)
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    policy.select_action(batch)
                self.assertEqual(remote.resets, [old])
                self.assertEqual(len(remote.calls), 1)
            finally:
                gate.set()
                policy.close()

    def test_parallel_selects_share_one_serial_request_stream(self):
        client = Mock()
        entered, attempted, release, second_request = (threading.Event() for _ in range(4))
        calls = []
        def request(kind, payload, timeout):
            calls.append((kind, payload))
            if len(calls) == 1:
                entered.set()
                if not release.wait(timeout=5):
                    raise TimeoutError("test gate not released")
            else:
                second_request.set()
            return success_response()
        client.request.side_effect = request
        with patch("lerobot_policy_loongforge.modeling_loongforge.PolicyClient", return_value=client) as factory:
            policy = LoongForgePolicy(synthetic_config())
            self.addCleanup(policy.close)
            batch, _ = native_batch(policy.config)
            def second_select():
                attempted.set()
                return policy.select_action(batch)
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(policy.select_action, batch)
                try:
                    self.assertTrue(entered.wait(timeout=2))
                    second = pool.submit(second_select)
                    self.assertTrue(attempted.wait(timeout=2))
                    self.assertFalse(second_request.wait(timeout=0.1))
                finally:
                    release.set()
                self.assertEqual(first.result(timeout=5).shape, (1, 6))
                self.assertEqual(second.result(timeout=5).shape, (1, 6))
            factory.assert_called_once()
            self.assertEqual([payload["episode_step"] for _, payload in calls], [0, 1])
            self.assertEqual(policy.episode_step, 2)
            self.assertTrue(second_request.is_set())

    def test_concurrent_reset_waits_for_infer_then_clears_returned_episode(self):
        client = Mock()
        entered, attempted, release, reset_request = (threading.Event() for _ in range(4))
        calls = []
        def request(kind, payload, timeout):
            calls.append((kind, payload))
            if kind == "infer":
                entered.set()
                if not release.wait(timeout=5):
                    raise TimeoutError("test gate not released")
                return success_response()
            reset_request.set()
            self.assertEqual(policy.episode_step, 1)
            return reset_response(payload["episode_id"])
        client.request.side_effect = request
        with patch("lerobot_policy_loongforge.modeling_loongforge.PolicyClient", return_value=client):
            policy = LoongForgePolicy(synthetic_config())
            self.addCleanup(policy.close)
            batch, _ = native_batch(policy.config)
            old = policy.episode_id
            def reset():
                attempted.set()
                policy.reset()
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(policy.select_action, batch)
                try:
                    self.assertTrue(entered.wait(timeout=2))
                    pending_reset = pool.submit(reset)
                    self.assertTrue(attempted.wait(timeout=2))
                    self.assertFalse(reset_request.wait(timeout=0.1))
                finally:
                    release.set()
                first.result(timeout=5)
                pending_reset.result(timeout=5)
            self.assertEqual([kind for kind, _ in calls], ["infer", "reset"])
            self.assertEqual(calls[-1][1], {"episode_id": old})
            self.assertNotEqual(policy.episode_id, old)
            self.assertEqual(policy.episode_step, 0)

    def test_loopback_reset_request_id_mismatch_closes(self):
        def mutate(response):
            if response["type"] == "reset":
                response["request_id"] = "different-request"
            return response
        with LoopbackServer(FakePolicy(), mutate=mutate) as server:
            policy, batch = self.new_policy(server.port)
            try:
                policy.select_action(batch)
                old = policy.episode_id
                with self.assertRaisesRegex(RuntimeError, "request_id mismatch"):
                    policy.reset()
                self.assertEqual(policy.episode_id, old)
                self.assertEqual(policy.episode_step, 1)
                self.assertTrue(policy._closed)
            finally:
                policy.close()


@unittest.skipUnless(CONTROL_AVAILABLE, "install locked control extra for phase-3 acceptance")
class LifecycleTests(unittest.TestCase):
    def test_gc_finalizer_does_not_retain_policy_and_closes_once(self):
        client = Mock()
        client.request.return_value = success_response()
        with patch("lerobot_policy_loongforge.modeling_loongforge.PolicyClient", return_value=client):
            policy = LoongForgePolicy(synthetic_config())
            batch, _ = native_batch(policy.config)
            policy.select_action(batch)
            reference = weakref.ref(policy)
            client.close.assert_not_called()
            del policy
            gc.collect()
            self.assertIsNone(reference())
            client.close.assert_called_once()

    def test_explicit_close_disarms_finalizer(self):
        client = Mock()
        client.request.return_value = success_response()
        with patch("lerobot_policy_loongforge.modeling_loongforge.PolicyClient", return_value=client):
            policy = LoongForgePolicy(synthetic_config())
            batch, _ = native_batch(policy.config)
            policy.select_action(batch)
            policy.close()
            policy.close()
            del policy
            gc.collect()
            client.close.assert_called_once()

    def run_child(self, mode):
        """Global Policy deliberately remains referenced until interpreter exit."""
        code = r'''
import sys, threading
sys.path.insert(0, sys.argv[2])
from test_rpc import native_batch, synthetic_config
from lerobot_policy_loongforge.modeling_loongforge import LoongForgePolicy
policy = LoongForgePolicy(synthetic_config(port=int(sys.argv[1])))
batch, _ = native_batch(policy.config)
policy.select_action(batch)
print("READY", flush=True)
mode = sys.argv[3]
if mode == "exception":
    raise RuntimeError("synthetic top-level failure outside select_action")
if mode == "interrupt":
    raise KeyboardInterrupt
if mode == "signal":
    threading.Event().wait(30)
'''
        closed = threading.Event()
        close_codes = []
        server = LoopbackServer(FakePolicy())
        async def observed(connection):
            try:
                await server.router._handler(connection)
            finally:
                close_codes.append(connection.close_code)
                closed.set()
        server.handler = observed
        with server:
            command = [sys.executable, "-B", "-c", code, str(server.port), str(Path(__file__).parent), mode]
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout, selectors.EVENT_READ)
                    if not selector.select(timeout=25):
                        self.fail("child did not become ready")
                    first_line = process.stdout.readline()
                self.assertEqual(first_line.strip(), "READY")
                if mode == "signal":
                    process.send_signal(signal.SIGINT)
                stdout, stderr = process.communicate(timeout=15)
                self.assertTrue(closed.wait(timeout=2), "native server did not observe client close")
                # OS descriptor cleanup alone produces abnormal closure (1006).
                # Require the finalizer's normal WebSocket close handshake instead.
                self.assertEqual(close_codes, [1000], stderr)
                return process.returncode, first_line + stdout, stderr
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate(timeout=5)

    def test_graceful_process_exit_closes_retained_policy(self):
        code, _, stderr = self.run_child("normal")
        self.assertEqual(code, 0, stderr)

    def test_uncaught_exception_outside_policy_closes_at_process_exit(self):
        code, _, stderr = self.run_child("exception")
        self.assertNotEqual(code, 0)
        self.assertIn("synthetic top-level failure", stderr)

    def test_uncaught_keyboard_interrupt_closes_at_process_exit(self):
        code, _, stderr = self.run_child("interrupt")
        self.assertNotEqual(code, 0)
        self.assertIn("KeyboardInterrupt", stderr)

    def test_actual_sigint_outside_policy_closes_at_process_exit(self):
        code, _, stderr = self.run_child("signal")
        self.assertNotEqual(code, 0)
        self.assertIn("KeyboardInterrupt", stderr)


if __name__ == "__main__":
    unittest.main()
