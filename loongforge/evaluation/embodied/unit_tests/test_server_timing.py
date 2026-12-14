# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the opt-in server-side latency recorder."""

from __future__ import annotations

import json
import time

from loongforge.evaluation.embodied.servers.mock_policy import MockPolicy
from loongforge.evaluation.embodied.transport.rpc_server import PolicyServer
from loongforge.evaluation.embodied.transport.timing import LatencyRecorder, percentile, summarize


def test_percentile_interpolates() -> None:
    """Run test_percentile_interpolates."""
    values = [0.0, 10.0, 20.0, 30.0, 40.0]
    assert percentile(values, 0.0) == 0.0
    assert percentile(values, 1.0) == 40.0
    assert percentile(values, 0.5) == 20.0
    assert percentile(values, 0.25) == 10.0


def test_summarize_known_values() -> None:
    """Run test_summarize_known_values."""
    summary = summarize([1.0, 2.0, 3.0, 4.0])
    assert summary["count"] == 4
    assert summary["mean"] == 2.5
    assert summary["p50"] == 2.5
    assert summary["max"] == 4.0


def test_summarize_empty() -> None:
    """Run test_summarize_empty."""
    assert summarize([]) == {"count": 0}


def test_recorder_disabled_is_noop(tmp_path) -> None:
    """Run test_recorder_disabled_is_noop."""
    out = tmp_path / "timing.json"
    recorder = LatencyRecorder(enabled=False, path=str(out))
    recorder.record(12.0)
    recorder.flush()
    assert recorder.summary() == {"count": 0}
    assert not out.exists()


def test_recorder_flush_writes_summary(tmp_path) -> None:
    """Run test_recorder_flush_writes_summary."""
    out = tmp_path / "timing.json"
    recorder = LatencyRecorder(enabled=True, path=str(out))
    for value in (10.0, 20.0, 30.0):
        recorder.record(value)
    recorder.flush()
    payload = json.loads(out.read_text())
    assert payload["count"] == 3
    assert payload["mean"] == 20.0


class _SleepyPolicy(MockPolicy):
    """Mock policy that sleeps a fixed time so service time is measurable."""

    def __init__(self, sleep_sec: float) -> None:
        """Run __init__."""
        super().__init__(action_chunk_size=1)
        self._sleep_sec = sleep_sec

    def predict_action(self, **kwargs):
        """Run predict_action."""
        time.sleep(self._sleep_sec)
        return super().predict_action(**kwargs)


def _infer_message() -> dict:
    return {"type": "infer", "payload": {"episode_id": "e0", "episode_step": 0}}


def test_service_time_is_measured(tmp_path) -> None:
    """Run test_service_time_is_measured."""
    server = PolicyServer(policy=_SleepyPolicy(0.05), host="127.0.0.1", port=0)
    server._latency = LatencyRecorder(enabled=True, path=str(tmp_path / "t.json"))
    response = server._route_message(_infer_message())
    assert response["ok"] is True
    summary = server._latency.summary()
    assert summary["count"] == 1
    assert summary["mean"] >= 45.0  # slept 50 ms
    assert summary["mean"] < 500.0


def test_response_unchanged_when_enabled(tmp_path) -> None:
    """Run test_response_unchanged_when_enabled."""
    off = PolicyServer(policy=MockPolicy(action_chunk_size=1), host="127.0.0.1", port=0)
    off._latency = LatencyRecorder(enabled=False, path=str(tmp_path / "off.json"))
    on = PolicyServer(policy=MockPolicy(action_chunk_size=1), host="127.0.0.1", port=0)
    on._latency = LatencyRecorder(enabled=True, path=str(tmp_path / "on.json"))
    response_off = off._route_message(_infer_message())
    response_on = on._route_message(_infer_message())
    assert response_off["ok"] is True and response_on["ok"] is True
    assert set(response_off["data"]) == set(response_on["data"])
    # Timing must stay out of the wire payload.
    assert "service_time_ms" not in response_on["data"]


def test_error_path_records_and_returns_error(tmp_path) -> None:
    """Run test_error_path_records_and_returns_error."""

    class _Boom(MockPolicy):
        def predict_action(self, **kwargs):
            """Run predict_action."""
            raise RuntimeError("boom")

    server = PolicyServer(policy=_Boom(), host="127.0.0.1", port=0)
    server._latency = LatencyRecorder(enabled=True, path=str(tmp_path / "e.json"))
    response = server._route_message(_infer_message())
    assert response["ok"] is False
    assert server._latency.summary()["count"] == 1


def test_concurrent_flush_is_safe(tmp_path) -> None:
    """Many sims on one server flush concurrently; the temp file must not race."""
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "timing.json"
    recorder = LatencyRecorder(enabled=True, path=str(path), flush_every=1)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(recorder.record, range(200)))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["count"] == 200


def test_client_latency_writes_raw_samples(tmp_path) -> None:
    """The client keeps samples (not a summary) so percentiles stay exact."""
    from loongforge.evaluation.embodied.transport.client import ClientLatency, merge_client_samples

    path = tmp_path / "worker_0" / "client_timing.json"
    recorder = ClientLatency(enabled=True, path=str(path), flush_every=1)
    for value in (10.0, 20.0, 30.0, 40.0):
        recorder.record(value)
    merged = merge_client_samples([path])
    assert merged["count"] == 4
    assert merged["mean"] == 25.0
    assert merged["p50"] == 25.0


def test_client_latency_is_off_without_the_env_flag(tmp_path) -> None:
    """No flag -> no file, so the report shows n/a instead of zeros."""
    from loongforge.evaluation.embodied.transport.client import ClientLatency

    path = tmp_path / "client_timing.json"
    ClientLatency(enabled=False, path=str(path)).record(1.0)
    assert not path.exists()


class _FakeListener:
    """Stand-in for the websockets server object, which only needs ``close``."""

    def __init__(self) -> None:
        """Run __init__."""
        self.closed = False

    def close(self) -> None:
        """Run close."""
        self.closed = True


def test_idle_exit_closes_the_listener_when_nobody_is_connected() -> None:
    """A resident service with no client for the grace period shuts itself down."""
    import asyncio

    server = PolicyServer(
        policy=MockPolicy(action_chunk_size=1), host="127.0.0.1", port=0, exit_when_idle_sec=0.1
    )
    listener = _FakeListener()
    asyncio.run(server._watch_idle(listener))
    assert listener.closed is True


def test_idle_exit_is_disabled_by_default() -> None:
    """0 keeps the historical behaviour: serve until killed."""
    import asyncio

    server = PolicyServer(policy=MockPolicy(action_chunk_size=1), host="127.0.0.1", port=0)
    listener = _FakeListener()
    asyncio.run(server._watch_idle(listener))  # returns immediately
    assert listener.closed is False
    assert server.connections == 0


def test_idle_exit_keeps_serving_while_a_client_is_connected() -> None:
    """Idle is measured on connections, so a busy sim never looks idle."""
    import asyncio

    async def scenario() -> _FakeListener:
        server = PolicyServer(
            policy=MockPolicy(action_chunk_size=1), host="127.0.0.1", port=0, exit_when_idle_sec=0.1
        )
        server._connections = 1  # one sim attached
        listener = _FakeListener()
        watch = asyncio.create_task(server._watch_idle(listener))
        await asyncio.sleep(0.3)
        watch.cancel()
        return listener

    assert asyncio.run(scenario()).closed is False


def _group_spec(tmp_path, runs: int) -> dict:
    return {"group": "g", "runs": runs, "after_sec": 0.1, "dir": str(tmp_path / "idle")}


def _publish(tmp_path, group: str, name: str) -> None:
    d = tmp_path / "idle" / group
    d.mkdir(parents=True, exist_ok=True)
    (d / f"run_{name}.done").write_text("{}", encoding="utf-8")


def test_group_exit_waits_for_every_run_to_finish(tmp_path) -> None:
    """One idle service must not retire the group while runs are still going."""
    import asyncio

    async def scenario() -> _FakeListener:
        server = PolicyServer(
            policy=MockPolicy(action_chunk_size=1), host="127.0.0.1", port=0,
            idle_exit=_group_spec(tmp_path, 2),
        )
        _publish(tmp_path, "g", "a")  # only one of two runs done
        listener = _FakeListener()
        watch = asyncio.create_task(server._watch_idle(listener))
        await asyncio.sleep(0.3)  # several poll intervals
        watch.cancel()
        return listener

    assert asyncio.run(scenario()).closed is False


def test_group_exit_retires_all_services_after_the_last_run(tmp_path) -> None:
    """Once every run published its marker, an idle service exits."""
    import asyncio

    server = PolicyServer(
        policy=MockPolicy(action_chunk_size=1), host="127.0.0.1", port=0,
        idle_exit=_group_spec(tmp_path, 2),
    )
    _publish(tmp_path, "g", "a")
    _publish(tmp_path, "g", "b")
    listener = _FakeListener()
    asyncio.run(server._watch_idle(listener))
    assert listener.closed is True
