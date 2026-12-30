# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the coordinator (pure helpers)."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import pytest
from typing import Any

from loongforge.evaluation.embodied.orchestrator.coordinator import _shard_config


def _shard(sid: str, overrides: dict, expected: int) -> dict:
    return {"id": sid, "overrides": overrides, "expected": expected}


def test_shard_config_applies_overrides_and_strips_coordinator_keys() -> None:
    """The shard patch is applied mechanically; coordinator-only keys are dropped."""
    base = {
        "benchmark": {"suites": ["a", "b"], "suite_overrides": {"a": {"max_steps": 1}}},
        "server": {"ckpt_path": "x"},
        "coordinator": {"n_workers": 4},
        "servers": [{"gpus": [0, 1]}],
        "pools": {"cpu_sim": {"n_sims_per_server": 2}},
    }
    patch = {"benchmark": {"suite": "b", "task_ids": [3], "episode_offset": 10, "episodes_per_task": 20}}
    shard = _shard_config(base, _shard("b/task=3", patch, 20), "ws://h:1", "/tmp/out")
    assert "coordinator" not in shard and "servers" not in shard and "pools" not in shard
    assert "suites" not in shard["benchmark"] and "suite_overrides" not in shard["benchmark"]
    assert shard["benchmark"]["suite"] == "b"
    assert shard["benchmark"]["task_ids"] == [3]
    assert shard["benchmark"]["episode_offset"] == 10
    assert shard["benchmark"]["episodes_per_task"] == 20
    assert shard["server"]["external_url"] == "ws://h:1"
    assert shard["server"]["host"] == "h"
    assert shard["server"]["port"] == 1
    assert shard["run"]["timestamped_output"] is False
    assert "coordinator" in base  # base not mutated


def test_shard_config_defaults_max_retries_but_respects_explicit() -> None:
    """Coordinated units retry infra episode failures by default; an explicit value wins."""
    base = {"benchmark": {"suite": "a"}, "server": {"ckpt_path": "x"}}
    shard = _shard_config(base, _shard("a/ep=0", {}, 2), "ws://h:1", "/tmp/out")
    assert shard["run"]["max_retries"] == 2
    explicit = {**base, "run": {"max_retries": 0}}
    assert _shard_config(explicit, _shard("a/ep=0", {}, 2), "ws://h:1", "/tmp/out")["run"]["max_retries"] == 0


class _FakeProc:
    """Minimal stand-in for ``subprocess.Popen`` in the dispatch loop."""

    def __init__(self, returncode: int) -> None:
        self.returncode = returncode
        self.pid = 12345
        self.terminated = False

    def poll(self) -> int:
        """Run poll."""
        return self.returncode

    def terminate(self) -> None:
        """Run terminate."""
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        """Run wait."""
        return self.returncode

    def kill(self) -> None:
        """Run kill."""
        self.terminated = True


def test_run_retries_a_failed_unit_once(monkeypatch: Any, tmp_path: Any) -> None:
    """A unit that exits non-zero is re-queued once; a later success is not a failure."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    launches: dict[int, int] = {}

    def fake_launch(config: Any, shard: Any, index: int, url: str, output_dir: Any, tmp: Any, **kwargs: Any) -> _FakeProc:
        launches[index] = launches.get(index, 0) + 1
        return _FakeProc(1 if (index == 0 and launches[index] == 1) else 0)

    monkeypatch.setattr(coord, "_launch_unit", fake_launch)
    monkeypatch.setattr(coord, "start_server", lambda args, env=None: _FakeProc(0))
    monkeypatch.setattr(coord, "wait_healthz", lambda *args, **kwargs: None)
    monkeypatch.setattr(coord, "_aggregate", lambda *args, **kwargs: {})
    monkeypatch.setattr(coord, "short_shards", lambda *args, **kwargs: [])

    config = {
        "benchmark": {"name": "libero", "suite": "libero_10", "task_ids": [0], "episodes_per_task": 2},
        "servers": [{"gpus": [0]}],
        "pools": {"cpu_sim": {"n_sims_per_server": 1}},
        "run": {"output_dir": str(tmp_path)},
    }
    result = coord.run(config, "")
    assert result["n_units"] == 2
    assert launches[0] == 2  # failed once, retried
    assert result["failed_units"] == []


def test_watchdog_restarts_a_dead_server_in_place(monkeypatch: Any) -> None:
    """A server whose process exited is restarted on the same port by the watchdog."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    started = []

    def fake_start(args: Any, env: Any = None) -> _FakeProc:
        proc = _FakeProc(None)  # alive
        started.append(proc)
        return proc

    monkeypatch.setattr(coord, "start_server", fake_start)
    monkeypatch.setattr(coord, "wait_healthz", lambda *args, **kwargs: None)

    args = SimpleNamespace(host="127.0.0.1", port=14560, health_port=14561, server_start_timeout_sec=5)
    servers = [(_FakeProc(1), args)]  # the server process has exited
    watchdog = coord._ServerWatchdog(servers, [0], interval_sec=0.05)
    watchdog.start()
    time.sleep(0.4)
    watchdog.stop()
    watchdog.join(timeout=2)

    assert watchdog.restarts == 1
    assert servers[0][0] is started[0]  # replaced in place, so the URL stays valid
    assert servers[0][1] is args


def test_watchdog_leaves_a_live_server_alone(monkeypatch: Any) -> None:
    """Run test_watchdog_leaves_a_live_server_alone."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    monkeypatch.setattr(coord, "start_server", lambda *a, **k: _FakeProc(None))
    monkeypatch.setattr(coord, "wait_healthz", lambda *args, **kwargs: None)

    args = SimpleNamespace(host="127.0.0.1", port=14560, health_port=14561, server_start_timeout_sec=5)
    live = _FakeProc(None)
    servers = [(live, args)]
    watchdog = coord._ServerWatchdog(servers, [0], interval_sec=0.05)
    watchdog.start()
    time.sleep(0.3)
    watchdog.stop()
    watchdog.join(timeout=2)

    assert watchdog.restarts == 0
    assert servers[0][0] is live


def test_unit_timeout_derives_from_the_episode_budget() -> None:
    """The per-unit budget is max episodes x per_episode_sec + connect + slack."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    shards = [_shard("a/t0", {}, 4), _shard("a/t1", {}, 2)]
    config = {"timeouts": {"per_episode_sec": 100}, "server": {"connect_timeout_sec": 10}}
    assert coord._unit_timeout_sec(config, shards) == 4 * 100 + 10 + coord.UNIT_TIMEOUT_SLACK_SEC
    assert coord._unit_timeout_sec({**config, "run": {"unit_timeout_sec": 42}}, shards) == 42


def test_await_slot_returns_a_finished_unit() -> None:
    """Run test_await_slot_returns_a_finished_unit."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    done = _FakeProc(0)
    proc, timed_out = coord._await_slot({done: (0, 3)}, {3: time.time()}, timeout_sec=10)
    assert proc is done
    assert timed_out is False


def test_await_slot_kills_a_unit_that_blows_its_budget() -> None:
    """A unit hung past its budget is killed so the slot frees (it then gets retried)."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    stuck = _FakeProc(None)  # never finishes
    pool = {stuck: (0, 7)}
    started_at = {7: time.time() - 10}  # already 10s into its budget
    proc, timed_out = coord._await_slot(pool, started_at, timeout_sec=0.5)
    assert proc is stuck
    assert timed_out is True


def test_run_exits_nonzero_when_coverage_is_incomplete(monkeypatch: Any, tmp_path: Any) -> None:
    """A coordinated run whose coverage is still incomplete must not exit 0."""
    import sys as _sys

    from loongforge.evaluation.embodied.orchestrator import coordinator as coord
    from loongforge.evaluation.embodied.orchestrator import run as run_mod

    cfg = tmp_path / "c.yaml"
    cfg.write_text("coordinator: {}\n", encoding="utf-8")
    monkeypatch.setattr(_sys, "argv", ["run", "--config", str(cfg)])
    monkeypatch.setattr(run_mod, "load_config", lambda path: {"coordinator": {}})
    monkeypatch.setattr(coord, "run", lambda config, path: {"validation": {"ok": False}})
    with pytest.raises(SystemExit) as excinfo:
        run_mod.main()
    assert excinfo.value.code == 2


def test_run_exits_zero_when_coverage_is_complete(monkeypatch: Any, tmp_path: Any) -> None:
    """Run test_run_exits_zero_when_coverage_is_complete."""
    import sys as _sys

    from loongforge.evaluation.embodied.orchestrator import coordinator as coord
    from loongforge.evaluation.embodied.orchestrator import run as run_mod

    cfg = tmp_path / "c.yaml"
    cfg.write_text("coordinator: {}\n", encoding="utf-8")
    monkeypatch.setattr(_sys, "argv", ["run", "--config", str(cfg)])
    monkeypatch.setattr(run_mod, "load_config", lambda path: {"coordinator": {}})
    monkeypatch.setattr(coord, "run", lambda config, path: {"validation": {"ok": True}})
    run_mod.main()  # must not raise


def test_watchdog_does_not_leak_a_restart_started_during_shutdown(monkeypatch: Any) -> None:
    """A restart still in flight when the run shuts down must not leak a server process."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    created = []

    def fake_start(args: Any, env: Any = None) -> _FakeProc:
        proc = _FakeProc(None)
        created.append(proc)
        return proc

    monkeypatch.setattr(coord, "start_server", fake_start)
    args = SimpleNamespace(host="127.0.0.1", port=14560, health_port=14561, server_start_timeout_sec=5)
    servers = [(_FakeProc(1), args)]
    watchdog = coord._ServerWatchdog(servers, [0], interval_sec=0.05)
    # shutdown lands while the restart is waiting for the server to get healthy
    monkeypatch.setattr(coord, "wait_healthz", lambda *a, **k: watchdog.stop())

    watchdog.start()
    time.sleep(0.4)
    watchdog.stop()
    watchdog.join(timeout=2)

    assert watchdog.restarts == 0  # never counted as a successful restart
    assert servers[0][0].returncode == 1  # the original entry is untouched
    assert created and created[0].terminated  # the process we started was cleaned up


def test_watchdog_restarts_a_hung_server(monkeypatch: Any) -> None:
    """A live process that stops answering pings is restarted after the failure limit."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    monkeypatch.setattr(coord, "start_server", lambda args, env=None: _FakeProc(None))
    monkeypatch.setattr(coord, "wait_healthz", lambda *args, **kwargs: None)
    args = SimpleNamespace(host="127.0.0.1", port=14560, health_port=14561, server_start_timeout_sec=5)
    servers = [(_FakeProc(None), args)]  # process alive, but wedged
    watchdog = coord._ServerWatchdog(servers, [0], interval_sec=0.05, probe_interval_sec=0.0)
    monkeypatch.setattr(watchdog, "_alive", lambda a: False)

    watchdog.start()
    time.sleep(0.5)
    watchdog.stop()
    watchdog.join(timeout=2)

    assert watchdog.restarts >= 1  # it keeps failing the probe, so it may restart more than once


def test_watchdog_leaves_a_responding_server_alone(monkeypatch: Any) -> None:
    """Run test_watchdog_leaves_a_responding_server_alone."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    args = SimpleNamespace(host="127.0.0.1", port=14560, health_port=14561, server_start_timeout_sec=5)
    live = _FakeProc(None)
    watchdog = coord._ServerWatchdog([(live, args)], [0], interval_sec=0.05, probe_interval_sec=0.0)
    monkeypatch.setattr(watchdog, "_alive", lambda a: True)

    watchdog.start()
    time.sleep(0.3)
    watchdog.stop()
    watchdog.join(timeout=2)

    assert watchdog.restarts == 0


def test_alive_probe_fails_fast_and_restores_proxy_env(monkeypatch: Any) -> None:
    """A dead port fails the probe, and the probe puts the proxy env back."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    monkeypatch.setattr(coord, "PROBE_CONNECT_TIMEOUT_SEC", 0.1)
    monkeypatch.setenv("HTTP_PROXY", "http://example.invalid:1")
    watchdog = coord._ServerWatchdog([], [], interval_sec=99)
    assert watchdog._alive(SimpleNamespace(host="127.0.0.1", port=9, health_port=9)) is False
    assert os.environ.get("HTTP_PROXY") == "http://example.invalid:1"


def _mini_config(output_dir: str, **run_extra: Any) -> dict:
    return {
        "benchmark": {"name": "libero", "suite": "libero_10", "task_ids": [0], "episodes_per_task": 1},
        "servers": [{"gpus": [0]}],
        "pools": {"cpu_sim": {"n_sims_per_server": 1}},
        "run": {"output_dir": output_dir, **run_extra},
    }


def test_run_refuses_to_clobber_a_finished_run(tmp_path: Any) -> None:
    """An existing coordinator_result.json means "already run" -- refuse unless resuming."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    out = tmp_path / "out"
    out.mkdir()
    (out / "coordinator_result.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        coord.run(_mini_config(str(out)), "")
    assert "already exists" in str(excinfo.value)


def test_run_allows_a_finished_dir_when_resuming(monkeypatch: Any, tmp_path: Any) -> None:
    """Run test_run_allows_a_finished_dir_when_resuming."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    out = tmp_path / "out"
    out.mkdir()
    (out / "coordinator_result.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(coord, "start_server", lambda args, env=None: _FakeProc(0))
    monkeypatch.setattr(coord, "wait_healthz", lambda *args, **kwargs: None)
    monkeypatch.setattr(coord, "_launch_unit", lambda *args, **kwargs: _FakeProc(0))
    monkeypatch.setattr(coord, "short_shards", lambda *args, **kwargs: [])
    result = coord.run(_mini_config(str(out), resume=True), "")
    assert result["n_units"] == 1


def test_policy_timeout_warning_fires_only_when_below_the_floor(capsys: Any) -> None:
    """The floor is N x service_ms x safety; warn below it, stay quiet above (or unknown)."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    coord._warn_policy_timeout({"timeouts": {"service_ms": 500, "policy_call_ms": 5000}}, 16)
    assert "below the queue-wait floor" in capsys.readouterr().err

    coord._warn_policy_timeout({"timeouts": {"service_ms": 500, "policy_call_ms": 60000}}, 16)
    assert capsys.readouterr().err == ""

    coord._warn_policy_timeout({"timeouts": {"policy_call_ms": 5000}}, 16)  # no service_ms -> skipped
    assert capsys.readouterr().err == ""


def test_watchdog_gives_up_after_repeated_failed_restarts(monkeypatch: Any) -> None:
    """A server that cannot come back is not restarted forever -- it is given up on."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("cannot start")

    monkeypatch.setattr(coord, "start_server", lambda args, env=None: _FakeProc(0))
    monkeypatch.setattr(coord, "wait_healthz", boom)
    args = SimpleNamespace(host="127.0.0.1", port=14560, health_port=14561, server_start_timeout_sec=5)
    watchdog = coord._ServerWatchdog([(_FakeProc(1), args)], [0], interval_sec=0.05, probe_interval_sec=999)

    watchdog.start()
    time.sleep(0.6)
    watchdog.stop()
    watchdog.join(timeout=2)

    assert 0 in watchdog.given_up
    assert watchdog.restarts == 0  # nothing ever came back


def test_run_exits_nonzero_when_a_server_was_given_up(monkeypatch: Any, tmp_path: Any) -> None:
    """Run test_run_exits_nonzero_when_a_server_was_given_up."""
    import sys as _sys

    from loongforge.evaluation.embodied.orchestrator import coordinator as coord
    from loongforge.evaluation.embodied.orchestrator import run as run_mod

    cfg = tmp_path / "c.yaml"
    cfg.write_text("coordinator: {}\n", encoding="utf-8")
    monkeypatch.setattr(_sys, "argv", ["run", "--config", str(cfg)])
    monkeypatch.setattr(run_mod, "load_config", lambda path: {"coordinator": {}})
    monkeypatch.setattr(coord, "run", lambda config, path: {"validation": {"ok": True}, "servers_given_up": [0]})
    with pytest.raises(SystemExit) as excinfo:
        run_mod.main()
    assert excinfo.value.code == 2


def test_watchdog_terminates_a_hung_server_before_restarting(monkeypatch: Any) -> None:
    """A hung server still holds its port, so it must be terminated before the rebind."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    monkeypatch.setattr(coord, "start_server", lambda args, env=None: _FakeProc(None))
    monkeypatch.setattr(coord, "wait_healthz", lambda *args, **kwargs: None)
    args = SimpleNamespace(host="127.0.0.1", port=14560, health_port=14561, server_start_timeout_sec=5)
    hung = _FakeProc(None)  # process alive, but wedged
    watchdog = coord._ServerWatchdog([(hung, args)], [0], interval_sec=0.05, probe_interval_sec=0.0)
    monkeypatch.setattr(watchdog, "_alive", lambda a: False)

    watchdog.start()
    time.sleep(0.5)
    watchdog.stop()
    watchdog.join(timeout=2)

    assert hung.terminated  # otherwise the new server cannot bind the port
    assert watchdog.restarts >= 1


def test_run_tears_down_servers_when_startup_fails(monkeypatch: Any, tmp_path: Any) -> None:
    """A failure before the watchdog starts must still terminate the servers.

    Regression: ``watchdog.join()`` on a never-started thread raised, and that
    exception skipped the teardown loop, leaking a policy server per GPU.
    """
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    server = _FakeProc(None)  # alive
    monkeypatch.setattr(coord, "start_server", lambda args, env=None: server)

    def never_healthy(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("never healthy")

    monkeypatch.setattr(coord, "wait_healthz", never_healthy)
    config = {
        "benchmark": {"name": "libero", "suite": "libero_10", "task_ids": [0], "episodes_per_task": 1},
        "servers": [{"gpus": [0]}],
        "pools": {"cpu_sim": {"n_sims_per_server": 1}},
        "run": {"output_dir": str(tmp_path)},
    }
    with pytest.raises(RuntimeError, match="never healthy"):
        coord.run(config, "")
    assert server.terminated  # not leaked


def test_port_preflight_reports_the_conflict() -> None:
    """A taken port must fail fast with the port number, not "server not healthy"."""
    import socket

    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("", 0))
        listener.listen(1)
        taken = listener.getsockname()[1]
        with pytest.raises(SystemExit, match=str(taken)):
            coord._assert_ports_free([taken])


def test_port_preflight_accepts_a_released_port() -> None:
    """SO_REUSEADDR semantics: a just-closed (TIME_WAIT) socket is not a conflict."""
    import socket

    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("", 0))
        released = probe.getsockname()[1]
    coord._assert_ports_free([released])  # must not raise


def test_kill_tree_reaps_the_grandchild(tmp_path) -> None:
    """A unit wrapper spawns the benchmark; killing the wrapper alone leaks it."""
    import os
    import subprocess
    import sys
    import time

    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    if not os.path.isdir("/proc"):
        pytest.skip("needs /proc to observe the child tree")

    script = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'])\n"
        "open(sys.argv[1], 'w').write(str(child.pid))\n"
        "time.sleep(300)\n"
    )
    pidfile = tmp_path / "child.pid"
    proc = subprocess.Popen([sys.executable, "-c", script, str(pidfile)], start_new_session=True)
    try:
        for _ in range(200):
            if pidfile.exists() and pidfile.read_text().strip():
                break
            time.sleep(0.05)
        grandchild = int(pidfile.read_text())

        def alive(pid: int) -> bool:
            """A zombie is dead: the container's reaper may never collect it."""
            try:
                state = open(f"/proc/{pid}/stat").read().split(") ", 1)[1][0]
            except (OSError, IndexError):
                return False
            return state != "Z"

        assert alive(grandchild)

        coord._kill_tree(proc)

        for _ in range(40):
            if not alive(grandchild):
                break
            time.sleep(0.05)
        assert not alive(grandchild)
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill()


def test_resolve_placement_uses_gpu_pool_for_robotwin() -> None:
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    config = {
        "benchmark": {"name": "robotwin"},
        "servers": [{"gpus": [0, 1]}],
        "pools": {"gpu_sim": {"n_sims_per_server": 3}},
    }
    server_gpus, n_per_server, sim_gpus, placement, is_gpu = coord._resolve_placement(config)
    assert server_gpus == [0, 1]
    assert n_per_server == 3
    assert sim_gpus == [0, 1]  # co_locate by default
    assert placement == "co_locate"
    assert is_gpu is True


def test_resolve_placement_uses_cpu_pool_for_libero() -> None:
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    config = {
        "benchmark": {"name": "libero"},
        "servers": [{"gpus": [2]}],
        "pools": {"cpu_sim": {"n_sims_per_server": 7}},
    }
    server_gpus, n_per_server, sim_gpus, placement, is_gpu = coord._resolve_placement(config)
    assert (server_gpus, n_per_server, sim_gpus, placement, is_gpu) == ([2], 7, [2], "co_locate", False)


def test_cpu_sim_family_warns_when_only_gpu_sim_pool_is_set(capsys) -> None:
    """LIBERO copied from a RoboTwin template: N would silently fall back to 1."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    config = {
        "benchmark": {"name": "libero_10"},
        "servers": [{"gpus": [0, 1]}],
        "pools": {"gpu_sim": {"n_sims_per_server": 16}},
    }
    _server_gpus, n_per_server, _sim_gpus, _placement, is_gpu = coord._resolve_placement(config)
    assert n_per_server == 1  # unchanged behaviour, but no longer silent
    assert is_gpu is False
    out = capsys.readouterr().out
    assert "pools.gpu_sim is set but this benchmark family reads pools.cpu_sim" in out

    # The right key still works and stays quiet.
    ok = {**config, "pools": {"cpu_sim": {"n_sims_per_server": 16}}}
    assert coord._resolve_placement(ok)[1] == 16
    assert capsys.readouterr().out == ""


def test_gpu_sim_family_warns_when_only_cpu_sim_pool_is_set(capsys) -> None:
    """The same typo in the other direction (RoboTwin configured as cpu_sim)."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    config = {
        "benchmark": {"name": "robotwin"},
        "servers": [{"gpus": [0]}],
        "pools": {"cpu_sim": {"n_sims_per_server": 4}},
    }
    # Legacy cross-fallback: the GPU-sim lookup also reads cpu_sim, so N=4 here
    # rather than 1. The point of the test is that it is no longer silent.
    assert coord._resolve_placement(config)[1] == 4
    assert "pools.cpu_sim is set but this benchmark family reads pools.gpu_sim" in capsys.readouterr().out


def test_separate_placement_requires_sim_gpus() -> None:
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    config = {
        "benchmark": {"name": "robotwin"},
        "servers": [{"gpus": [0]}],
        "pools": {"gpu_sim": {"n_sims_per_server": 1, "placement": "separate"}},
    }
    with pytest.raises(ValueError, match="sim_gpus"):
        coord._resolve_placement(config)


def test_separate_placement_rejects_gpu_overlap() -> None:
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    config = {
        "benchmark": {"name": "robotwin"},
        "servers": [{"gpus": [0, 1]}],
        "pools": {"gpu_sim": {"n_sims_per_server": 1, "placement": "separate", "sim_gpus": [1, 2]}},
    }
    with pytest.raises(ValueError, match="both a server and sims"):
        coord._resolve_placement(config)


def test_separate_placement_cpu_sim_uses_sim_gpus() -> None:
    """LIBERO can host its EGL renderers on cards the policy server does not own."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    config = {
        "benchmark": {"name": "libero"},
        "servers": [{"gpus": [0]}],
        "pools": {
            "cpu_sim": {
                "n_sims_per_server": 8,
                "placement": "separate",
                "sim_gpus": [1, 2, 3, 4, 5, 6, 7],
            }
        },
    }
    server_gpus, n_per_server, sim_gpus, placement, is_gpu = coord._resolve_placement(config)
    assert server_gpus == [0]
    assert n_per_server == 8
    assert sim_gpus == [1, 2, 3, 4, 5, 6, 7]
    assert placement == "separate"
    assert is_gpu is False


def test_separate_placement_cpu_sim_requires_sim_gpus() -> None:
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    config = {
        "benchmark": {"name": "libero"},
        "servers": [{"gpus": [0]}],
        "pools": {"cpu_sim": {"n_sims_per_server": 1, "placement": "separate"}},
    }
    with pytest.raises(ValueError, match="pools.cpu_sim.sim_gpus"):
        coord._resolve_placement(config)


def test_separate_placement_cpu_sim_rejects_gpu_overlap() -> None:
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    config = {
        "benchmark": {"name": "libero"},
        "servers": [{"gpus": [0]}],
        "pools": {"cpu_sim": {"n_sims_per_server": 1, "placement": "separate", "sim_gpus": [0, 1]}},
    }
    with pytest.raises(ValueError, match="both a server and sims"):
        coord._resolve_placement(config)


def test_build_slots_co_locate_pins_worker_to_its_server_gpu() -> None:
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    # Sim-layer major: one slot per GPU per layer (not grouped by GPU).
    slots = coord._build_slots([0, 1], 2, [0, 1], "co_locate", ["ws://a", "ws://b"])
    assert slots == [("ws://a", 0), ("ws://b", 1), ("ws://a", 0), ("ws://b", 1)]


def test_build_slots_separate_spreads_workers_over_sim_gpus() -> None:
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    slots = coord._build_slots([0, 1], 2, [4, 5], "separate", ["ws://a", "ws://b"])
    assert slots == [("ws://a", 4), ("ws://b", 5), ("ws://a", 4), ("ws://b", 5)]


def test_build_slots_dispatch_order_spreads_across_gpus() -> None:
    """Popping free slots from the end must hit distinct GPUs first.

    A job with fewer units than slots should use every card, not pack onto the
    highest-numbered ones (regression for the episodes_per_chunk packing bug).
    """
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    g = 8
    slots = coord._build_slots(list(range(g)), 8, list(range(g)), "co_locate",
                               [f"ws://s{i}" for i in range(g)])
    assert len(slots) == g * 8
    # _run_batch does free_slots.pop() (from the end); inspect the first g pops.
    first_g_gpus = [slots[-1 - i][1] for i in range(g)]
    assert sorted(first_g_gpus) == list(range(g))  # one unit per GPU


def test_gpu_vram_budget_rejects_too_many_sims() -> None:
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    config = {
        "resources": {"gpu_sim": {"vram_total_mb": 80_000, "vram_per_sim_mb": 5_500, "vram_model_mb": 16_000}},
    }
    coord._validate_gpu_resources(config, 11, True)  # 76.5GB: fits
    with pytest.raises(ValueError, match="vram_total_mb"):
        coord._validate_gpu_resources(config, 12, True)  # 82GB: does not


def test_separate_placement_budgets_the_model_on_its_own_card() -> None:
    """The sim cards no longer carry the model, and the server card is checked alone."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    config = {
        "resources": {
            "gpu_sim": {
                "vram_total_mb": 80_000,
                "vram_per_sim_mb": 5_500,
                "vram_model_mb": 16_000,
                "server_vram_total_mb": 80_000,
            }
        },
    }
    # 12 x 5.5GB = 66GB fits on a sim card once the model is elsewhere.
    coord._validate_gpu_resources(config, 12, True, "separate")
    oversized = {
        "resources": {
            "gpu_sim": {
                "vram_total_mb": 80_000,
                "vram_per_sim_mb": 5_500,
                "vram_model_mb": 90_000,
                "server_vram_total_mb": 80_000,
            }
        },
    }
    with pytest.raises(ValueError, match="server_vram_total_mb"):
        coord._validate_gpu_resources(oversized, 1, True, "separate")


def test_shard_config_pins_worker_gpu_only_when_requested() -> None:
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    base = {"benchmark": {"name": "robotwin"}, "run": {}}
    shard = _shard("robotwin/seed=1", {}, 1)
    pinned = coord._shard_config(base, shard, "ws://h:1", "/tmp/out", gpu=3, pin_gpu=True)
    unpinned = coord._shard_config(base, shard, "ws://h:1", "/tmp/out", gpu=3, pin_gpu=False)
    assert pinned["run"]["cuda_visible_devices"] == "3"
    assert "cuda_visible_devices" not in unpinned["run"]


def test_run_does_not_retry_a_unit_that_wrote_every_episode(monkeypatch: Any, tmp_path: Any) -> None:
    """A non-zero exit code after all episodes were recorded must not re-run the unit."""
    import json
    from pathlib import Path

    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    launches: dict[int, int] = {}

    def fake_launch(config: Any, shard: Any, index: int, url: str, output_dir: Any, tmp: Any, **kwargs: Any) -> _FakeProc:
        launches[index] = launches.get(index, 0) + 1
        worker = Path(output_dir) / f"worker_{index}"
        worker.mkdir(parents=True, exist_ok=True)
        patch = (shard.get("overrides") or {}).get("benchmark") or {}
        episode = int(patch.get("episode_offset") or patch.get("start_seed") or index)
        record = {"episode_id": f"task/{episode}", "success": False}
        (worker / "results.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
        return _FakeProc(1)  # benchmark exits non-zero on a model failure

    monkeypatch.setattr(coord, "_launch_unit", fake_launch)
    monkeypatch.setattr(coord, "start_server", lambda args, env=None: _FakeProc(0))
    monkeypatch.setattr(coord, "wait_healthz", lambda *args, **kwargs: None)
    monkeypatch.setattr(coord, "_aggregate", lambda *args, **kwargs: {})
    monkeypatch.setattr(coord, "short_shards", lambda *args, **kwargs: [])

    config = {
        "benchmark": {"name": "libero", "suite": "libero_10", "task_ids": [0], "episodes_per_task": 2},
        "servers": [{"gpus": [0]}],
        "pools": {"cpu_sim": {"n_sims_per_server": 1}},
        "run": {"output_dir": str(tmp_path)},
    }
    result = coord.run(config, "")
    assert all(count == 1 for count in launches.values())  # no retry
    assert result["failed_units"] == []


def test_shard_config_makes_ckpt_setting_unique_per_worker() -> None:
    """RoboTwin's official result dir is keyed by ckpt_setting; workers must not collide."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    base = {"benchmark": {"name": "robotwin"}, "run": {"ckpt_setting": "pi05_robotwin2"}}
    shard = _shard("robotwin/seed=1", {}, 1)
    unique = coord._shard_config(base, shard, "ws://h:1", "/tmp/out", worker_index=3)
    plain = coord._shard_config(base, shard, "ws://h:1", "/tmp/out")
    assert unique["run"]["ckpt_setting"] == "pi05_robotwin2_w3"
    assert plain["run"]["ckpt_setting"] == "pi05_robotwin2"


def test_sigterm_handler_turns_into_system_exit() -> None:
    """SIGTERM must raise SystemExit, otherwise ``run``'s ``finally`` never runs.

    The default disposition kills the process outright: killing the coordinator
    once left eight policy servers and a live sim behind.
    """
    import signal

    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    previous = coord._install_sigterm_cleanup()
    try:
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        with pytest.raises(SystemExit) as excinfo:
            handler(signal.SIGTERM, None)
        assert excinfo.value.code == 128 + signal.SIGTERM
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


def test_repair_shards_split_a_robotwin_consume_shard() -> None:
    """A repair round has idle slots; a ten-episode unit must not serialize the tail."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    shard = {
        "id": "dump_bin_bigbin/demo_randomized/seed=100000-100009",
        "overrides": {"benchmark": {
            "task_name": "dump_bin_bigbin", "task_config": "demo_randomized",
            "start_seed": 100000, "test_num": 10, "seed_stride": 100,
            "offline_expert_check_offset": 40,
        }},
        "expected": 10,
    }
    subs = coord._repair_shards(shard, 1)
    assert len(subs) == 10
    assert [s["overrides"]["benchmark"]["offline_expert_check_offset"] for s in subs] == list(range(40, 50))
    assert all(s["overrides"]["benchmark"]["test_num"] == 1 for s in subs)
    assert all(s["expected"] == 1 for s in subs)
    # The id stays: short_shards unions the records of every unit that carries it.
    assert {s["id"] for s in subs} == {shard["id"]}


def test_repair_shards_split_a_libero_shard_and_keep_the_remainder() -> None:
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    shard = {
        "id": "libero_10/task=3/eps=0-4",
        "overrides": {"benchmark": {"suite": "libero_10", "task_ids": [3],
                                    "episode_offset": 0, "episodes_per_task": 5}},
        "expected": 5,
    }
    subs = coord._repair_shards(shard, 2)
    assert [s["overrides"]["benchmark"]["episode_offset"] for s in subs] == [0, 2, 4]
    assert [s["expected"] for s in subs] == [2, 2, 1]


def _libero_unit_requests(shard: dict) -> list:
    """(task, episode) pairs a LIBERO unit requests, matching libero_runner.run_batch."""
    patch = shard["overrides"]["benchmark"]
    start = int(patch.get("episode_offset") or 0)
    count = int(patch.get("episodes_per_task") or 0)
    return [
        (int(task), episode)
        for task in patch.get("task_ids") or []
        for episode in range(start, start + count)
    ]


def _grouped_libero_shard() -> dict:
    return {
        "id": "libero_10/task=0-1/eps=0-1",
        "overrides": {"benchmark": {"suite": "libero_10", "task_ids": [0, 1],
                                    "episode_offset": 0, "episodes_per_task": 2}},
        "expected": 4,
    }


def test_repair_shards_split_a_grouped_libero_shard_per_task() -> None:
    """Offset and count are per task in a grouped shard, so expected must not drive the slice."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    shard = _grouped_libero_shard()
    subs = coord._repair_shards(shard, 1)
    assert [s["overrides"]["benchmark"]["task_ids"] for s in subs] == [[0], [0], [1], [1]]
    assert [_libero_unit_requests(s) for s in subs] == [[(0, 0)], [(0, 1)], [(1, 0)], [(1, 1)]]
    assert [s["expected"] for s in subs] == [1, 1, 1, 1]
    assert all(len(_libero_unit_requests(s)) == s["expected"] for s in subs)
    # The id stays: short_shards unions the records of every unit that carries it.
    assert {s["id"] for s in subs} == {shard["id"]}
    # A chunk that already covers the whole shard leaves it grouped.
    assert coord._repair_shards(shard, 4) == [shard]
    # A chunk smaller than the group but not the task yields one unit per task.
    wide = {
        "id": "libero_10/task=0-1/eps=0-3",
        "overrides": {"benchmark": {"suite": "libero_10", "task_ids": [0, 1],
                                    "episode_offset": 0, "episodes_per_task": 4}},
        "expected": 8,
    }
    subs = coord._repair_shards(wide, 6)
    assert [_libero_unit_requests(s) for s in subs] == [
        [(0, episode) for episode in range(4)],
        [(1, episode) for episode in range(4)],
    ]
    assert [s["expected"] for s in subs] == [4, 4]


def test_repair_shards_grouped_libero_respects_offset_and_tail() -> None:
    """A non-zero start and a short tail chunk keep the per-task episode range intact."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    shard = {
        "id": "libero_10/task=2-5/eps=3-5",
        "overrides": {"benchmark": {"suite": "libero_10", "task_ids": [2, 5],
                                    "episode_offset": 3, "episodes_per_task": 3}},
        "expected": 6,
    }
    subs = coord._repair_shards(shard, 2)
    assert [
        (s["overrides"]["benchmark"]["task_ids"], s["overrides"]["benchmark"]["episode_offset"],
         s["overrides"]["benchmark"]["episodes_per_task"], s["expected"])
        for s in subs
    ] == [([2], 3, 2, 2), ([2], 5, 1, 1), ([5], 3, 2, 2), ([5], 5, 1, 1)]
    assert all(len(_libero_unit_requests(s)) == s["expected"] for s in subs)


def test_repair_shards_leave_a_grouped_libero_shard_alone_under_per_task() -> None:
    """Without snapshots per_task cannot split a task across processes; snapshots make it safe."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    shard = _grouped_libero_shard()
    config = {"benchmark": {"name": "libero", "env_seed_mode": "per_task"}}
    assert coord._repair_shards(shard, 1, config=config) == [shard]

    snapshots = {"benchmark": {"name": "libero", "env_seed_mode": "per_task",
                               "scene_snapshot_dir": "/tmp/scene_snapshots"}}
    subs = coord._repair_shards(shard, 1, config=snapshots)
    assert [_libero_unit_requests(s) for s in subs] == [[(0, 0)], [(0, 1)], [(1, 0)], [(1, 1)]]


def test_repair_shards_grouped_shard_ignores_unrecoverable_slot_ids() -> None:
    """Slot ids are one task's episode indexes; a grouped shard re-splits as a whole."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    shard = _grouped_libero_shard()
    subs = coord._repair_shards(shard, 1, slots=[0, 3])
    assert [_libero_unit_requests(s) for s in subs] == [[(0, 0)], [(0, 1)], [(1, 0)], [(1, 1)]]
    assert all("repair_slot" not in s["overrides"]["benchmark"] for s in subs)


def test_repair_shards_grouped_libero_repair_validates() -> None:
    """Repair units cover exactly the short shard's episodes, so validate() stays clean."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord
    from loongforge.evaluation.embodied.orchestrator import planning
    from loongforge.evaluation.embodied.orchestrator.validation import validate

    config = {
        "benchmark": {
            "name": "libero",
            "suite": "libero_10",
            "task_ids": [0, 1],
            "episodes_per_task": 4,
            "episodes_per_chunk": 2,
            "tasks_per_unit": 2,
        }
    }
    plan = planning.plan_libero(config, 4)
    assert [(s["overrides"]["benchmark"]["episode_offset"], s["expected"]) for s in plan] == [(0, 4), (2, 4)]
    first, second = plan

    def records_for(shard: dict) -> list:
        return [
            {"episode_id": f"libero/libero_10/task={task}/episode={episode}"}
            for task, episode in _libero_unit_requests(shard)
        ]

    # The first shard completed; the second only ran its first episode per task.
    second_partial = records_for(second)[:2]
    repair = coord._repair_shards(second, 1, config=config)
    assert [_libero_unit_requests(s) for s in repair] == [[(0, 2)], [(0, 3)], [(1, 2)], [(1, 3)]]
    assert all(len(_libero_unit_requests(s)) == s["expected"] for s in repair)

    expected_by_shard = {s["id"]: s["expected"] for s in plan}
    launched = [first["id"], second["id"], *(s["id"] for s in repair)]
    records = [records_for(first), second_partial, *(records_for(s) for s in repair)]
    report = validate(expected_by_shard, launched, records)
    assert report["ok"] is True
    assert report["expected"] == report["actual"] == 8
    assert report["duplicates"] == 0


def test_repair_shards_leave_an_unsplittable_shard_alone() -> None:
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    shard = {"id": "x", "overrides": {"benchmark": {"suite": "calvin"}}, "expected": 10}
    assert coord._repair_shards(shard, 1) == [shard]
    # Nothing to gain when the chunk already covers the shard.
    tw = {"id": "y", "overrides": {"benchmark": {"episode_offset": 0, "episodes_per_task": 3}},
          "expected": 3}
    assert coord._repair_shards(tw, 5) == [tw]


def test_repair_shards_only_redispatches_the_missing_slots() -> None:
    """A short shard re-runs its gaps, not the episodes that already ran."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    shard = {
        "id": "dump_bin_bigbin/demo_randomized/seed=100000-100099",
        "overrides": {"benchmark": {
            "task_name": "dump_bin_bigbin", "task_config": "demo_randomized",
            "start_seed": 100000, "test_num": 10, "seed_stride": 100,
            "offline_expert_check_offset": 70,
        }},
        "expected": 10,
    }
    subs = coord._repair_shards(shard, 1, slots=[1, 4])
    assert [s["overrides"]["benchmark"]["offline_expert_check_offset"] for s in subs] == [71, 74]
    assert [s["overrides"]["benchmark"]["repair_slot"] for s in subs] == [1, 4]
    assert all(s["overrides"]["benchmark"]["test_num"] == 1 for s in subs)
    assert [s["expected"] for s in subs] == [1, 1]
    assert {s["id"] for s in subs} == {shard["id"]}


def test_missing_slots_uses_episode_idx_then_repair_slot() -> None:
    """Main units say which slots ran; repair units would otherwise all look like slot 0."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    main = {
        "id": "t/demo_randomized/seed=0-9",
        "overrides": {"benchmark": {"offline_expert_check_offset": 0, "test_num": 10}},
        "expected": 10,
    }
    records = [
        {"episode_idx": i, "episode_id": f"t/ep={i}"} for i in (0, 1, 2, 4, 5, 6, 7, 8, 9)
    ]
    assert coord._missing_slots(main["id"], 10, [main], [records]) == [3]

    repair = {
        "id": "t/demo_randomized/seed=0-9",
        "overrides": {"benchmark": {"offline_expert_check_offset": 3, "test_num": 1,
                                    "repair_slot": 3}},
        "expected": 1,
    }
    assert coord._missing_slots(repair["id"], 10, [main, repair], [records, []]) == [3]
    # Nothing left: the caller treats None as "no targeted repair needed".
    assert coord._missing_slots(
        repair["id"], 10, [main, repair], [records, [{"episode_idx": 0, "episode_id": "t/ep=3"}]]
    ) is None


def test_missing_slots_ignores_a_repair_that_repeated_another_slot() -> None:
    """A duplicate episode does not fill the slot it was dispatched for."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    main = {
        "id": "t/demo_randomized/seed=0-9",
        "overrides": {"benchmark": {"offline_expert_check_offset": 0, "test_num": 10}},
        "expected": 10,
    }
    records = [{"episode_idx": i, "episode_id": f"t/ep={i}"} for i in range(9)]  # slots 0..8
    repair = {
        "id": "t/demo_randomized/seed=0-9",
        "overrides": {"benchmark": {"offline_expert_check_offset": 9, "test_num": 1,
                                    "repair_slot": 9}},
        "expected": 1,
    }
    # The "slot 9" repair replayed slot 8's episode, which is deduped.
    repeated = [{"episode_idx": 0, "episode_id": "t/ep=8"}]
    assert coord._missing_slots(main["id"], 10, [main, repair], [records, repeated]) == [9]
    # A fresh episode does cover it.
    fresh = [{"episode_idx": 0, "episode_id": "t/ep=9"}]
    assert coord._missing_slots(main["id"], 10, [main, repair], [records, fresh]) is None


def test_missing_slots_gives_up_when_the_benchmark_has_no_cache_index() -> None:
    """Without a RoboTwin cache offset the caller must fall back to the whole shard."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    libero = {"id": "libero_10/task=3/eps=0-4",
              "overrides": {"benchmark": {"episode_offset": 0, "episodes_per_task": 5}},
              "expected": 5}
    assert coord._missing_slots(libero["id"], 5, [libero], [[{"episode_idx": 0}]]) is None


def test_run_does_not_retry_a_unit_that_gave_up(monkeypatch: Any, tmp_path: Any) -> None:
    """Exhausted candidates are deterministic: a second launch repeats the same seeds."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    launches: dict[int, int] = {}

    def fake_launch(config: Any, shard: Any, index: int, url: str, output_dir: Any, tmp: Any, **kwargs: Any) -> _FakeProc:
        launches[index] = launches.get(index, 0) + 1
        return _FakeProc(coord.GAVE_UP_RETURNCODE)

    monkeypatch.setattr(coord, "_launch_unit", fake_launch)
    monkeypatch.setattr(coord, "start_server", lambda args, env=None: _FakeProc(0))
    monkeypatch.setattr(coord, "wait_healthz", lambda *args, **kwargs: None)
    monkeypatch.setattr(coord, "_aggregate", lambda *args, **kwargs: {})
    monkeypatch.setattr(coord, "short_shards", lambda *args, **kwargs: [])

    config = {
        "benchmark": {"name": "libero", "suite": "libero_10", "task_ids": [0], "episodes_per_task": 2},
        "servers": [{"gpus": [0]}],
        "pools": {"cpu_sim": {"n_sims_per_server": 1}},
        "run": {"output_dir": str(tmp_path)},
    }
    result = coord.run(config, "")
    assert launches[0] == 1  # gave up -> no blind re-launch
    assert result["failed_units"] == [0, 1]



def test_launch_unit_pins_the_cpu_sim_render_gpu(monkeypatch: Any, tmp_path: Any) -> None:
    """CPU-sim workers render on one GPU instead of all piling onto device 0."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    captured: dict = {}

    def fake_popen(args: Any, **kwargs: Any) -> _FakeProc:
        captured["args"] = args
        captured["env"] = kwargs.get("env")
        return _FakeProc(0)

    monkeypatch.setattr(coord.subprocess, "Popen", fake_popen)
    config = {"benchmark": {"name": "libero", "suite": "libero_10"}, "run": {"output_dir": str(tmp_path)}}
    shard = {"id": "x", "overrides": {"benchmark": {"suite": "libero_10", "episodes_per_task": 1}}, "expected": 1}

    coord._launch_unit(config, shard, 0, None, tmp_path, tmp_path, sim_gpu=3)
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "3"
    assert captured["env"]["MUJOCO_EGL_DEVICE_ID"] == "3"

    captured.clear()
    coord._launch_unit(config, shard, 0, None, tmp_path, tmp_path)
    # No sim GPU to pin, and no timing requested: the unit inherits the parent env.
    assert "CUDA_VISIBLE_DEVICES" not in captured["env"]
    assert "LOONGFORGE_EVAL_TIMING_PATH" not in captured["env"]


def test_probe_ping_timeout_is_configurable(monkeypatch: Any) -> None:
    """A ping queues behind N inferences, so the budget must be settable."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    seen: dict = {}

    class _Client:
        def __init__(self, **kwargs: Any) -> None:
            """Run __init__."""

        def ping(self, timeout: float = 0.0) -> dict:
            """Run ping."""
            seen["timeout"] = timeout
            return {"ok": True}

    monkeypatch.setattr(coord, "PolicyClient", _Client)
    watchdog = coord._ServerWatchdog([], [], ping_timeout_sec=42.0)
    args = SimpleNamespace(host="127.0.0.1", port=6000)
    assert watchdog._alive(args) is True
    assert seen["timeout"] == 42.0
    # Default stays the historical constant.
    assert coord._ServerWatchdog([], [])._ping_timeout_sec == coord.PROBE_PING_TIMEOUT_SEC


def test_launch_unit_gives_each_worker_its_own_client_timing_file(monkeypatch: Any, tmp_path: Any) -> None:
    """Resident calibration needs per-unit client samples, not the server's file."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    captured: dict = {}

    def fake_popen(args: Any, **kwargs: Any) -> _FakeProc:
        captured["env"] = kwargs.get("env")
        return _FakeProc(0)

    monkeypatch.setattr(coord.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("LOONGFORGE_EVAL_TIMING", "1")
    monkeypatch.setenv("LOONGFORGE_EVAL_TIMING_PATH", "/tmp/server_timing.json")
    config = {"benchmark": {"name": "libero", "suite": "libero_10"}, "run": {"output_dir": str(tmp_path)}}
    shard = {"id": "x", "overrides": {"benchmark": {"suite": "libero_10", "episodes_per_task": 1}}, "expected": 1}

    coord._launch_unit(config, shard, 2, None, tmp_path, tmp_path)

    assert captured["env"]["LOONGFORGE_EVAL_TIMING_PATH"] == str(tmp_path / "worker_2" / "client_timing.json")


def test_external_urls_accepts_a_single_url_or_a_pool() -> None:
    """Both spellings normalise to a list; no key means we own the servers."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    assert coord._external_urls({"server": {"external_url": "ws://h:1"}}) == ["ws://h:1"]
    assert coord._external_urls({"server": {"external_urls": ["ws://h:1", "ws://h:2"]}}) == [
        "ws://h:1",
        "ws://h:2",
    ]
    assert coord._external_urls({"server": {"port": 6000}}) == []


def test_run_with_resident_servers_owns_nothing(monkeypatch: Any, tmp_path: Any) -> None:
    """A resident service is never started, probed for restart, or terminated."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    def boom(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the coordinator must not touch a resident server")

    probed: list = []
    monkeypatch.setattr(coord, "start_server", boom)
    monkeypatch.setattr(coord, "_assert_ports_free", boom)
    monkeypatch.setattr(coord, "_terminate", boom)
    monkeypatch.setattr(coord, "_launch_unit", lambda *args, **kwargs: _FakeProc(0))
    monkeypatch.setattr(coord, "short_shards", lambda *args, **kwargs: [])
    monkeypatch.setattr(coord, "wait_healthz", lambda url, *a, **k: probed.append(url))

    config = _mini_config(str(tmp_path / "out"))
    config["server"] = {"external_urls": ["ws://127.0.0.1:6000"]}
    result = coord.run(config, "")

    assert result["external_urls"] == ["ws://127.0.0.1:6000"]
    # Health port follows the server port + 1, and the probe never restarts anything.
    assert probed == ["http://127.0.0.1:6001/healthz"]
    assert not (tmp_path / "out" / "server_0.json").exists()


def test_run_starts_its_own_servers_without_external_urls(monkeypatch: Any, tmp_path: Any) -> None:
    """The default path is unchanged: the coordinator owns one server per GPU."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    started: list = []
    monkeypatch.setattr(coord, "start_server", lambda args, env=None: started.append(args) or _FakeProc(0))
    monkeypatch.setattr(coord, "wait_healthz", lambda *args, **kwargs: None)
    monkeypatch.setattr(coord, "_launch_unit", lambda *args, **kwargs: _FakeProc(0))
    monkeypatch.setattr(coord, "short_shards", lambda *args, **kwargs: [])

    result = coord.run(_mini_config(str(tmp_path / "out")), "")

    assert len(started) == 1 and result["external_urls"] == []


@pytest.mark.parametrize("process_rc", [0, 1])
def test_actual_batch_retries_rejected_full_records(tmp_path, monkeypatch, process_rc):
    import json
    import subprocess
    import sys
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord
    from loongforge.evaluation.embodied.orchestrator.runners.robodojo import scheduling

    launches = []
    def launch(config, shard, index, url, output_dir, temporary, **kwargs):
        worker = output_dir / f"worker_{index}"
        worker.mkdir(exist_ok=True)
        rows = [{"episode_id": f"robodojo/t/layout{i}", "layout_id": i,
                 "success": False, "failure_reason": "not_successful"} for i in (4, 5)]
        (worker / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (worker / "robodojo_summary.json").write_text(
            json.dumps({"completed": False, "returncode": 1, "error": "completion rejected"}))
        process = subprocess.Popen([sys.executable, "-c", f"raise SystemExit({process_rc})"])
        launches.append(process)
        return process
    monkeypatch.setattr(coord, "_launch_unit", launch)
    shard = {"id": "t/eps=0-1", "expected": 2,
             "overrides": {"benchmark": {"layout_ids": [4, 5], "episode_offset": 0}}}
    rc, failed = coord._run_batch(
        {}, [shard], [0], [("unused", 0)], tmp_path, tmp_path, completion=scheduling.unit_completed,
    )
    assert rc[0] != 0 and failed == [0]
    assert len(launches) == coord.MAX_ATTEMPTS
    assert len((tmp_path / "worker_0" / "results.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize("mode", ["repair", "wrong_index", "no_summary", "rejected", "stale_summary"])
def test_public_normal_completion_gate_preserves_partial_recovery(tmp_path, monkeypatch, mode):
    import json

    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    monkeypatch.setattr(coord, "wait_healthz", lambda *args: None)
    attempts = []

    def launch(config, shard, index, url, output_dir, temporary, **kwargs):
        worker = output_dir / f"worker_{index}"
        worker.mkdir(exist_ok=True)
        summary = worker / "robodojo_summary.json"
        if mode == "stale_summary":
            summary.write_text(json.dumps({"completed": True, "returncode": 0, "run_id": "old"}))
        cfg = kwargs["build_config"](config, shard, url, str(worker), worker_index=index)
        assert not summary.exists()
        attempts.append((index, cfg))
        done = [(0, 9)]
        if mode != "repair" or len(attempts) > coord.MAX_ATTEMPTS:
            done.append((2 if mode == "wrong_index" else 1, 5))
        completed = len(done) == 2 and mode != "rejected"
        rows = [{
            "benchmark": "robodojo", "task_suite": "t", "seed": 17, "env_cfg_type": "custom",
            "episode_id": f"robodojo/t/layout{layout}", "layout_id": layout, "episode_idx": ep,
            "run_id": cfg["run"]["run_id"], "planned_layout_id": 4 if ep == 0 else 5, "success": ep == 0,
        } for ep, layout in done]
        (worker / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        if mode not in {"no_summary", "stale_summary"}:
            summary.write_text(json.dumps({
                "completed": completed, "returncode": 0 if completed else 1,
                "run_id": cfg["run"]["run_id"], "n_episodes": len(rows),
            }))
        return _FakeProc(0)  # A zero exit does not replace authoritative completion.

    monkeypatch.setattr(coord, "_launch_unit", launch)
    config = {
        "benchmark": {"name": "robodojo", "task_episodes": {"t": 2}, "seed": 17, "env_cfg_type": "custom",
                      "task_layout_ids": {"t": [4, 5]}, "task_layout_pool": {"t": [9, 4, 7]},
                      "episodes_per_chunk": 2},
        "coordinator": {"max_repair_rounds": 1},
        "servers": [{"gpus": [0]}], "pools": {"gpu_sim": {"n_sims_per_server": 1}},
        "server": {"external_url": "ws://127.0.0.1:6000"},
        "run": {"output_dir": str(tmp_path), "run_id": "normal_test"},
    }
    result = coord.run(config)
    ok = mode == "repair"
    assert result["validation"]["ok"] is ok
    assert result["validation"]["completion_failed_shards"] == ([] if ok else ["t/eps=0-1"])
    assert result["summary"]["n_episodes"] == (1 if mode == "wrong_index" else 2)
    assert result["summary"]["successes"] == 1
    assert result["failed_units"] == ([] if ok else [0])
    assert result["repair_rounds"] == 1 and result["n_units_launched"] == 1
    assert len(attempts) == coord.MAX_ATTEMPTS + (1 if ok else coord.MAX_ATTEMPTS)
    assert {index for index, _ in attempts} == {0}
    assert len({cfg["run"]["run_id"] for _, cfg in attempts}) == 1
    assert len({cfg["run"]["layout_pool_path"] for _, cfg in attempts}) == 1
    for _, cfg in attempts:
        assert cfg["benchmark"]["layout_ids"] == [4, 5]
        assert cfg["benchmark"]["fallback_layout_ids"] == [9, 7]
        assert cfg["benchmark"]["episode_offset"] == 0
    assert not attempts[0][1]["run"].get("resume")
    assert all(cfg["run"]["resume"] for _, cfg in attempts[1:])
    saved_plan = json.loads((tmp_path / "plan.json").read_text())
    assert saved_plan["family"] == "robodojo" and saved_plan["launched"] == ["t/eps=0-1"]


def test_public_non_robodojo_completion_and_statistics_follow_master(tmp_path, monkeypatch):
    import json

    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    monkeypatch.setattr(coord, "wait_healthz", lambda *args: None)
    launches = []

    def launch(config, shard, index, url, output_dir, temporary, **kwargs):
        launches.append(index)
        worker = output_dir / f"worker_{index}"
        worker.mkdir(exist_ok=True)
        rows = [{"episode_id": "a", "success": True}, {"episode_id": "b", "success": False, "skipped": True}]
        (worker / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (worker / "robodojo_summary.json").write_text(json.dumps({"completed": False, "returncode": 1}))
        return _FakeProc(1)  # Nonzero can be an ordinary model failure, not a reason to rerun.

    monkeypatch.setattr(coord, "_launch_unit", launch)
    result = coord.run({
        "benchmark": {"name": "robotwin", "task_name": "t", "test_num": 2, "episodes_per_chunk": 2},
        "server": {"external_url": "ws://127.0.0.1:6000"},
        "run": {"output_dir": str(tmp_path)},
    })
    assert launches == [0]
    assert result["validation"]["ok"] and "completion_failed_shards" not in result["validation"]
    assert result["failed_units"] == [] and result["repair_rounds"] == 0
    assert result["summary"] == {"n_episodes": 2, "successes": 1, "success_rate": 0.5}


def test_run_batch_does_not_retry_gave_up_with_custom_completion(monkeypatch: Any, tmp_path: Any) -> None:
    """Deterministic rc=3 must fail fast even when a custom completion hook is installed."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    launches: dict[int, int] = {}

    def fake_launch(config: Any, shard: Any, index: int, url: str, output_dir: Any, tmp: Any, **kwargs: Any) -> _FakeProc:
        launches[index] = launches.get(index, 0) + 1
        return _FakeProc(coord.GAVE_UP_RETURNCODE)

    monkeypatch.setattr(coord, "_launch_unit", fake_launch)
    shards = [{"id": "s0", "overrides": {"benchmark": {}}, "expected": 1}]
    returncodes, failures = coord._run_batch(
        {"benchmark": {"name": "robodojo"}},
        shards,
        [0],
        [("ws://127.0.0.1:6000", 0)],
        tmp_path,
        tmp_path,
        60.0,
        completion=lambda out, idx, shard: False,
    )
    assert launches == {0: 1}
    assert returncodes == {0: coord.GAVE_UP_RETURNCODE}
    assert failures == [0]


def test_run_forwards_stagger_and_retry_first_for_non_robodojo(monkeypatch: Any, tmp_path: Any) -> None:
    """Generic coordinator.launch_stagger_sec and retry_first must apply to non-RoboDojo families too."""
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    captured: list[dict[str, Any]] = []
    real_run_batch = coord._run_batch

    def spy_run_batch(*args: Any, **kwargs: Any) -> Any:
        captured.append({"stagger_sec": kwargs.get("stagger_sec"), "retry_first": kwargs.get("retry_first")})
        return {0: 0, 1: 0}, []

    monkeypatch.setattr(coord, "_run_batch", spy_run_batch)
    monkeypatch.setattr(coord, "start_server", lambda args, env=None: _FakeProc(0))
    monkeypatch.setattr(coord, "wait_healthz", lambda *args, **kwargs: None)
    monkeypatch.setattr(coord, "_aggregate", lambda *args, **kwargs: {})
    monkeypatch.setattr(coord, "short_shards", lambda *args, **kwargs: [])

    config = {
        "benchmark": {"name": "libero", "suite": "libero_10", "task_ids": [0], "episodes_per_task": 2},
        "servers": [{"gpus": [0]}],
        "pools": {"cpu_sim": {"n_sims_per_server": 1}},
        "coordinator": {"launch_stagger_sec": 1.5, "retry_first": True},
        "run": {"output_dir": str(tmp_path)},
    }
    coord.run(config, "")
    assert captured == [{"stagger_sec": 1.5, "retry_first": True}]

    # Verify retry_first=True actually places a failed unit ahead of remaining queued units.
    order: list[int] = []
    seen: dict[int, int] = {}

    def fake_launch(cfg: Any, shard: Any, index: int, url: str, output_dir: Any, tmp: Any, **kwargs: Any) -> _FakeProc:
        order.append(index)
        seen[index] = seen.get(index, 0) + 1
        if index == 0 and seen[index] == 1:
            return _FakeProc(1)
        worker = output_dir / f"worker_{index}"
        worker.mkdir(exist_ok=True)
        (worker / "results.jsonl").write_text('{"episode_id": "e0", "success": true}\n')
        return _FakeProc(0)

    monkeypatch.setattr(coord, "_launch_unit", fake_launch)
    shards = [
        {"id": "s0", "overrides": {"benchmark": {}}, "expected": 1},
        {"id": "s1", "overrides": {"benchmark": {}}, "expected": 1},
    ]
    _, failures = real_run_batch(
        {"benchmark": {"name": "libero"}},
        shards,
        [0, 1],
        [("ws://127.0.0.1:6000", 0)],
        tmp_path,
        tmp_path,
        60.0,
        stagger_sec=0.0,
        retry_first=True,
    )
    assert order == [0, 0, 1]
    assert failures == []


def test_launch_unit_respects_monkeypatched_shard_config(monkeypatch: Any, tmp_path: Any) -> None:
    """Omitting build_config looks up _shard_config dynamically instead of import-time binding."""
    import json

    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    called: list[str] = []

    def fake_shard_config(config: Any, shard: Any, external_url: str, output_dir: str, **kwargs: Any) -> dict:
        called.append("monkeypatched")
        return {"patched": True, "output_dir": output_dir}

    def explicit_builder(config: Any, shard: Any, external_url: str, output_dir: str, **kwargs: Any) -> dict:
        called.append("explicit")
        return {"explicit": True, "output_dir": output_dir}

    monkeypatch.setattr(coord, "_shard_config", fake_shard_config)
    monkeypatch.setattr(coord.subprocess, "Popen", lambda *args, **kwargs: _FakeProc(0))

    shard = {"id": "s0", "overrides": {"benchmark": {}}, "expected": 1}
    coord._launch_unit({}, shard, 0, "ws://127.0.0.1:6000", tmp_path, tmp_path)
    assert called == ["monkeypatched"]
    assert json.loads((tmp_path / "unit_0.json").read_text(encoding="utf-8"))["patched"] is True

    coord._launch_unit(
        {}, shard, 1, "ws://127.0.0.1:6000", tmp_path, tmp_path, build_config=explicit_builder
    )
    assert called == ["monkeypatched", "explicit"]
    assert json.loads((tmp_path / "unit_1.json").read_text(encoding="utf-8"))["explicit"] is True


def test_unit_crash_signal_and_exit_code_normalization(tmp_path: Any) -> None:
    """Signal crashes are detected from worker returncodes or recorded negative simulator codes."""
    import json
    import signal

    from loongforge.evaluation.embodied.orchestrator import coordinator as coord
    from loongforge.evaluation.embodied.orchestrator import run as run_mod

    assert run_mod._exit_code_from_returncode(-int(signal.SIGSEGV)) == 128 + int(signal.SIGSEGV)
    assert run_mod._exit_code_from_returncode(1) == 1
    assert run_mod._exit_code_from_returncode(0) == 0

    worker0 = tmp_path / "worker_0"
    worker0.mkdir()
    (worker0 / "results.jsonl").write_text(
        json.dumps({"episode_id": "robotwin/adjust_bottle/demo_clean/seed=100001", "success": 0, "returncode": -11})
        + "\n",
        encoding="utf-8",
    )
    # Current process signal takes precedence over historical records.
    assert coord._unit_crash_signal(143, tmp_path, 0) == 15
    assert coord._unit_crash_signal(139, tmp_path, 0) == 11
    # Clean exit (0) never reports a crash from historical records.
    assert coord._unit_crash_signal(0, tmp_path, 0) is None
    # Legacy wrapped exit (245) still identifies SIGSEGV (11) from records added in the current launch,
    # while ignoring stale records prior to since_record.
    assert coord._unit_crash_signal(245, tmp_path, 0, since_record=0) == 11
    assert coord._unit_crash_signal(245, tmp_path, 0, since_record=1) is None

    # Appending a clean or model-failure record after a historical crash does not re-trigger the old signal.
    with (worker0 / "results.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps({"episode_id": "robotwin/adjust_bottle/demo_clean/seed=100002", "success": 0, "returncode": 1})
            + "\n"
        )
    assert coord._unit_crash_signal(0, tmp_path, 0, since_record=1) is None
    assert coord._unit_crash_signal(1, tmp_path, 0, since_record=1) is None

    worker1 = tmp_path / "worker_1"
    worker1.mkdir()
    (worker1 / "results.jsonl").write_text(
        json.dumps({"episode_id": "libero/0", "success": 0}) + "\n",
        encoding="utf-8",
    )
    # Ordinary model failure (rc=1) is not a signal crash; direct signal exit (139 / -11) is.
    assert coord._unit_crash_signal(1, tmp_path, 1) is None
    assert coord._unit_crash_signal(139, tmp_path, 1) == 11
    assert coord._unit_crash_signal(-11, tmp_path, 1) == 11


def test_run_batch_retry_and_resume_ignore_stale_crash_records(tmp_path: Any) -> None:
    """A recovered retry or resumed run must not inherit a signal crash from an earlier attempt."""
    import json
    import sys

    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    # 1. Retry scenario: attempt 0 writes 1/2 episodes and dies by SIGTERM; attempt 1 finishes 2/2 cleanly.
    retry_out = tmp_path / "retry_out"
    retry_out.mkdir()
    robotwin = tmp_path / "RoboTwin"
    (robotwin / "script").mkdir(parents=True)
    (robotwin / "task_config").mkdir(parents=True)
    (robotwin / "task_config" / "_eval_step_limit.yml").write_text("adjust_bottle: 300\n", encoding="utf-8")
    marker = tmp_path / "attempt_count.txt"
    (robotwin / "script" / "eval_policy.py").write_text(
        "import os, pathlib, signal\n"
        f"marker = pathlib.Path({str(marker)!r})\n"
        "attempt = int(marker.read_text()) if marker.exists() else 0\n"
        "marker.write_text(str(attempt + 1))\n"
        "res_dir = pathlib.Path('eval_result/adjust_bottle/"
        "loongforge.evaluation.embodied.bridges.robotwin_policy/demo_clean/retry_w0/2026-01-01')\n"
        "res_dir.mkdir(parents=True, exist_ok=True)\n"
        "if attempt == 0:\n"
        "    (res_dir / '_result.txt').write_text('1.0\\n', encoding='utf-8')\n"
        "    print('Success rate: 1/1 => 100.0%, current seed: 100001', flush=True)\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n"
        "else:\n"
        "    (res_dir / '_result.txt').write_text('1.0\\n', encoding='utf-8')\n"
        "    print('Success rate: 1/2 => 100.0%, current seed: 100001', flush=True)\n"
        "    print('Success rate: 2/2 => 100.0%, current seed: 100002', flush=True)\n",
        encoding="utf-8",
    )
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"ok")
    cfg = {
        "benchmark": {
            "name": "robotwin",
            "task_name": "adjust_bottle",
            "task_config": "demo_clean",
            "max_steps": 100,
            "start_seed": 100001,
            "test_num": 2,
        },
        "server": {"ckpt_path": str(ckpt), "disabled": True},
        "env": {"robotwin_root": str(robotwin), "robotwin_python": sys.executable},
        "run": {"ckpt_setting": "retry", "output_dir": str(retry_out), "timestamped_output": False},
    }
    shards = [
        {
            "id": "adjust_bottle/demo_clean/seed=100001",
            "overrides": {"benchmark": {"start_seed": 100001, "test_num": 2}},
            "expected": 2,
        }
    ]
    crashed: list[dict[str, Any]] = []
    returncodes, failures = coord._run_batch(
        cfg,
        shards,
        [0],
        [("ws://127.0.0.1:6000", 0)],
        retry_out,
        tmp_path,
        timeout_sec=60.0,
        crashed_out=crashed,
    )
    assert failures == []
    assert returncodes == {0: 0}
    assert crashed == []
    assert int(marker.read_text()) == 2

    # 2. Resume scenario: pre-existing results.jsonl has a historical -11 record; resumed launch completes cleanly.
    resume_out = tmp_path / "resume_out"
    resume_worker = resume_out / "worker_0"
    resume_worker.mkdir(parents=True)
    (resume_worker / "results.jsonl").write_text(
        json.dumps({"episode_id": "robotwin/adjust_bottle/demo_clean/seed=100001", "success": 1, "returncode": -11})
        + "\n",
        encoding="utf-8",
    )
    resume_cfg = {
        **cfg,
        "run": {"ckpt_setting": "retry", "output_dir": str(resume_out), "timestamped_output": False, "resume": True},
    }
    resume_shards = [
        {
            "id": "adjust_bottle/demo_clean/seed=100001",
            "overrides": {"benchmark": {"start_seed": 100001, "test_num": 2}},
            "expected": 2,
        }
    ]
    resume_crashed: list[dict[str, Any]] = []
    resume_rcs, resume_failures = coord._run_batch(
        resume_cfg,
        resume_shards,
        [0],
        [("ws://127.0.0.1:6000", 0)],
        resume_out,
        tmp_path,
        timeout_sec=60.0,
        crashed_out=resume_crashed,
    )
    assert resume_failures == []
    assert resume_rcs == {0: 0}
    assert resume_crashed == []


def test_run_batch_preserves_scores_and_records_signal_crash_without_retry(tmp_path: Any) -> None:
    """Real worker subprocess killed by signal after writing results is not retried and is recorded in crashed_out."""
    import json
    import signal
    import sys

    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    worker_dir = out_dir / "worker_0"
    worker_dir.mkdir()

    # Run a real robotwin_runner subprocess via coordinator._run_batch using a real RoboTwin fixture.
    robotwin = tmp_path / "RoboTwin"
    (robotwin / "script").mkdir(parents=True)
    (robotwin / "task_config").mkdir(parents=True)
    (robotwin / "task_config" / "_eval_step_limit.yml").write_text("adjust_bottle: 300\n", encoding="utf-8")
    (robotwin / "script" / "eval_policy.py").write_text(
        "import os, pathlib, signal\n"
        "res_dir = pathlib.Path('eval_result/adjust_bottle/"
        "loongforge.evaluation.embodied.bridges.robotwin_policy/demo_clean/crash_w0/2026-01-01')\n"
        "res_dir.mkdir(parents=True, exist_ok=True)\n"
        "(res_dir / '_result.txt').write_text('1.0\\n', encoding='utf-8')\n"
        "print('Success rate: 1/1 => 100.0%, current seed: 100001', flush=True)\n"
        "os.kill(os.getpid(), signal.SIGTERM)\n",
        encoding="utf-8",
    )
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"ok")

    cfg = {
        "benchmark": {
            "name": "robotwin",
            "task_name": "adjust_bottle",
            "task_config": "demo_clean",
            "max_steps": 100,
            "start_seed": 100001,
            "test_num": 1,
        },
        "server": {"ckpt_path": str(ckpt), "disabled": True},
        "env": {"robotwin_root": str(robotwin), "robotwin_python": sys.executable},
        "run": {"ckpt_setting": "crash", "output_dir": str(out_dir), "timestamped_output": False},
    }
    shards = [
        {
            "id": "adjust_bottle/demo_clean/seed=100001",
            "overrides": {"benchmark": {"start_seed": 100001, "test_num": 1}},
            "expected": 1,
        }
    ]
    crashed: list[dict[str, Any]] = []
    returncodes, failures = coord._run_batch(
        cfg,
        shards,
        [0],
        [("ws://127.0.0.1:6000", 0)],
        out_dir,
        tmp_path,
        timeout_sec=60.0,
        crashed_out=crashed,
    )
    assert failures == []
    assert returncodes == {0: 128 + int(signal.SIGTERM)}
    assert len(crashed) == 1
    assert crashed[0]["unit"] == 0
    assert crashed[0]["signal"] == int(signal.SIGTERM)
    rows = [
        json.loads(line)
        for line in (worker_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1 and rows[0]["success"] == 1 and rows[0]["returncode"] == -int(signal.SIGTERM)
