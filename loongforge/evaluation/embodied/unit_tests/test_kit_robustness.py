# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only public contracts for resident RoboDojo units."""

import copy
import json
import pathlib
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from loongforge.evaluation.embodied.orchestrator import coordinator, planning
from loongforge.evaluation.embodied.orchestrator.runners import robodojo_runner as runner
from loongforge.evaluation.embodied.orchestrator.runners.robodojo import kit_driver as driver
from loongforge.evaluation.embodied.orchestrator.runners.robodojo import scheduling
from loongforge.evaluation.embodied.orchestrator.runners.robodojo.planning import plan_robodojo, retry_shard
from loongforge.evaluation.embodied.unit_tests.test_kit_reuse import _fake_checkout, _runner_args, _unit


@pytest.fixture
def checkout(tmp_path):
    """Real official-process boundary, without Isaac or backend substitution."""
    root = tmp_path / "official"
    _fake_checkout(root)
    main = root / "src" / "eval_client" / "main.py"
    main.parent.mkdir(parents=True)
    main.write_text('''
import argparse, json, os, pathlib, signal, subprocess, sys, time
args_cli = argparse.Namespace()
class App:
    def close(self): pass
simulation_app = App()
enable_monitor = False
def _physx_monitor_needed(task): return False
def get_monitor(): return None
def _delete_resume_manifest(env): env.manifest.unlink(missing_ok=True)
def _restart_or_exit(env, app, message):
    os.execv(sys.executable, [sys.executable] + sys.argv)
class Env:
    def __init__(self, manifest, state):
        self.manifest, self.state = manifest, state
    def persist_resume_manifest(self, restart_count=0):
        self.manifest.write_text(json.dumps(self.state))
def create_eval_env(manifest, state): return Env(manifest, state)
def event(kind, layouts):
    with pathlib.Path(os.environ["FAKE_EVENTS"]).open("a") as f:
        f.write(json.dumps({"event": kind, "task": args_cli.task_name,
                            "pid": os.getpid(), "layouts": layouts,
                            "pythonpath": os.environ.get("PYTHONPATH"),
                            "sim_patches": os.environ.get("LOONGFORGE_ROBODOJO_SIM_PATCHES"),
                            "device": args_cli.device_id, "time": time.monotonic()}) + "\\n")
def main():
    a = args_cli
    path = pathlib.Path("eval_result/RoboDojo") / a.task_name / a.policy_name / a.env_cfg_type / f"{a.seed}_{a.additional_info}"
    path.mkdir(parents=True, exist_ok=True)
    manifest = path / f"_resume_{os.environ['ROBODOJO_RUN_ID']}.json"
    state = json.loads(manifest.read_text())
    env = create_eval_env(manifest, state)
    completed = set(state["completed_layout_ids"])
    available = (4, 5, 6) if a.task_name.startswith("refill_") else (4, 5)
    wanted = [i for i in available if i not in state["abandoned_layout_ids"] and i not in completed]
    event("start", wanted)
    if a.task_name == "slow":
        release_tasks = json.loads(os.environ.get("FAKE_RELEASE_TASKS", "[]"))
        if release_tasks:
            # Deterministic rendezvous: unrelated units must progress while this
            # slot stays busy. A bounded guard catches a broken dispatcher.
            deadline = time.monotonic() + 12
            while True:
                try:
                    done = {r["task"] for r in (
                        json.loads(line) for line in pathlib.Path(os.environ["FAKE_EVENTS"]).read_text().splitlines())
                        if r["event"] == "end"}
                except (OSError, ValueError):
                    done = set()
                if set(release_tasks) <= done:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("other slots did not make progress")
                time.sleep(0.02)
        else:
            time.sleep(4)
    if a.task_name == "missing": return
    details = state["details"]
    for i in wanted:
        if len(details) == int(os.environ.get("EVAL_NUM", "2")):
            break
        if a.task_name == "refill_physx" and i == 4:
            state["abandoned_layout_ids"].append(i)
            continue
        if a.task_name == "allunstable" or (a.task_name == "unstable" and i == 5) or (a.task_name == "refill_unstable" and i == 4):
            state["unstable_nums"] += 1
            env.persist_resume_manifest()
            continue
        if a.task_name == "short" and i == 5: break
        details[str(i)] = {"layout_id": i, "success": True, "score": 1.0}
        state["completed_layout_ids"].append(i)
        state["success_nums"] += 1
        env.persist_resume_manifest()
        if a.task_name == "orphan" and i == 4:
            child = subprocess.Popen([sys.executable, "-c",
                "import os,signal,time,pathlib; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
                "pathlib.Path(os.environ['FAKE_CHILD']).write_text(str(os.getpid())); time.sleep(60)"])
            time.sleep(60)
        if a.task_name == "policygone" and i == 4:
            time.sleep(60)
        if a.task_name == "partial" and i == 4: raise RuntimeError("partial crash")
    if a.task_name == "allunstable":
        # Official reset can exhaust every seed as unstable before run_eval()
        # writes any result file, then still reach main's completion hook.
        _delete_resume_manifest(env)
        simulation_app.close()
        event("end", wanted)
        return
    result = path / os.environ["ROBODOJO_RUN_ID"] / "_result.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps({"details": details, "success_rate": 1.0, "score": 100.0}))
    if a.task_name == "nomarker": return
    _delete_resume_manifest(env)
    simulation_app.close()
    event("end", wanted)
''')
    policy = root / "XPolicyLab" / "setup_policy_server.py"
    policy.parent.mkdir()
    policy.write_text('''
import argparse, socket, time, yaml
p = argparse.ArgumentParser()
p.add_argument("--config_path")
a = p.parse_args()
cfg = yaml.safe_load(open(a.config_path))
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", cfg["port"]))
s.listen()
while True: time.sleep(0.05)
''')
    (root / "scripts").mkdir()
    (root / "scripts" / "eval_policy.sh").write_text("# fake checkout\n")
    layouts = root / "Assets" / "Eval_Layout" / "RoboDojo" / "arx_x5" / "0"
    layouts.mkdir(parents=True)
    for task in ("a", "b", "slow", "fast", "missing", "short", "nomarker", "partial", "orphan", "policygone",
                 "unstable", "allunstable", "refill_physx", "refill_unstable"):
        for i in range(7):
            (layouts / f"{task}_{i}.json").write_text("{}")
    return root


def events(tmp_path):
    return [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]


def resident_args(checkout, tmp_path, task="a"):
    args = _runner_args(checkout)
    args.robodojo_python = args.policy_python = sys.executable
    args.loongforge_root = str(pathlib.Path(runner.__file__).resolve().parents[5])
    args.output_dir = str(tmp_path / "worker_0")
    args.kit_unit_output_dir = str(tmp_path / "kit_units" / "unit_literal")
    args.kit_unit_run_id = "round_literal"
    args.task_name, args.layout_ids, args.eval_num = task, [4, 5], 2
    args.sim_env = {"FAKE_EVENTS": str(tmp_path / "events.jsonl"), "CUDA_VISIBLE_DEVICES": ""}
    return args


@pytest.mark.parametrize("task", ["refill_physx", "refill_unstable"])
def test_public_resident_official_refill_completes_real_slots(checkout, tmp_path, task):
    args = resident_args(checkout, tmp_path, task)
    args.layout_fallback_ids = [6]
    args.episode_offset = 10
    with runner.ResidentKitSession(tmp_path / "session") as session:
        summary = runner.run_resident_unit(args, session)
    assert summary["completed"] and summary["returncode"] == 0
    rows = [json.loads(line) for line in (pathlib.Path(args.output_dir) / "results.jsonl").read_text().splitlines()]
    assert {row["episode_idx"]: row["layout_id"] for row in rows} == {10: 6, 11: 5}
    assert not any(row.get("skipped") for row in rows)


def test_resident_overlay_keeps_bootstrap_when_config_adds_pythonpath(checkout, tmp_path):
    args = resident_args(checkout, tmp_path)
    args.sim_patches = []
    extra_path = str(tmp_path / "additional_imports")
    args.sim_env.update(PYTHONPATH=extra_path, LOONGFORGE_ROBODOJO_SIM_PATCHES="invalid_stale_patch")
    with runner.ResidentKitSession(tmp_path / "session") as session:
        assert runner.run_resident_unit(args, session)["completed"]
    start = next(entry for entry in events(tmp_path) if entry["event"] == "start")
    paths = start["pythonpath"].split(os.pathsep)
    assert paths[:2] == [args.kit_unit_output_dir, str(runner._SIM_PATCH_BOOTSTRAP)]
    assert paths[-1] == extra_path
    assert start["sim_patches"] is None


@pytest.mark.parametrize("change", [{"episode_offset": 10}, {"layout_pool_path": "/different_pool"}])
def test_resident_completed_marker_cannot_bypass_layout_plan(checkout, tmp_path, change):
    args = resident_args(checkout, tmp_path, "refill_physx")
    args.layout_fallback_ids = [6]
    with runner.ResidentKitSession(tmp_path / "session") as session:
        assert runner.run_resident_unit(args, session)["completed"]
        for key, value in change.items():
            setattr(args, key, value)
        result = runner.run_resident_unit(args, session)
    assert not result["completed"]
    assert "mismatched planned layouts or pool" in result["error"]
    assert len([entry for entry in events(tmp_path) if entry["event"] == "start"]) == 1


@pytest.mark.parametrize("change", [
    {"task_name": "wrong"}, {"layout_ids": [99]}, {"eval_num": 99}, {"returncode": 1},
])
def test_completion_marker_checks_semantics(tmp_path, change):
    unit = _unit(0, tmp_path)
    driver.write_marker(unit, change)
    assert driver.read_marker(unit) is None


def test_resident_plan_preserves_original_units():
    config = {"benchmark": {"name": "robodojo", "task_episodes": {"a": 5},
                            "episodes_per_chunk": 1, "kit_group_units": 3}}
    shards = plan_robodojo(config, 2)
    assert planning.plan_shards(config, 2) == shards
    assert [shard["id"] for shard in shards] == [f"a/eps={i}-{i}" for i in range(5)]


def test_unit_identity_survives_worker_device_attempt(tmp_path):
    config = {"benchmark": {"name": "robodojo", "task_name": "a", "seed": 7,
                            "env_cfg_type": "arx_x5", "kit_group_units": 2},
              "run": {"run_id": "round"}, "servers": [{"gpus": [0]}]}
    shard = {"id": "a/eps=0-1", "expected": 2,
             "overrides": {"benchmark": {"task_name": "a", "layout_ids": [4, 5], "eval_num": 2}}}
    first = scheduling.shard_config(config, shard, "ws://localhost:1",
                                    str(tmp_path / "worker_0"), gpu=0, pin_gpu=True, worker_index=0)
    retried = retry_shard(shard)
    second = scheduling.shard_config(config, retried, "ws://localhost:2",
                                     str(tmp_path / "worker_9"), gpu=3, pin_gpu=True, worker_index=9)
    assert second["run"]["resume"] is True and not first["run"].get("resume")
    assert first["run"]["run_id"] == second["run"]["run_id"]
    assert first["run"]["kit_unit_run_id"] == second["run"]["kit_unit_run_id"]
    assert first["run"]["kit_unit_output_dir"] == second["run"]["kit_unit_output_dir"]
    assert first["run"]["layout_pool_path"] == second["run"]["layout_pool_path"]
    for patch in ({"layout_ids": [4, 6]}, {"seed": 8}, {"env_cfg_type": "other"}):
        different = copy.deepcopy(shard)
        different["overrides"]["benchmark"].update(patch)
        other = scheduling.shard_config(config, different, "ws://localhost:1",
                                        str(tmp_path / "worker_2"), worker_index=2)
        assert other["run"]["kit_unit_run_id"] != first["run"]["kit_unit_run_id"]


@pytest.mark.parametrize("task", ["missing", "short", "nomarker"])
def test_public_resident_runner_rc0_is_not_completion(checkout, tmp_path, task):
    args = resident_args(checkout, tmp_path, task)
    with runner.ResidentKitSession(tmp_path / "session") as session:
        result = runner.run_resident_unit(args, session)
    assert result["returncode"] != 0
    assert result["completed"] is False
    rows = pathlib.Path(args.output_dir) / "results.jsonl"
    assert all(not json.loads(line).get("skipped") for line in rows.read_text().splitlines())


def test_public_resident_reuses_process_and_recovers_partial_on_other_slot(checkout, tmp_path):
    args = resident_args(checkout, tmp_path)
    with runner.ResidentKitSession(tmp_path / "session0") as session:
        assert runner.run_resident_unit(args, session)["returncode"] == 0
        done_pid = events(tmp_path)[0]["pid"]
        partial = resident_args(checkout, tmp_path, "partial")
        partial.kit_unit_run_id = "partial_literal"
        partial.kit_unit_output_dir += "_partial"
        assert runner.run_resident_unit(partial, session)["returncode"] != 0
    partial.output_dir = str(tmp_path / "worker_9")
    partial.device_id = 3
    with runner.ResidentKitSession(tmp_path / "session1") as session:
        assert runner.run_resident_unit(partial, session)["returncode"] == 0
        args.output_dir = str(tmp_path / "worker_8")
        assert runner.run_resident_unit(args, session)["returncode"] == 0
    starts = [e for e in events(tmp_path) if e["event"] == "start"]
    assert [(e["task"], e["layouts"], e["device"]) for e in starts] == [
        ("a", [4, 5], 0), ("partial", [4, 5], 0), ("partial", [5], 3)]
    assert starts[1]["pid"] == done_pid
    assert starts[2]["pid"] != done_pid
    rows = [json.loads(line) for line in (tmp_path / "worker_9" / "results.jsonl").read_text().splitlines()]
    assert [r["layout_id"] for r in rows] == [4, 5]


def coordinated_config(checkout, tmp_path, tasks):
    return {
        "benchmark": {"name": "robodojo", "task_episodes": {t: 2 for t in tasks},
                      "task_layout_ids": {t: [4, 5] for t in tasks},
                      "episodes_per_chunk": 2, "kit_group_units": 2,
                      "env_cfg_type": "arx_x5", "first_chunk_len": 2, "chunk_len": 12},
        "servers": [{"gpus": [0, 1]}], "pools": {"gpu_sim": {"n_sims_per_server": 1}},
        "coordinator": {"watchdog_interval_sec": 60},
        "run": {"output_dir": str(tmp_path / "round"), "run_id": "round",
                "unit_timeout_sec": 15, "additional_info": "ckpt_name=x"},
        "env": {"robodojo_root": str(checkout), "robodojo_python": sys.executable,
                "policy_python": sys.executable,
                "loongforge_root": str(pathlib.Path(runner.__file__).resolve().parents[5]),
                "sim_env": {"FAKE_EVENTS": str(tmp_path / "events.jsonl"), "CUDA_VISIBLE_DEVICES": "",
                            "FAKE_RELEASE_TASKS": json.dumps([task for task in tasks if task != "slow"])}},
    }


@pytest.fixture
def external_servers(monkeypatch):
    """Replace only the external GPU model service, never the resident backend."""
    processes = []
    def start(args, env=None):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                start_new_session=True)
        processes.append(proc)
        return proc
    monkeypatch.setattr(coordinator, "start_server", start)
    monkeypatch.setattr(coordinator, "wait_healthz", lambda *a, **kw: None)
    yield
    for proc in processes:
        runner._stop_process_group(proc, grace_sec=0.1)


@pytest.mark.parametrize("tasks", [
    ["slow", "fast", "a", "b"], ["slow", "partial", "a", "b"],
])
def test_public_coordinator_global_dispatch_and_immediate_retry(checkout, tmp_path, external_servers, tasks):
    result = coordinator.run(coordinated_config(checkout, tmp_path, tasks))
    assert result["validation"]["ok"]
    assert result["failed_units"] == []
    log = events(tmp_path)
    starts = [e for e in log if e["event"] == "start"]
    slow_done = next(e["time"] for e in log if e["task"] == "slow" and e["event"] == "end")
    if "partial" in tasks:
        assert [(e["task"], e["layouts"]) for e in starts if e["task"] != "slow"] == [
            ("partial", [4, 5]), ("partial", [5]), ("a", [4, 5]), ("b", [4, 5])]
        assert starts[2]["time"] < slow_done
        assert starts[1]["pid"] != starts[2]["pid"]
        assert starts[2]["pid"] == starts[3]["pid"] == starts[4]["pid"]
    else:
        fast = [e for e in starts if e["task"] != "slow"]
        assert [e["task"] for e in fast] == ["fast", "a", "b"]
        assert len({e["pid"] for e in fast}) == 1
        assert fast[-1]["time"] < slow_done
    assert result["n_units"] == 4
    assert not (checkout / "eval_result").exists()
    assert not (checkout / "XPolicyLab" / "policy").exists()


def wait_for(predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("test subprocess did not reach the requested boundary")
        time.sleep(0.02)


def alive(pid):
    try:
        # A reparented zombie is dead, although kill(pid, 0) still succeeds.
        stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
        return stat[stat.rfind(")") + 2:].split()[0] != "Z"
    except FileNotFoundError:
        return False


@pytest.mark.parametrize("cancelled", [False, True])
def test_public_resident_timeout_or_cancel_cleans_stubborn_child(checkout, tmp_path, cancelled):
    args = resident_args(checkout, tmp_path, "orphan")
    child_file = tmp_path / "child.pid"
    args.sim_env["FAKE_CHILD"] = str(child_file)
    args.timeout_sec = 2 if not cancelled else 15
    session = runner.ResidentKitSession(tmp_path / "session")
    outcome = []
    worker = threading.Thread(target=lambda: outcome.append(runner.run_resident_unit(args, session)))
    external = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                start_new_session=True)
    try:
        worker.start()
        wait_for(child_file.exists)
        child_pid = int(child_file.read_text())
        if cancelled:
            session.cancel_event.set()
        worker.join(timeout=10)
        assert not worker.is_alive()
        assert outcome[0]["returncode"] == (143 if cancelled else 124)
        assert outcome[0]["completed"] is False
        wait_for(lambda: not alive(child_pid), timeout=3)
        assert external.poll() is None  # never signal an unrelated process group
        rows = [json.loads(line) for line in
                (pathlib.Path(args.output_dir) / "results.jsonl").read_text().splitlines()]
        assert [row["layout_id"] for row in rows] == [4]
        assert all(not row.get("skipped") for row in rows)
    finally:
        session.cancel_event.set()
        worker.join(timeout=10)
        session.close()
        runner._stop_process_group(external, grace_sec=0.1)


def test_owned_group_is_cleaned_after_parent_already_exited(tmp_path):
    ready = tmp_path / "child.pid"
    code = (
        "import os,pathlib,signal,time; "
        "pid=os.fork(); "
        "\nif pid: os._exit(0)\n"
        "signal.signal(signal.SIGTERM,signal.SIG_IGN); "
        f"pathlib.Path({str(ready)!r}).write_text(str(os.getpid())); time.sleep(30)"
    )
    parent = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    try:
        wait_for(ready.exists)
        child_pid = int(ready.read_text())
        parent.wait(timeout=3)
        runner._stop_process_group(parent, grace_sec=0.1)
        wait_for(lambda: not alive(child_pid), timeout=3)
    finally:
        runner._stop_process_group(parent, grace_sec=0.1)


def test_late_reply_cannot_complete_a_new_request(checkout, tmp_path, monkeypatch):
    args = resident_args(checkout, tmp_path, "slow")
    original = driver.atomic_json
    published = []
    def publish(path, value):
        original(path, value)
        if path.name == "request.json":
            # Reply left by another attempt must not finish the live request.
            original(path.parent / "reply.json",
                     {"request_id": "old-attempt", "returncode": 0})
            published.append(value["request_id"])
    monkeypatch.setattr(driver, "atomic_json", publish)
    with runner.ResidentKitSession(tmp_path / "session") as session:
        result = runner.run_resident_unit(args, session)
    assert result["completed"] is True
    assert len(published) == 1
    log = events(tmp_path)
    assert [entry["event"] for entry in log] == ["start", "end"]


def test_resident_detects_shutdown_hang_before_unit_deadline(checkout, tmp_path, monkeypatch):
    args = resident_args(checkout, tmp_path, "policygone")
    args.timeout_sec = 15
    monkeypatch.setattr(runner, "SHUTDOWN_HANG_SEC", 0.1)
    session = runner.ResidentKitSession(tmp_path / "session")
    outcome = []
    worker = threading.Thread(
        target=lambda: outcome.append(runner.run_resident_unit(args, session)))
    try:
        worker.start()
        wait_for(lambda: session.active_args is not None and session.log is not None)
        session.log.write("[83.764s] Simulation App Shutting Down\n")
        session.log.flush()
        worker.join(timeout=4)
        assert not worker.is_alive(), "resident shutdown hang must not wait 6h for unit deadline"
        assert outcome[0]["returncode"] != 0 and not outcome[0]["completed"]
        assert session.process is None
    finally:
        session.cancel_event.set()
        worker.join(timeout=5)
        session.close()


def test_resident_detects_startup_hang_without_steps(checkout, tmp_path, monkeypatch, capsys):
    args = resident_args(checkout, tmp_path, "policygone")
    args.timeout_sec = 15
    monkeypatch.setattr(runner, "STARTUP_HANG_SEC", 0.1)
    session = runner.ResidentKitSession(tmp_path / "session")
    outcome = []
    worker = threading.Thread(
        target=lambda: outcome.append(runner.run_resident_unit(args, session)))
    try:
        worker.start()
        wait_for(lambda: session.active_args is not None and session.log is not None)
        session.log.write("Isaac Sim loading stage without stepping...\n")
        session.log.flush()
        worker.join(timeout=4)
        assert not worker.is_alive(), "resident startup hang must be killed before unit deadline"
        assert outcome[0]["returncode"] != 0 and not outcome[0]["completed"]
        assert session.process is None
        assert "no step progress" in capsys.readouterr().err
    finally:
        session.cancel_event.set()
        worker.join(timeout=5)
        session.close()


def test_policy_bridge_exit_invalidates_the_active_resident(checkout, tmp_path, monkeypatch):
    args = resident_args(checkout, tmp_path, "policygone")
    args.timeout_sec = 15
    started = []
    original = runner.start_policy_server
    def start(*a, **kw):
        process = original(*a, **kw)
        started.append(process)
        return process
    monkeypatch.setattr(runner, "start_policy_server", start)
    session = runner.ResidentKitSession(tmp_path / "session")
    outcome = []
    worker = threading.Thread(target=lambda: outcome.append(runner.run_resident_unit(args, session)))
    try:
        worker.start()
        wait_for(lambda: (tmp_path / "events.jsonl").exists())
        sim_pid = events(tmp_path)[0]["pid"]
        started[0].terminate()
        started[0].wait(timeout=3)
        worker.join(timeout=2)
        assert not worker.is_alive(), "policy death must not wait for the unit deadline"
        assert outcome[0]["returncode"] != 0
        assert outcome[0]["completed"] is False
        wait_for(lambda: not alive(sim_pid), timeout=3)
    finally:
        session.cancel_event.set()
        worker.join(timeout=10)
        session.close()


@pytest.mark.parametrize("corruption", ["duplicate", "unplanned"])
def test_public_resident_does_not_hide_corrupt_artifact(checkout, tmp_path, corruption):
    args = resident_args(checkout, tmp_path)
    with runner.ResidentKitSession(tmp_path / "session") as session:
        assert runner.run_resident_unit(args, session)["completed"]
        path = runner.result_dir(args) / "_result.json"
        result = json.loads(path.read_text())
        result["details"]["99"] = {
            "layout_id": 4 if corruption == "duplicate" else 99,
            "success": True, "score": 1.0,
        }
        path.write_text(json.dumps(result))
        repeated = runner.run_resident_unit(args, session)
    assert not repeated["completed"]
    assert repeated["returncode"] != 0


def test_authoritative_unstable_layout_is_covered_without_retry(checkout, tmp_path):
    args = resident_args(checkout, tmp_path, "unstable")
    with runner.ResidentKitSession(tmp_path / "session") as session:
        result = runner.run_resident_unit(args, session)
        args.output_dir = str(tmp_path / "worker_9")
        repeated = runner.run_resident_unit(args, session)
    assert result["completed"] and repeated["completed"]
    assert result["returncode"] == repeated["returncode"] == 0
    rows = [json.loads(line) for line in
            (pathlib.Path(args.output_dir) / "results.jsonl").read_text().splitlines()]
    assert {row["layout_id"] for row in rows} == {4, 5}
    skipped = [row for row in rows if row.get("skipped")]
    assert len(skipped) == 1 and skipped[0]["layout_id"] == 5
    assert len([entry for entry in events(tmp_path) if entry["event"] == "start"]) == 1


def test_public_coordinator_sigterm_cleans_all_owned_groups(checkout, tmp_path):
    """Cancel the public owner, not just an individual resident session."""
    config = coordinated_config(checkout, tmp_path, ["orphan"])
    child_file = tmp_path / "child.pid"
    owned_file = tmp_path / "owned.jsonl"
    config["env"]["sim_env"]["FAKE_CHILD"] = str(child_file)
    code = """
import json, pathlib, subprocess, sys
from loongforge.evaluation.embodied.orchestrator import coordinator
from loongforge.evaluation.embodied.orchestrator.runners import robodojo_runner as runner
owned = pathlib.Path(sys.argv[2])
def remember(proc):
    with owned.open("a") as handle:
        handle.write(json.dumps(proc.pid) + "\\n")
    return proc
def start_server(*args, **kwargs):
    return remember(subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True))
original_policy = runner.start_policy_server
def start_policy(*args, **kwargs):
    return remember(original_policy(*args, **kwargs))
coordinator.start_server = start_server
coordinator.wait_healthz = lambda *args, **kwargs: None
runner.start_policy_server = start_policy
coordinator.run(json.loads(sys.argv[1]))
"""
    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True)
    owned_pids = []
    with (tmp_path / "coordinator.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-c", code, json.dumps(config), str(owned_file)],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_for(child_file.exists, timeout=15)
            owned_pids = [json.loads(line) for line in
                          owned_file.read_text().splitlines()]
            sim_pid = events(tmp_path)[0]["pid"]
            child_pid = int(child_file.read_text())
            owned_pids.append(sim_pid)
            process.terminate()
            assert process.wait(timeout=10) == 143
            wait_for(lambda: all(not alive(pid) for pid in
                                owned_pids + [child_pid]), timeout=3)
            assert unrelated.poll() is None
            assert not (tmp_path / "round" / "coordinator_result.json").exists()
        finally:
            runner._stop_process_group(process, grace_sec=0.1)
            # Only groups registered by this test; never scan or stop external jobs.
            for pid in owned_pids:
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            runner._stop_process_group(unrelated, grace_sec=0.1)


@pytest.mark.parametrize("cancelled", [False, True])
def test_resident_policy_startup_obeys_cancel_and_unit_deadline(
        checkout, tmp_path, monkeypatch, cancelled):
    args = resident_args(checkout, tmp_path)
    args.timeout_sec = 1 if not cancelled else 15
    args.policy_server_start_timeout_sec = 20
    started = []

    def no_listener(*unused, **kwargs):
        process = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            start_new_session=True)
        started.append(process)
        return process

    monkeypatch.setattr(runner, "start_policy_server", no_listener)
    session = runner.ResidentKitSession(tmp_path / "session")
    outcome = []
    worker = threading.Thread(
        target=lambda: outcome.append(runner.run_resident_unit(args, session)))
    try:
        worker.start()
        wait_for(lambda: bool(started))
        if cancelled:
            session.cancel_event.set()
        worker.join(timeout=3)
        assert not worker.is_alive(), "startup must obey cancellation and unit deadline"
        assert outcome[0]["returncode"] == (143 if cancelled else 124)
        assert not outcome[0]["completed"]
        assert started[0].poll() is not None
        assert session.process is None
    finally:
        session.cancel_event.set()
        for process in started:
            runner._stop_process_group(process, grace_sec=0.1)
        worker.join(timeout=3)
        session.close()


def test_public_coordinator_exhausted_missing_result_is_failure(
        checkout, tmp_path, external_servers):
    config = coordinated_config(checkout, tmp_path, ["missing"])
    result = coordinator.run(config)
    assert not result["validation"]["ok"]
    assert result["failed_units"] == [0]
    assert result["summary"]["n_episodes"] == 0
    dispatch = [json.loads(line) for line in
                (tmp_path / "round" / "kit_dispatch.jsonl").read_text().splitlines()]
    launches = [row for row in dispatch if row["event"] == "launch"]
    finishes = [row for row in dispatch if row["event"] == "finish"]
    assert len(launches) == coordinator.MAX_ATTEMPTS + coordinator.MAX_REPAIR_ROUNDS
    assert all(row["returncode"] != 0 for row in finishes)
    assert len({row["unit_id"] for row in launches}) == 1
    assert len({row["pid"] for row in events(tmp_path)}) == len(launches)


@pytest.mark.parametrize("artifact", ["manifest", "result"])
@pytest.mark.parametrize("corruption", [
    "bad_layout", "bad_score", "details_list", "top_level_list", "scalar_detail",
    "nonfinite_layout", "nonfinite_count", "nonfinite_score",
])
def test_malformed_artifact_still_returns_auditable_failure(
        checkout, tmp_path, artifact, corruption):
    args = resident_args(checkout, tmp_path)
    with runner.ResidentKitSession(tmp_path / "session") as session:
        assert runner.run_resident_unit(args, session)["completed"]
        source = runner.result_dir(args)
        path = (source.parent / f"_resume_{args.run_id}.json"
                if artifact == "manifest" else source / "_result.json")
        payload = json.loads(path.read_text())
        if corruption == "top_level_list":
            payload = [payload]
        elif corruption == "details_list":
            payload["details"] = list(payload["details"].values())
        elif corruption == "scalar_detail":
            payload["details"] = {"0": 7}
        elif corruption == "nonfinite_count":
            payload["unstable_nums"] = float("inf")
        elif corruption in ("nonfinite_layout", "nonfinite_score"):
            detail = next(iter(payload["details"].values()))
            detail["layout_id" if corruption == "nonfinite_layout" else "score"] = float("inf")
        else:
            detail = next(iter(payload["details"].values()))
            detail["layout_id" if corruption == "bad_layout" else "score"] = "bad"
        path.write_text(json.dumps(payload))
        result = runner.run_resident_unit(args, session)
    assert result["returncode"] != 0 and not result["completed"]
    assert result["error"]
    persisted = json.loads(
        (pathlib.Path(args.output_dir) / "robodojo_summary.json").read_text())
    assert persisted == result
    assert pathlib.Path(args.output_dir, "results.jsonl").is_file()
    assert len([entry for entry in events(tmp_path) if entry["event"] == "start"]) == 1


def test_all_official_unstable_layouts_complete_without_result_file(checkout, tmp_path):
    args = resident_args(checkout, tmp_path, "allunstable")
    with runner.ResidentKitSession(tmp_path / "session") as session:
        result = runner.run_resident_unit(args, session)
        args.output_dir = str(tmp_path / "worker_9")
        repeated = runner.run_resident_unit(args, session)
    assert result["completed"] and repeated["completed"]
    assert result["returncode"] == repeated["returncode"] == 0
    assert not (runner.result_dir(args) / "_result.json").exists()
    rows = [json.loads(line) for line in
            pathlib.Path(args.output_dir, "results.jsonl").read_text().splitlines()]
    assert {row["layout_id"] for row in rows} == {4, 5}
    assert all(row["skipped"] for row in rows)
    assert len([entry for entry in events(tmp_path) if entry["event"] == "start"]) == 1


def test_retry_releases_abandoned_planned_layout_without_replaying_completed(checkout, tmp_path):
    args = resident_args(checkout, tmp_path, "partial")
    with runner.ResidentKitSession(tmp_path / "session0") as session:
        assert not runner.run_resident_unit(args, session)["completed"]
    path = runner.result_dir(args).parent / f"_resume_{args.run_id}.json"
    state = json.loads(path.read_text())
    state["abandoned_layout_ids"].append(5)
    path.write_text(json.dumps(state))
    with runner.ResidentKitSession(tmp_path / "session1") as session:
        result = runner.run_resident_unit(args, session)
    assert result["completed"] and result["returncode"] == 0
    starts = [row for row in events(tmp_path) if row["event"] == "start"]
    assert [row["layouts"] for row in starts] == [[4, 5], [5]]


@pytest.mark.parametrize("gpus,expected", [
    ([0, 1], [0, 1]),
    ([0, 0, 1], [0, 2]),
    ([0, 0], [0, 1]),
])
def test_resident_retry_prefers_available_untried_gpu_or_slot(
    monkeypatch, tmp_path, gpus, expected,
):
    from types import SimpleNamespace

    class Session:
        def __init__(self, directory, cancel):
            self.slot = int(directory.name.removeprefix("slot_"))

        def close(self):
            pass

    launched = []
    monkeypatch.setattr(runner, "ResidentKitSession", Session)
    monkeypatch.setattr(scheduling, "shard_config", lambda *a, **kw: {})
    monkeypatch.setattr(
        runner, "_apply_config", lambda *a: SimpleNamespace(timeout_sec=0),
    )

    def run(args, session):
        launched.append(session.slot)
        ok = session.slot != 0
        return {"returncode": 0 if ok else 1, "completed": ok}

    monkeypatch.setattr(runner, "run_resident_unit", run)
    rc, failed = scheduling.run_resident_batch(
        {}, [{"id": "partial/eps=4-5"}], [0],
        [(f"server_{gpu}", gpu) for gpu in gpus],
        tmp_path / "round",
    )
    assert launched == expected
    assert rc == {0: 0} and failed == []


def test_resident_single_slot_retry_remains_bounded(monkeypatch, tmp_path):
    from types import SimpleNamespace

    class Session:
        def __init__(self, directory, cancel):
            pass

        def close(self):
            pass

    launched = []
    monkeypatch.setattr(runner, "ResidentKitSession", Session)
    monkeypatch.setattr(scheduling, "shard_config", lambda *a, **kw: {})
    monkeypatch.setattr(
        runner, "_apply_config", lambda *a: SimpleNamespace(timeout_sec=0),
    )

    def run(args, session):
        launched.append(0)
        return {"returncode": 1, "completed": False}

    monkeypatch.setattr(runner, "run_resident_unit", run)
    rc, failed = scheduling.run_resident_batch(
        {}, [{"id": "partial/eps=4-5"}], [0], [("server0", 0)],
        tmp_path / "round",
    )
    assert len(launched) == coordinator.MAX_ATTEMPTS + coordinator.MAX_REPAIR_ROUNDS
    assert rc == {0: 1} and failed == [0]


def test_resident_retry_respects_alternative_gpu_stagger(monkeypatch, tmp_path):
    from types import SimpleNamespace

    clock = [0.0]
    launched = []

    class Session:
        def __init__(self, directory, cancel):
            self.slot = int(directory.name.removeprefix("slot_"))

        def close(self):
            pass

    class Executor:
        def __init__(self, **kwargs):
            pass

        def submit(self, function, *args):
            result = function(*args)
            return SimpleFuture(result)

        def shutdown(self, **kwargs):
            pass

    class SimpleFuture:
        def __init__(self, result):
            self.result_value = result

        def result(self):
            return self.result_value

    monkeypatch.setattr(
        scheduling, "time", SimpleNamespace(monotonic=lambda: clock[0], time=time.time),
    )
    monkeypatch.setattr(scheduling, "ThreadPoolExecutor", Executor)
    monkeypatch.setattr(scheduling, "wait", lambda pool, **kw: (list(pool), []))
    monkeypatch.setattr(runner, "ResidentKitSession", Session)
    monkeypatch.setattr(scheduling, "shard_config", lambda config, shard, *a, **kw: shard)
    monkeypatch.setattr(runner, "_apply_config", lambda args, cfg:
                        SimpleNamespace(timeout_sec=0, unit=cfg["id"]))

    def run(args, session):
        launched.append((args.unit, session.slot, clock[0]))
        if len(launched) == 1:
            clock[0] = 10.0
            return {"returncode": 1, "completed": False}
        clock[0] = 12.0
        return {"returncode": 0, "completed": True}

    monkeypatch.setattr(runner, "run_resident_unit", run)
    rc, failed = scheduling.run_resident_batch(
        {}, [{"id": "partial"}, {"id": "fast"}], [0, 1],
        [("server0", 0), ("server1", 1)], tmp_path / "round",
        stagger_sec=10,
    )
    assert launched == [("partial", 0, 0.0), ("fast", 1, 10.0), ("partial", 0, 12.0)]
    assert rc == {0: 0, 1: 0} and not failed


def test_accept_physx_abandoned_explicit_classification_and_strict_default(checkout, tmp_path):
    """Opt-in accept_physx_abandoned classifies official abandoned layouts without conflating unstable."""
    args_strict = resident_args(checkout, tmp_path / "strict", "partial")
    args_optin = resident_args(checkout, tmp_path / "optin", "partial")
    args_optin.accept_physx_abandoned = True

    abandoned_result = {
        "_official_completed": True,
        "unstable_nums": 0,
        "abandoned_layout_ids": [0, 1, 5],
        "details": {"0": {"layout_id": 4, "success": True, "score": 1.0}},
    }
    assert not runner.result_complete(args_strict, abandoned_result)
    assert runner.result_complete(args_optin, abandoned_result)

    # Without official completion hook, abandoned layouts are still rejected.
    uncompleted = dict(abandoned_result, _official_completed=False)
    assert not runner.result_complete(args_optin, uncompleted)

    # Arbitrary missing layout not in abandoned_layout_ids and unstable_nums=0 is still rejected.
    unlisted = dict(abandoned_result, abandoned_layout_ids=[0, 1])
    assert not runner.result_complete(args_optin, unlisted)

    # Mixed unstable + physx_abandoned preserves distinct skip_category and failure_reason.
    args_mixed = resident_args(checkout, tmp_path / "mixed", "partial")
    args_mixed.layout_ids = [4, 5, 6]
    args_mixed.eval_num = 3
    args_mixed.accept_physx_abandoned = True
    mixed_result = {
        "_official_completed": True,
        "unstable_nums": 1,
        "abandoned_layout_ids": [5],
        "details": {"0": {"layout_id": 4, "success": True, "score": 1.0}},
    }
    assert runner.result_complete(args_mixed, mixed_result)
    abandoned = runner._authoritative_physx_abandoned(args_mixed, mixed_result)
    assert abandoned == [5]
    records = runner.build_records(
        args_mixed, mixed_result, 0, 10.0,
        approved_skipped_layout_ids=[6],
        approved_physx_abandoned_layout_ids=abandoned,
    )
    by_layout = {int(r["layout_id"]): r for r in records}
    assert by_layout[4]["success"] == 1 and not by_layout[4].get("skipped")
    assert by_layout[5]["skipped"] is True and by_layout[5]["skip_category"] == "physx_abandoned"
    assert by_layout[5]["failure_reason"] == "physx_abandoned"
    assert by_layout[6]["skipped"] is True and by_layout[6]["skip_category"] == "unstable_layout"
    assert by_layout[6]["failure_reason"] == "unstable_layout"


def test_retry_resets_stale_unstable_nums_before_retrying_pending(checkout, tmp_path):
    """Retrying pending_ids resets cumulative unstable_nums so passing layouts do not deadlock."""
    args = resident_args(checkout, tmp_path, "partial")
    with runner.ResidentKitSession(tmp_path / "session0") as session:
        assert not runner.run_resident_unit(args, session)["completed"]
    path = runner.result_dir(args).parent / f"_resume_{args.run_id}.json"
    state = json.loads(path.read_text())
    state["unstable_nums"] = 4
    path.write_text(json.dumps(state))
    with runner.ResidentKitSession(tmp_path / "session1") as session:
        result = runner.run_resident_unit(args, session)
    assert result["completed"] and result["returncode"] == 0


def test_resident_batch_does_not_retry_gave_up(monkeypatch, tmp_path):
    """Deterministic rc=3 (e.g. sitecustomize bootstrap abort) must not burn resident retries."""
    from types import SimpleNamespace

    class Session:
        def __init__(self, directory, cancel):
            pass

        def close(self):
            pass

    launched = []
    monkeypatch.setattr(runner, "ResidentKitSession", Session)
    monkeypatch.setattr(scheduling, "shard_config", lambda *a, **kw: {})
    monkeypatch.setattr(runner, "_apply_config", lambda *a: SimpleNamespace(timeout_sec=0))

    def run(args, session):
        launched.append(0)
        return {"returncode": coordinator.GAVE_UP_RETURNCODE, "completed": False}

    monkeypatch.setattr(runner, "run_resident_unit", run)
    rc, failed = scheduling.run_resident_batch(
        {}, [{"id": "partial/eps=4-5"}], [0], [("server0", 0)], tmp_path / "round",
    )
    assert launched == [0]
    assert rc == {0: coordinator.GAVE_UP_RETURNCODE}
    assert failed == [0]


def test_non_resident_run_shards_skips_repair_for_gave_up(tmp_path):
    """Non-resident run_shards must exclude rc=3 units from repair rounds while keeping them failed."""
    calls = []

    def fake_dispatch(shards, indices, **hooks):
        calls.append(list(indices))
        if len(calls) == 1:
            return {0: coordinator.GAVE_UP_RETURNCODE, 1: 1}, [0, 1]
        return {1: 0}, []

    shards = [
        {"id": "s0", "overrides": {"benchmark": {"task_name": "t0", "seed": 0, "layout_ids": [0]}}},
        {"id": "s1", "overrides": {"benchmark": {"task_name": "t1", "seed": 0, "layout_ids": [1]}}},
    ]
    failed, repairs = scheduling.run_shards(
        {"benchmark": {"kit_group_units": 1}},
        shards,
        [("ws://127.0.0.1:6000", 0)],
        tmp_path,
        fake_dispatch,
        timeout_sec=60.0,
        stagger_sec=0.0,
        max_repair_rounds=3,
    )
    assert calls == [[0, 1], [1]]
    assert failed == [0]
    assert repairs == 1

    # When only rc=3 fails, zero repair rounds are run.
    calls_only = []

    def fake_dispatch_only(shards, indices, **hooks):
        calls_only.append(list(indices))
        return {0: coordinator.GAVE_UP_RETURNCODE}, [0]

    failed_only, repairs_only = scheduling.run_shards(
        {"benchmark": {"kit_group_units": 1}},
        shards[:1],
        [("ws://127.0.0.1:6000", 0)],
        tmp_path,
        fake_dispatch_only,
        timeout_sec=60.0,
        stagger_sec=0.0,
        max_repair_rounds=3,
    )
    assert calls_only == [[0]]
    assert failed_only == [0]
    assert repairs_only == 0


@pytest.mark.parametrize("fail_before_ok,expected_repair_rounds", [(1, 0), (2, 1)])
def test_resident_coordinator_retry_recovery_reports_stats(
    monkeypatch, tmp_path, fail_before_ok, expected_repair_rounds
):
    """Resident retry recovery exposes resident_retries / resident_unit_attempts and repair_rounds."""
    from pathlib import Path
    from loongforge.evaluation.embodied.orchestrator.runners import robodojo_runner as runner

    attempts_seen = []

    def fake_run_resident_unit(args, session):
        attempt = len(attempts_seen)
        attempts_seen.append(attempt)
        if attempt < fail_before_ok:
            return {"returncode": 1, "completed": False, "error": "transient crash"}
        worker_dir = Path(args.output_dir)
        worker_dir.mkdir(parents=True, exist_ok=True)
        run_id = getattr(args, "kit_unit_run_id", None) or getattr(args, "run_id", "resident_ok")
        (worker_dir / "results.jsonl").write_text(
            json.dumps({
                "benchmark": "robodojo",
                "task_suite": "t",
                "env_cfg_type": "custom",
                "seed": 17,
                "episode_id": "t/custom/seed17/episode0",
                "episode_idx": 0,
                "layout_id": 4,
                "planned_layout_id": 4,
                "success": 1,
                "skipped": False,
                "run_id": run_id,
            }) + "\n",
            encoding="utf-8",
        )
        (worker_dir / "robodojo_summary.json").write_text(
            json.dumps({"completed": True, "returncode": 0, "run_id": run_id}),
            encoding="utf-8",
        )
        return {"returncode": 0, "completed": True}

    monkeypatch.setattr(runner, "run_resident_unit", fake_run_resident_unit)
    monkeypatch.setattr(coordinator, "wait_healthz", lambda *a, **kw: None)

    out_dir = tmp_path / f"recover_{fail_before_ok}"
    result = coordinator.run(
        {
            "benchmark": {
                "name": "robodojo",
                "task_episodes": {"t": 1},
                "seed": 17,
                "env_cfg_type": "custom",
                "task_layout_ids": {"t": [4]},
                "episodes_per_chunk": 1,
                "kit_group_units": 2,
            },
            "coordinator": {"max_repair_rounds": 2},
            "servers": [{"gpus": [0]}],
            "pools": {"gpu_sim": {"n_sims_per_server": 1}},
            "server": {"external_url": "ws://127.0.0.1:6000"},
            "run": {"output_dir": str(out_dir), "run_id": "resident_recover"},
        },
        "",
    )
    assert result["validation"]["ok"] is True
    assert result["failed_units"] == []
    assert result["n_units"] == 1
    assert result["n_units_launched"] == 1
    assert result["repair_rounds"] == expected_repair_rounds
    assert result["resident_retries"] == fail_before_ok
    assert result["resident_unit_attempts"] == fail_before_ok + 1
    persisted = json.loads((out_dir / "coordinator_result.json").read_text(encoding="utf-8"))
    assert persisted["resident_retries"] == fail_before_ok
    assert persisted["resident_unit_attempts"] == fail_before_ok + 1
    assert persisted["repair_rounds"] == expected_repair_rounds


def test_resident_coordinator_persistent_failure_reports_repair_rounds_and_warning(
    monkeypatch, tmp_path, capsys
):
    """Persistent resident failure reports real repair_rounds, resident_retries and accurate warning."""
    from loongforge.evaluation.embodied.orchestrator.runners import robodojo_runner as runner

    calls = []

    def always_fail(args, session):
        calls.append(args.output_dir)
        return {"returncode": 1, "completed": False, "error": "persistent crash"}

    monkeypatch.setattr(runner, "run_resident_unit", always_fail)
    monkeypatch.setattr(coordinator, "wait_healthz", lambda *a, **kw: None)

    max_repair_rounds = 2
    out_dir = tmp_path / "persist_fail"
    result = coordinator.run(
        {
            "benchmark": {
                "name": "robodojo",
                "task_episodes": {"t": 1},
                "seed": 17,
                "env_cfg_type": "custom",
                "task_layout_ids": {"t": [4]},
                "episodes_per_chunk": 1,
                "kit_group_units": 2,
            },
            "coordinator": {"max_repair_rounds": max_repair_rounds},
            "servers": [{"gpus": [0]}],
            "pools": {"gpu_sim": {"n_sims_per_server": 1}},
            "server": {"external_url": "ws://127.0.0.1:6000"},
            "run": {"output_dir": str(out_dir), "run_id": "resident_fail"},
        },
        "",
    )
    expected_attempts = coordinator.MAX_ATTEMPTS + max_repair_rounds
    assert len(calls) == expected_attempts
    assert result["validation"]["ok"] is False
    assert result["failed_units"] == [0]
    assert result["n_units"] == 1
    assert result["n_units_launched"] == 1
    assert result["repair_rounds"] == max_repair_rounds
    assert result["resident_retries"] == expected_attempts - 1
    assert result["resident_unit_attempts"] == expected_attempts
    err = capsys.readouterr().err
    assert (
        f"after {max_repair_rounds} repair round(s) ({expected_attempts - 1} resident retry attempt(s))"
        in err
    )
