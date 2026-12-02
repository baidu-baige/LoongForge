# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the Kit-reuse driver and the Kit-group orchestration (no Isaac Sim).

``kit_reuse_driver`` is exercised with a fake official module (the only contract it needs is
``args_cli`` / ``simulation_app`` / ``enable_monitor`` / ``main()`` / ``create_eval_env``), so
the loop, the environment/argument rewriting, the marker bookkeeping and the error paths are
covered without importing ``isaaclab``.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import types
from typing import Any, Dict, List, Optional

import pytest

from loongforge.embodied.eval.orchestrator import coordinator, planning
from loongforge.embodied.eval.orchestrator.runners import robodojo_runner
from loongforge.embodied.eval.tools import kit_reuse_driver

_ROBODOJO_ROOT = pathlib.Path(os.environ.get("ROBODOJO_ROOT", "/nonexistent"))


@pytest.fixture(autouse=True)
def _restore_environ():
    """The driver writes ``os.environ`` directly; every test starts from the real one."""
    saved = dict(os.environ)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


class _FakeApp:
    """Stand-in for ``SimulationApp`` used to count ``close()``."""

    def __init__(self) -> None:
        self.close_calls = 0
        self.ping = "app"

    def close(self) -> str:
        self.close_calls += 1
        return "closed"


class _FakeOfficialModule(types.ModuleType):
    """The subset of the official ``main.py`` module the driver relies on."""

    def __init__(self, behaviour: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(kit_reuse_driver.MODULE_NAME)
        self.args_cli = argparse.Namespace(**{field: None for field in kit_reuse_driver.UNIT_ARG_FIELDS})
        self.args_cli.kit_args = " --enable a"
        self.args_cli.headless = True
        # ``layout_ids`` is a LoongForge concept: the official client gets it as a resume
        # manifest, never as an ``args_cli`` field.
        self.args_cli.layout_ids = None
        self.simulation_app = _FakeApp()
        self.enable_monitor = False
        self.calls: List[Dict[str, Any]] = []
        self.envs: List[Any] = []
        self.behaviour = behaviour or {}
        self._physx_monitor_needed = lambda task_name: False
        self.get_monitor = lambda: None
        self.create_eval_env = self._create_eval_env
        self.monitor_starts = 0

    def _create_eval_env(self, *args: Any, **kwargs: Any) -> Any:
        env = object()
        self.envs.append(env)
        return env

    def main(self) -> None:
        """Record what one official invocation would see, then apply the scripted outcome."""
        self.calls.append(
            {
                "task_name": self.args_cli.task_name,
                "num_envs": self.args_cli.num_envs,
                "layout_ids": self.args_cli.layout_ids,
                "seed": self.args_cli.seed,
                "run_id": os.environ.get("ROBODOJO_RUN_ID"),
                "eval_num": os.environ.get("EVAL_NUM"),
                "enable_monitor": self.enable_monitor,
                "argv": list(sys.argv),
            }
        )
        action = self.behaviour.get(self.args_cli.task_name)
        if action == "raise":
            raise RuntimeError("simulated official crash")
        if isinstance(action, int):
            raise SystemExit(action)
        self.create_eval_env()  # the official client builds one env per main()
        # ... and closes the app at the end of every invocation (line 449 of main.py).
        self.simulation_app.close()


def _unit(index: int, tmp_path: pathlib.Path, **overrides: Any) -> Dict[str, Any]:
    raw = {
        "task_name": f"task{index}",
        "layout_ids": [index, index + 1],
        "eval_num": 2,
        "run_id": f"r{index}",
        "seed": 7,
        "additional_info": "ckpt_name=x",
        "device_id": 3,
        "port": 10000 + index,
        "host": "127.0.0.1",
        "protocol": "ws",
        "policy_server_url": f"ws://127.0.0.1:{10000 + index}",
        "env_cfg_type": "arx_x5",
        "num_envs": 1,
        "policy_name": "LoongForge",
        "output_dir": str(tmp_path / f"u{index}"),
    }
    raw.update(overrides)
    return kit_reuse_driver.normalize_unit(raw, index)


# --------------------------------------------------------------------------- driver: loop


def test_driver_runs_every_unit_and_closes_kit_once(tmp_path):
    """Each unit rewrites the env + args and calls main(); Kit is closed exactly once."""
    module = _FakeOfficialModule()
    app = module.simulation_app
    units = [_unit(0, tmp_path), _unit(1, tmp_path)]
    main_py = tmp_path / "src" / "eval_client" / "main.py"

    assert kit_reuse_driver.run_queue(module, units, main_py) == 0

    assert [call["run_id"] for call in module.calls] == ["r0", "r1"]
    assert [call["eval_num"] for call in module.calls] == ["2", "2"]
    assert [call["task_name"] for call in module.calls] == ["task0", "task1"]
    assert [call["num_envs"] for call in module.calls] == [1, 1]
    assert [call["argv"][0] for call in module.calls] == [str(main_py), str(main_py)]
    for call in module.calls:
        assert "--headless" in call["argv"] and "--enable_cameras" in call["argv"]
        assert "--num_envs" in call["argv"]
    # Every unit's main() ran to completion -> one marker each.
    for unit in units:
        marker = json.loads(kit_reuse_driver.marker_path(unit).read_text(encoding="utf-8"))
        assert marker["run_id"] == unit["run_id"] and marker["returncode"] == 0
        assert marker["wall_sec"] >= 0.0
    # close() was called by every unit's main() and blocked, then forwarded once at the end.
    guard = module.simulation_app
    assert isinstance(guard, kit_reuse_driver.SimulationAppGuard)
    assert guard.close_calls == len(units) + 1 and guard.closed is True
    assert app.close_calls == 1


def test_driver_clears_eval_num_for_a_native_count_unit(tmp_path):
    """A unit without layout ids must not inherit the previous unit's EVAL_NUM cap."""
    os.environ["EVAL_NUM"] = "99"
    module = _FakeOfficialModule()
    units = [
        _unit(0, tmp_path),
        _unit(1, tmp_path, layout_ids=[], eval_num=0),  # native episode count
    ]

    assert kit_reuse_driver.run_queue(module, units) == 0

    assert module.calls[0]["eval_num"] == "2"      # from the unit's layout ids
    assert module.calls[1]["eval_num"] is None     # inherited cap removed


def test_driver_recomputes_enable_monitor_per_unit(tmp_path):
    """``enable_monitor`` follows the unit's task, not the import-time task."""
    module = _FakeOfficialModule()
    needs = {"task0": False, "task1": True}
    module._physx_monitor_needed = lambda task_name: needs[task_name]
    fake_monitor = types.ModuleType("src.eval_client.physx_warning_monitor")
    started: List[bool] = []

    class _Monitor:
        def start(self, enabled: bool = True) -> None:
            started.append(enabled)

    fake_monitor.get_monitor = lambda: _Monitor()
    fake_monitor.PhysXBrokenError = type("PhysXBrokenError", (Exception,), {})
    fake_monitor.PhysXFatalError = type("PhysXFatalError", (Exception,), {})
    sys.modules["src.eval_client.physx_warning_monitor"] = fake_monitor
    try:
        units = [_unit(0, tmp_path), _unit(1, tmp_path)]
        assert kit_reuse_driver.run_queue(module, units) == 0
    finally:
        sys.modules.pop("src.eval_client.physx_warning_monitor", None)

    assert [call["enable_monitor"] for call in module.calls] == [False, True]
    # Arming late (unit 1's task needs it) must start the real monitor and rebind the globals.
    assert started == [True]
    assert module.get_monitor is fake_monitor.get_monitor
    assert module.PhysXFatalError is fake_monitor.PhysXFatalError


def test_driver_skips_a_unit_whose_marker_exists(tmp_path):
    """A restarted driver (bash retry) must not re-run a unit that already finished."""
    module = _FakeOfficialModule()
    units = [_unit(0, tmp_path), _unit(1, tmp_path)]
    kit_reuse_driver.write_marker(units[0])

    assert kit_reuse_driver.run_queue(module, units) == 0

    assert [call["run_id"] for call in module.calls] == ["r1"]


def test_driver_ignores_a_marker_from_another_run_id(tmp_path):
    """A stale marker (same dir, other run id) is not a completion."""
    module = _FakeOfficialModule()
    unit = _unit(0, tmp_path)
    path = kit_reuse_driver.marker_path(unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"run_id": "someone-else"}), encoding="utf-8")

    assert kit_reuse_driver.read_marker(unit) is None
    assert kit_reuse_driver.run_queue(module, [unit]) == 0
    assert len(module.calls) == 1


def test_driver_propagates_an_exception_and_stops_the_group(tmp_path):
    """An exception is logged (not swallowed), no marker is written and the group stops."""
    module = _FakeOfficialModule(behaviour={"task0": "raise"})
    app = module.simulation_app
    units = [_unit(0, tmp_path), _unit(1, tmp_path)]

    assert kit_reuse_driver.run_queue(module, units) == 1

    assert len(module.calls) == 1  # unit 1 never started: the Kit state is unknown
    assert not kit_reuse_driver.marker_path(units[0]).exists()
    assert app.close_calls == 1  # Kit is still shut down on the failure path


@pytest.mark.parametrize("code", [99, 134, 139])
def test_driver_passes_physx_fatal_codes_through(tmp_path, code):
    """PhysX fatal codes keep their meaning so ``eval_policy.sh`` restarts the group."""
    module = _FakeOfficialModule(behaviour={"task0": code})
    units = [_unit(0, tmp_path), _unit(1, tmp_path)]

    assert kit_reuse_driver.run_queue(module, units) == code
    assert len(module.calls) == 1
    assert not kit_reuse_driver.marker_path(units[0]).exists()


def test_driver_rejects_a_group_that_needs_two_devices(tmp_path):
    units = [_unit(0, tmp_path), _unit(1, tmp_path, device_id=5)]
    with pytest.raises(ValueError, match="device_id"):
        kit_reuse_driver.check_homogeneous(units)


def test_normalize_unit_defaults_and_validation(tmp_path):
    unit = kit_reuse_driver.normalize_unit({"task_name": "t", "run_id": "r"}, 0)
    assert unit["num_envs"] == 1 and unit["host"] == "127.0.0.1" and unit["protocol"] == "ws"
    assert unit["layout_ids"] == [] and unit["policy_name"] == kit_reuse_driver.DEFAULT_POLICY_NAME
    with pytest.raises(ValueError, match="task_name"):
        kit_reuse_driver.normalize_unit({"run_id": "r"}, 0)
    with pytest.raises(ValueError, match="run_id"):
        kit_reuse_driver.normalize_unit({"task_name": "t"}, 0)
    with pytest.raises(ValueError, match="num_envs"):
        kit_reuse_driver.normalize_unit({"task_name": "t", "run_id": "r", "num_envs": 0}, 0)


def test_unit_eval_num_prefers_the_layout_count():
    assert kit_reuse_driver.unit_eval_num({"layout_ids": [3, 1], "eval_num": 9}) == 2
    assert kit_reuse_driver.unit_eval_num({"layout_ids": [], "eval_num": 9}) == 9
    assert kit_reuse_driver.unit_eval_num({}) == 0


def test_unit_argv_mirrors_the_official_script(tmp_path):
    unit = _unit(0, tmp_path)
    argv = kit_reuse_driver.unit_argv("main.py", unit)
    assert "--headless" in argv and "--enable_cameras" in argv
    kit_args = argv[argv.index("--kit_args") + 1]
    for extension in kit_reuse_driver.KIT_ENABLE_EXTS:
        assert f"--enable {extension}" in kit_args
    assert "--root_dir" not in argv  # the bash script consumes it, main.py never sees it
    assert argv[argv.index("--policy_server_url") + 1] == "ws://127.0.0.1:10000"


def test_load_queue_rejects_an_empty_list(tmp_path):
    path = tmp_path / "queue.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        kit_reuse_driver.load_queue(str(path))


# ------------------------------------------------------------------- planning: kit groups


def _robodojo_config(**benchmark: Any) -> Dict[str, Any]:
    return {"benchmark": {"name": "robodojo", "task_episodes": {"a": 4, "b": 3}, "episodes_per_chunk": 1, **benchmark}}


def test_kit_group_units_defaults_to_one_and_rejects_zero():
    assert planning.kit_group_units({}) == 1
    assert planning.kit_group_units({"benchmark": {"kit_group_units": 3}}) == 3
    with pytest.raises(ValueError, match=">= 1"):
        planning.kit_group_units({"benchmark": {"kit_group_units": 0}})
    with pytest.raises(ValueError, match="integer"):
        planning.kit_group_units({"benchmark": {"kit_group_units": "lots"}})


def test_plan_shards_is_unchanged_when_kit_groups_are_off():
    """The default (1) must return exactly what the RoboDojo planner returns."""
    config = _robodojo_config()
    assert planning.plan_shards(config, 4) == planning.plan_robodojo(config, 4)


def test_group_kit_units_packs_balanced_groups():
    shards = [
        {"id": f"a/eps={i}", "overrides": {"benchmark": {"task_name": "a", "layout_ids": [i], "eval_num": 1}},
         "expected": 1}
        for i in range(7)
    ]
    groups = planning.group_kit_units(shards, 3)
    assert [len(planning.shard_kit_units(group)) for group in groups] == [3, 2, 2]
    assert [group["expected"] for group in groups] == [3, 2, 2]
    assert sum(group["expected"] for group in groups) == 7
    # Members keep their own patches, in order, with the unit id the runner logs.
    members = [member for group in groups for member in planning.shard_kit_units(group)]
    assert [member["layout_ids"] for member in members] == [[i] for i in range(7)]
    assert [member["unit_id"] for member in members] == [shard["id"] for shard in shards]
    assert len({group["id"] for group in groups}) == len(groups)


def test_group_kit_units_keeps_single_member_groups_as_they_were():
    shards = [{"id": "a/eps=0", "overrides": {"benchmark": {"task_name": "a", "layout_ids": [0]}}, "expected": 1}]
    assert planning.group_kit_units(shards, 4) == shards


def test_plan_shards_groups_robodojo_units_and_keeps_coverage():
    flat = planning.plan_robodojo(_robodojo_config(), 4)
    grouped = planning.plan_shards(_robodojo_config(kit_group_units=2), 4)
    assert sum(group["expected"] for group in grouped) == sum(shard["expected"] for shard in flat)
    # 7 units in groups of 2: three pairs plus the lone tail unit, which stays as it was.
    assert [len(planning.shard_kit_units(group)) for group in grouped] == [2, 2, 2, 0]
    assert all(group["expected"] == max(1, len(planning.shard_kit_units(group))) for group in grouped)


def test_plan_shards_does_not_group_other_benchmarks():
    config = {"benchmark": {"name": "libero", "suites": ["a"], "task_ids": [0], "episodes_per_task": 4,
                            "episodes_per_chunk": 1, "kit_group_units": 4}}
    shards = planning.plan_shards(config, 4)
    assert all(not planning.shard_kit_units(shard) for shard in shards)


# ------------------------------------------------------- coordinator: group shard handling


def _group_shard() -> Dict[str, Any]:
    return {
        "id": "kit[a/eps=0..a/eps=1]",
        "expected": 2,
        "overrides": {"benchmark": {"kit_units": [
            {"task_name": "a", "layout_ids": [0], "episode_offset": 0, "eval_num": 1, "unit_id": "a/eps=0"},
            {"task_name": "a", "layout_ids": [1], "episode_offset": 1, "eval_num": 1, "unit_id": "a/eps=1"},
        ]}},
    }


def test_coordinator_passes_kit_units_into_the_unit_config():
    config = {"benchmark": {"name": "robodojo"}, "run": {"run_id": "lf_x"},
              "servers": [{"gpus": [0]}], "pools": {"gpu_sim": {"n_sims_per_server": 1}}}
    shard_cfg = coordinator._shard_config(config, _group_shard(), "ws://127.0.0.1:6000", "/tmp/out",
                                          gpu=0, pin_gpu=True, worker_index=2)
    assert shard_cfg["benchmark"]["kit_units"] == _group_shard()["overrides"]["benchmark"]["kit_units"]
    assert shard_cfg["run"]["run_id"] == "lf_x_w2"


def test_coordinator_repairs_a_kit_group_as_a_whole():
    """Splitting a group would need a sim process per member; re-run it (units resume)."""
    shard = _group_shard()
    assert coordinator._repair_shards(shard, chunk=1, slots=[0]) == [shard]


# ------------------------------------------------------------- runner: kit group plumbing


def _runner_args(tmp_path: pathlib.Path, **overrides: Any) -> argparse.Namespace:
    args = robodojo_runner.build_argparser().parse_args([])
    args.robodojo_root = str(tmp_path)
    args.loongforge_root = str(tmp_path)
    args.output_dir = str(tmp_path / "out")
    args.task_name = "stack_bowls"
    args.run_id = "lf_test"
    args.seed = 0
    args.device_id = 0
    args.env_cfg_type = "arx_x5"
    args.additional_info = "ckpt_name=x,action_type=joint"
    args.first_chunk_len, args.chunk_len = 2, 12
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_runner_maps_kit_units_from_the_config():
    config = {"benchmark": {"name": "robodojo", "task_name": "a", "kit_units": [{"task_name": "a", "layout_ids": [0]}]}}
    args = robodojo_runner._apply_config(robodojo_runner.build_argparser().parse_args([]), config)
    assert args.kit_units == [{"task_name": "a", "layout_ids": [0]}]


def test_runner_without_kit_units_takes_the_one_unit_path(monkeypatch, tmp_path):
    """No ``kit_units`` (or one entry) must not touch ``run_kit_group``."""
    args = _runner_args(tmp_path)
    called: List[str] = []
    monkeypatch.setattr(robodojo_runner, "run_kit_group", lambda *a, **k: called.append("group"))
    monkeypatch.setattr(robodojo_runner, "check_robodojo_root",
                        lambda *a, **k: (_ for _ in ()).throw(SystemExit("reached the one-unit path")))
    with pytest.raises(SystemExit, match="one-unit path"):
        robodojo_runner.run_evaluation(args)
    args.kit_units = [{"task_name": "a"}]
    with pytest.raises(SystemExit, match="one-unit path"):
        robodojo_runner.run_evaluation(args)
    assert called == []


def test_runner_dispatches_multi_unit_groups(monkeypatch, tmp_path):
    args = _runner_args(tmp_path, kit_units=[{"task_name": "a"}, {"task_name": "b"}])
    seen: List[Any] = []
    monkeypatch.setattr(robodojo_runner, "run_kit_group", lambda a, units: seen.append(list(units)) or {"returncode": 0})
    assert robodojo_runner.run_evaluation(args) == {"returncode": 0}
    assert len(seen) == 1 and len(seen[0]) == 2


def test_kit_num_envs_reads_the_sim_config_and_caps_by_episodes(tmp_path):
    (tmp_path / "env_cfg" / "sim").mkdir(parents=True)
    (tmp_path / "env_cfg" / "arx_x5.yml").write_text("config:\n  sim: sim\n", encoding="utf-8")
    (tmp_path / "env_cfg" / "sim" / "sim.yml").write_text("scene:\n  num_envs: 10\n", encoding="utf-8")
    args = _runner_args(tmp_path)
    assert robodojo_runner.kit_num_envs(args) == 10          # the sim config's count
    args.eval_num = 3
    assert robodojo_runner.kit_num_envs(args) == 3           # never more envs than episodes
    args.num_envs = 2
    assert robodojo_runner.kit_num_envs(args) == 2           # an explicit count wins


def test_kit_eval_policy_script_swaps_only_the_client_invocation(tmp_path):
    """The group copy keeps the bash retry loop and replaces the client with the driver."""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    official = (
        "#!/usr/bin/env bash\n"
        f"{robodojo_runner._EVAL_POLICY_ROOT_LINE}\n"
        "MAX_BASH_RETRIES=10\n"
        "while : ; do\n"
        f"{robodojo_runner.EVAL_POLICY_CLIENT_BLOCK}"
        "  rc=$?\n"
        "  case \"$rc\" in\n"
        "    0) exit 0 ;;\n"
        "    99|134|139) sleep 5 ;;\n"
        "    *) exit \"$rc\" ;;\n"
        "  esac\n"
        "done\n"
    )
    (scripts / "eval_policy.sh").write_text(official, encoding="utf-8")
    args = _runner_args(tmp_path)
    queue_path = tmp_path / "kit_queue.json"

    copy = robodojo_runner.kit_eval_policy_script(args, queue_path)
    text = copy.read_text(encoding="utf-8")

    assert "src/eval_client/main.py" not in text
    assert str(pathlib.Path(kit_reuse_driver.__file__).resolve()) in text
    assert str(queue_path) in text and str(tmp_path.resolve()) in text
    assert "99|134|139" in text and "MAX_BASH_RETRIES" in text  # retry loop intact
    assert f'PROJECT_ROOT="{tmp_path.resolve()}"' in text


def test_kit_eval_policy_script_refuses_a_changed_official_script(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "eval_policy.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed"):
        robodojo_runner.kit_eval_policy_script(_runner_args(tmp_path), tmp_path / "q.json")


def test_kit_client_block_matches_the_official_script():
    """The verbatim block must still exist in a real checkout (skipped without one)."""
    script = _ROBODOJO_ROOT / "scripts" / "eval_policy.sh"
    if not script.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the parity check")
    text = script.read_text(encoding="utf-8")
    assert text.count(robodojo_runner.EVAL_POLICY_CLIENT_BLOCK) == 1
    assert robodojo_runner._EVAL_POLICY_ROOT_LINE in text


def test_unit_argv_only_uses_flags_the_official_client_accepts():
    """Every flag the driver synthesises exists in ``main.py`` or comes from AppLauncher."""
    import ast

    main_py = _ROBODOJO_ROOT / "src" / "eval_client" / "main.py"
    if not main_py.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the parity check")
    tree = ast.parse(main_py.read_text(encoding="utf-8"))
    declared = {
        argument.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "add_argument"
        for argument in node.args
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str)
    }
    # AppLauncher.add_app_launcher_args supplies these; they are not declared in main.py.
    from_app_launcher = {"--headless", "--enable_cameras", "--kit_args", "--device"}
    argv = kit_reuse_driver.unit_argv("main.py", _unit(0, pathlib.Path("/tmp")))
    ours = {token for token in argv if token.startswith("--")}
    assert ours - from_app_launcher <= declared
    # The official script's required flags must all be there.
    assert {"--task_name", "--env_cfg_type", "--device_id", "--policy_name", "--port",
            "--seed", "--additional_info"} <= ours


def _fake_checkout(tmp_path: pathlib.Path) -> None:
    """env_cfg files ``kit_num_envs`` reads, mirroring the official layout."""
    (tmp_path / "env_cfg" / "sim").mkdir(parents=True, exist_ok=True)
    (tmp_path / "env_cfg" / "arx_x5.yml").write_text("config:\n  sim: sim\n", encoding="utf-8")
    (tmp_path / "env_cfg" / "sim" / "sim.yml").write_text("scene:\n  num_envs: 10\n", encoding="utf-8")


def test_kit_unit_args_give_each_unit_its_own_identity(tmp_path):
    """Distinct run id, output dir and policy-server port; no nested group in the unit."""
    _fake_checkout(tmp_path)
    args = _runner_args(tmp_path, kit_units=[{"task_name": "a"}, {"task_name": "b"}])
    output_dir = tmp_path / "out"
    first = robodojo_runner._kit_unit_args(
        args, {"task_name": "a", "layout_ids": [4, 5], "episode_offset": 4, "eval_num": 2}, 0, output_dir
    )
    second = robodojo_runner._kit_unit_args(args, {"task_name": "b", "layout_ids": [0]}, 1, output_dir)
    assert first.run_id == "lf_test_u0" and second.run_id == "lf_test_u1"
    assert first.output_dir == str(output_dir / "units" / "u0")
    assert first.policy_server_port != second.policy_server_port
    assert first.layout_ids == [4, 5] and first.episode_offset == 4 and first.eval_num == 2
    assert first.kit_units is None and second.kit_units is None
    entry = robodojo_runner._kit_queue_entry(first, 0)
    assert entry["run_id"] == "lf_test_u0" and entry["port"] == first.policy_server_port
    assert entry["env_cfg_type"] == "arx_x5" and entry["num_envs"] == 2  # capped by eval_num
    assert entry["policy_name"] == robodojo_runner.PLUGIN_NAME


def test_run_kit_group_wires_units_records_and_markers(monkeypatch, tmp_path):
    """The group path keeps one run id / output dir / resumable unit while sharing one sim."""
    _fake_checkout(tmp_path)
    args = _runner_args(tmp_path)
    monkeypatch.setattr(robodojo_runner, "check_robodojo_root", lambda *a, **k: None)
    monkeypatch.setattr(robodojo_runner, "ensure_plugin", lambda *a, **k: None)
    monkeypatch.setattr(robodojo_runner, "write_policy_deploy_config", lambda *a, **k: {})
    monkeypatch.setattr(robodojo_runner, "start_policy_server", lambda *a, **k: object())
    monkeypatch.setattr(robodojo_runner, "_wait_port", lambda *a, **k: None)
    monkeypatch.setattr(robodojo_runner, "_stop_process_group", lambda *a, **k: None)
    monkeypatch.setattr(robodojo_runner, "kit_eval_policy_script", lambda a, q: tmp_path / "eval_policy_kit.sh")
    restricted: List[str] = []

    def _fake_layout_restriction(unit_args: argparse.Namespace):
        # The runner writes each unit's resume manifest before the sim starts.
        restricted.append(unit_args.run_id)
        unit_args.eval_num = len(unit_args.layout_ids or []) or None
        return None

    monkeypatch.setattr(robodojo_runner, "write_layout_restriction", _fake_layout_restriction)
    queue_path = tmp_path / "out" / "kit_queue.json"
    launches: List[Dict[str, Any]] = []
    skip_markers: set = set()

    class _FakeSimProc:
        """Stands in for the bash+driver process: writes results and markers like it does."""

        returncode = 0
        pid = 1

        def __init__(self, command: List[str], **kwargs: Any) -> None:
            entries = json.loads(queue_path.read_text(encoding="utf-8"))
            normalized = [kit_reuse_driver.normalize_unit(entry, entry["index"]) for entry in entries]
            # What the real driver sees when it starts: markers of an earlier attempt.
            launches.append({unit["run_id"]: kit_reuse_driver.read_marker(unit) is not None for unit in normalized})
            for entry, unit in zip(entries, normalized):
                if kit_reuse_driver.read_marker(unit) is not None:
                    continue  # the driver skips finished units
                source = (
                    tmp_path / "eval_result" / "RoboDojo" / entry["task_name"] / entry["policy_name"]
                    / entry["env_cfg_type"] / f'{entry["seed"]}_{entry["additional_info"]}' / entry["run_id"]
                )
                source.mkdir(parents=True, exist_ok=True)
                (source / "_result.json").write_text(json.dumps({
                    "details": {"0": {"layout_id": entry["layout_ids"][0], "success": True, "score": 1.0}},
                    "success_rate": 1.0, "score": 100.0, "eval_time": 1,
                }), encoding="utf-8")
                if unit["run_id"] in skip_markers:
                    continue  # simulates a unit that died before finishing
                kit_reuse_driver.write_marker(unit, {"wall_sec": 1.5})

        def wait(self, timeout: Optional[float] = None) -> int:
            return 0

        def poll(self) -> int:
            return 0

    monkeypatch.setattr(robodojo_runner.subprocess, "Popen", _FakeSimProc)

    specs = [
        {"task_name": "a", "layout_ids": [0], "eval_num": 1, "episode_offset": 0},
        {"task_name": "b", "layout_ids": [0], "eval_num": 1, "episode_offset": 0},
    ]
    summary = robodojo_runner.run_kit_group(args, specs)

    assert restricted == ["lf_test_u0", "lf_test_u1"]
    assert summary["returncode"] == 0 and summary["n_units"] == 2
    assert summary["n_units_completed"] == 2 and summary["n_episodes"] == 2
    assert summary["success_rate"] == 1.0 and summary["score"] == 100.0
    # Each unit keeps its own rows; the group's results.jsonl carries the same rows for the
    # coordinator's coverage/aggregation.
    group_rows = [
        json.loads(line)
        for line in (tmp_path / "out" / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.startswith("{")
    ]
    assert {row["run_id"] for row in group_rows} == {"lf_test_u0", "lf_test_u1"}
    for index in (0, 1):
        unit_rows = (tmp_path / "out" / "units" / f"u{index}" / "results.jsonl").read_text(encoding="utf-8")
        assert "lf_test_u" in unit_rows
        assert (tmp_path / "out" / "units" / f"u{index}" / "robodojo_summary.json").is_file()

    # A re-run keeps the finished units (they are skipped by their marker) and reports the
    # unit that died without a marker as failed, even though the sim exited 0.
    unit_one = kit_reuse_driver.normalize_unit(json.loads(queue_path.read_text(encoding="utf-8"))[1], 1)
    kit_reuse_driver.marker_path(unit_one).unlink()
    skip_markers.add("lf_test_u1")
    (tmp_path / "out" / "results.jsonl").unlink()
    retried = robodojo_runner.run_kit_group(args, specs)
    assert launches[-1] == {"lf_test_u0": True, "lf_test_u1": False}
    assert retried["n_units_completed"] == 1
    assert retried["units"][0]["completed"] is True
    assert retried["units"][1]["completed"] is False and retried["units"][1]["returncode"] == 1

    # run.restart: true is the way to force every unit again.
    args.restart = True
    robodojo_runner.run_kit_group(args, specs)
    assert launches[-1] == {"lf_test_u0": False, "lf_test_u1": False}


