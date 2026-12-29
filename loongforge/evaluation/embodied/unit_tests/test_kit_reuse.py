# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for resident Kit arguments, process state and completion markers."""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import types
from typing import Any, Dict

import pytest

from loongforge.evaluation.embodied.orchestrator import planning
from loongforge.evaluation.embodied.orchestrator.runners import robodojo_runner
from loongforge.evaluation.embodied.orchestrator.runners.robodojo import kit_driver as robodojo_kit_driver
from loongforge.evaluation.embodied.orchestrator.runners.robodojo.planning import kit_group_units, plan_robodojo

_ROBODOJO_ROOT = pathlib.Path(os.environ.get("ROBODOJO_ROOT", "/nonexistent"))


class _FakeApp:
    """Stand-in for ``SimulationApp`` used to count ``close()``."""

    def __init__(self) -> None:
        self.close_calls = 0
        self.ping = "app"

    def close(self) -> str:
        self.close_calls += 1
        return "closed"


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
    return robodojo_kit_driver.normalize_unit(raw, index)


def test_simulation_app_guard_defers_close_until_shutdown():
    app = _FakeApp()
    guard = robodojo_kit_driver.SimulationAppGuard(app)
    assert guard.ping == "app"
    assert guard.close() is None
    assert guard.close() is None
    assert app.close_calls == 0 and not guard.closed
    guard.allow_close = True
    assert guard.close() == "closed"
    assert guard.close_calls == 3 and guard.closed
    assert app.close_calls == 1


def test_driver_clears_eval_num_for_a_native_count_unit(tmp_path, monkeypatch):
    """A unit without layout ids must not inherit the previous unit's EVAL_NUM cap."""
    for key in ("ROBODOJO_RUN_ID", "EVAL_NUM", "LOONGFORGE_ROBODOJO_LAYOUT_PLAN", "ROBODOJO_FATAL_RESTART_COUNT"):
        monkeypatch.setenv(key, "previous")
    plan = str(tmp_path / "layout_plan.json")
    robodojo_kit_driver._apply_unit_env(_unit(0, tmp_path, layout_plan=plan))
    assert os.environ["ROBODOJO_RUN_ID"] == "r0"
    assert os.environ["EVAL_NUM"] == "2"
    assert os.environ["LOONGFORGE_ROBODOJO_LAYOUT_PLAN"] == plan
    assert "ROBODOJO_FATAL_RESTART_COUNT" not in os.environ

    robodojo_kit_driver._apply_unit_env(_unit(1, tmp_path, layout_ids=[], eval_num=0))
    assert os.environ["ROBODOJO_RUN_ID"] == "r1"
    assert "EVAL_NUM" not in os.environ
    assert "LOONGFORGE_ROBODOJO_LAYOUT_PLAN" not in os.environ


def test_driver_rewrites_only_per_unit_args(tmp_path):
    args_cli = argparse.Namespace(headless=True, kit_args=" --enable a")
    module = types.SimpleNamespace(args_cli=args_cli)
    for index in (0, 1):
        unit = _unit(index, tmp_path, num_envs=index + 1)
        robodojo_kit_driver._apply_unit_args(module, unit)
        assert vars(args_cli) == {field: unit[field] for field in robodojo_kit_driver.UNIT_ARG_FIELDS} | {
            "headless": True, "kit_args": " --enable a",
        }


def test_driver_recomputes_enable_monitor_per_unit(monkeypatch):
    """``enable_monitor`` follows the unit's task, not the import-time task."""
    module = types.SimpleNamespace(_physx_monitor_needed=lambda task: task == "task1", get_monitor=lambda: None)
    fake_monitor = types.ModuleType("src.eval_client.physx_warning_monitor")
    started = []

    class _Monitor:
        def start(self, enabled: bool = True) -> None:
            started.append(enabled)

    fake_monitor.get_monitor = lambda: _Monitor()
    fake_monitor.PhysXBrokenError = type("PhysXBrokenError", (Exception,), {})
    fake_monitor.PhysXFatalError = type("PhysXFatalError", (Exception,), {})
    monkeypatch.setitem(sys.modules, fake_monitor.__name__, fake_monitor)

    assert robodojo_kit_driver._configure_monitor(module, "task0") is False
    assert module.enable_monitor is False
    assert robodojo_kit_driver._configure_monitor(module, "task1") is True
    assert module.enable_monitor is True
    # Arming late (unit 1's task needs it) must start the real monitor and rebind the globals.
    assert started == [True]
    assert module.get_monitor is fake_monitor.get_monitor
    assert module.PhysXFatalError is fake_monitor.PhysXFatalError


def test_driver_ignores_a_marker_from_another_run_id(tmp_path):
    """A stale marker (same dir, other run id) is not a completion."""
    unit = _unit(0, tmp_path)
    robodojo_kit_driver.write_marker(unit, {"run_id": "someone-else"})
    assert robodojo_kit_driver.read_marker(unit) is None


def test_driver_rejects_units_that_need_two_devices(tmp_path):
    units = [_unit(0, tmp_path), _unit(1, tmp_path, device_id=5)]
    with pytest.raises(ValueError, match="device_id"):
        robodojo_kit_driver.check_homogeneous(units)


def test_normalize_unit_defaults_and_validation(tmp_path):
    unit = robodojo_kit_driver.normalize_unit({"task_name": "t", "run_id": "r"}, 0)
    assert unit["num_envs"] == 1 and unit["host"] == "127.0.0.1" and unit["protocol"] == "ws"
    assert unit["layout_ids"] == [] and unit["policy_name"] == robodojo_kit_driver.DEFAULT_POLICY_NAME
    with pytest.raises(ValueError, match="task_name"):
        robodojo_kit_driver.normalize_unit({"run_id": "r"}, 0)
    with pytest.raises(ValueError, match="run_id"):
        robodojo_kit_driver.normalize_unit({"task_name": "t"}, 0)
    with pytest.raises(ValueError, match="num_envs"):
        robodojo_kit_driver.normalize_unit({"task_name": "t", "run_id": "r", "num_envs": 0}, 0)


def test_unit_eval_num_prefers_the_layout_count():
    assert robodojo_kit_driver.unit_eval_num({"layout_ids": [3, 1], "eval_num": 9}) == 2
    assert robodojo_kit_driver.unit_eval_num({"layout_ids": [], "eval_num": 9}) == 9
    assert robodojo_kit_driver.unit_eval_num({}) == 0


def test_unit_argv_mirrors_the_official_script(tmp_path):
    unit = _unit(0, tmp_path)
    argv = robodojo_kit_driver.unit_argv("main.py", unit)
    assert "--headless" in argv and "--enable_cameras" in argv
    kit_args = argv[argv.index("--kit_args") + 1]
    for extension in robodojo_kit_driver.KIT_ENABLE_EXTS:
        assert f"--enable {extension}" in kit_args
    assert "--root_dir" not in argv  # the bash script consumes it, main.py never sees it
    assert argv[argv.index("--policy_server_url") + 1] == "ws://127.0.0.1:10000"


def _robodojo_config(**benchmark: Any) -> Dict[str, Any]:
    return {"benchmark": {"name": "robodojo", "task_episodes": {"a": 4, "b": 3}, "episodes_per_chunk": 1, **benchmark}}


def test_kit_group_units_defaults_to_one_and_rejects_zero():
    assert kit_group_units({}) == 1
    assert kit_group_units({"benchmark": {"kit_group_units": 3}}) == 3
    with pytest.raises(ValueError, match=">= 1"):
        kit_group_units({"benchmark": {"kit_group_units": 0}})
    with pytest.raises(ValueError, match="integer"):
        kit_group_units({"benchmark": {"kit_group_units": "lots"}})


def test_plan_shards_is_unchanged_without_resident_kit():
    """The default (1) must return exactly what the RoboDojo planner returns."""
    config = _robodojo_config()
    assert planning.plan_shards(config, 4) == plan_robodojo(config, 4)


def test_resident_plan_keeps_original_units_across_tasks():
    config = _robodojo_config(kit_group_units=2)
    assert planning.plan_shards(config, 4) == plan_robodojo(config, 4) == plan_robodojo(_robodojo_config(), 4)


def test_resident_kit_setting_does_not_change_libero_plan():
    config = {"benchmark": {"name": "libero", "suites": ["a"], "task_ids": [0], "episodes_per_task": 4,
                            "episodes_per_chunk": 1, "kit_group_units": 4}}
    assert planning.plan_shards(config, 4) == planning.plan_libero(config, 4)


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


def test_kit_num_envs_reads_the_sim_config_and_caps_by_episodes(tmp_path):
    _fake_checkout(tmp_path)
    args = _runner_args(tmp_path)
    assert robodojo_runner.kit_num_envs(args) == 10          # the sim config's count
    args.eval_num = 3
    assert robodojo_runner.kit_num_envs(args) == 3           # never more envs than episodes
    args.num_envs = 2
    assert robodojo_runner.kit_num_envs(args) == 2           # an explicit count wins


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
    argv = robodojo_kit_driver.unit_argv("main.py", _unit(0, pathlib.Path("/tmp")))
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


def test_resident_unit_payload_preserves_unit_identity_and_args(tmp_path):
    _fake_checkout(tmp_path)
    output_dir = tmp_path / "stable_unit"
    args = _runner_args(
        tmp_path, output_dir=str(output_dir), kit_unit_output_dir=str(output_dir),
        run_id="stable_run", task_name="a", layout_ids=[4, 5], layout_fallback_ids=[6],
        eval_num=2, eval_batch=True, policy_server_port=10000,
    )
    entry = robodojo_runner._kit_queue_entry(args, 0)
    assert entry["run_id"] == "stable_run" and entry["output_dir"] == str(output_dir)
    assert entry["task_name"] == "a" and entry["layout_ids"] == [4, 5]
    assert entry["fallback_layout_ids"] == [6]
    assert entry["layout_plan"] == str(robodojo_runner._layout_plan_path(args))
    assert entry["port"] == 10000 and entry["policy_server_url"] == "ws://127.0.0.1:10000"
    assert entry["env_cfg_type"] == "arx_x5" and entry["num_envs"] == 2  # capped by eval_num
    assert entry["policy_name"] == robodojo_runner.BATCH_PLUGIN_NAME
