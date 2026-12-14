# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the RoboDojo sim-patch framework and the joint-state patch.

The patches run inside RoboDojo's Isaac Sim process, which is not available here, so the
targets are stand-ins with the same shape: what is tested is the mechanism (deferred
application, fingerprint gate, chaining) and that the replacements return what the official
implementations return.
"""

from __future__ import annotations

import importlib
import pathlib
import sys
import textwrap

import numpy as np
import pytest

from loongforge.evaluation.embodied.orchestrator.runners import robodojo_runner
from loongforge.evaluation.embodied.orchestrator.runners.robodojo import sim_patches

_PATCH_DIR = pathlib.Path(sim_patches.__file__).resolve().parent
_SOURCE_ROOT = _PATCH_DIR.parents[6]


def _write_module(tmp_path: pathlib.Path, name: str, body: str) -> None:
    (tmp_path / f"{name}.py").write_text(textwrap.dedent(body), encoding="utf-8")


@pytest.fixture(autouse=True)
def _clean_registry():
    """Keep each test's pending patches and meta_path entries to itself."""
    pending = dict(sim_patches._PENDING)
    applied = list(sim_patches._APPLIED)
    meta = list(sys.meta_path)
    yield
    sim_patches._PENDING.clear()
    sim_patches._PENDING.update(pending)
    sim_patches._APPLIED[:] = applied
    sys.meta_path[:] = meta


def test_patch_applies_when_its_target_module_is_imported(tmp_path, monkeypatch):
    _write_module(tmp_path, "fake_rd_env", '''
        def value():
            return "original"
    ''')
    monkeypatch.syspath_prepend(str(tmp_path))
    marks = []

    def apply(module):
        marks.append(module.__name__)
        module.value = lambda: "patched"

    sim_patches.register("fake", "fake_rd_env", apply, {})
    sim_patches.install(["fake"])
    assert marks == []  # nothing imported yet, so nothing patched yet
    module = importlib.import_module("fake_rd_env")
    try:
        assert marks == ["fake_rd_env"] and module.value() == "patched"
    finally:
        del sys.modules["fake_rd_env"]


def test_patch_refuses_a_target_whose_source_changed(tmp_path, monkeypatch):
    _write_module(tmp_path, "fake_rd_moved", '''
        class Thing:
            def method(self):
                return 1
    ''')
    monkeypatch.syspath_prepend(str(tmp_path))
    sim_patches.register("stale", "fake_rd_moved", lambda module: None, {"Thing.method": "0" * 16})
    sim_patches.install(["stale"])
    with pytest.raises(RuntimeError, match="fingerprint"):
        importlib.import_module("fake_rd_moved")
    sys.modules.pop("fake_rd_moved", None)


def test_unknown_patch_name_is_an_error():
    with pytest.raises(RuntimeError, match="unknown sim patches"):
        sim_patches.install(["no_such_patch"])


def test_patch_applies_when_a_trigger_import_finds_its_target_already_loaded(tmp_path, monkeypatch):
    """Kit imports extension modules with its own loader, so the finder never sees them.

    A patch whose target is an ``isaaclab.*`` module can therefore sit unapplied. A trigger
    module (one RoboDojo imports normally) sweeps the targets that are already in
    ``sys.modules``.
    """
    import types

    _write_module(tmp_path, "fake_rd_trigger", "value = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sim_patches, "SWEEP_TRIGGERS", ("fake_rd_trigger",))
    marks = []
    sim_patches.register("late", "fake_ext_mod", lambda module: marks.append(module.__name__), {})
    sim_patches.install(["late"])
    assert marks == []

    sys.modules["fake_ext_mod"] = types.ModuleType("fake_ext_mod")  # as Kit's loader would
    try:
        importlib.import_module("fake_rd_trigger")
        assert marks == ["fake_ext_mod"]
    finally:
        del sys.modules["fake_ext_mod"]
        sys.modules.pop("fake_rd_trigger", None)


def test_a_target_that_cannot_be_wrapped_stops_the_import(monkeypatch):
    monkeypatch.setattr(sim_patches, "SWEEP_TRIGGERS", ())
    sim_patches.register("nowhere", "fake_rd_absent", lambda module: None, {})
    sim_patches.install(["nowhere"])
    with pytest.raises(RuntimeError, match="no loader to wrap"):
        importlib.import_module("fake_rd_absent")


def test_unapplied_patches_are_reported_on_stderr_of_a_sim_process(capsys, monkeypatch):
    """Stdout is off limits: the official eval_policy.sh captures a helper's stdout.

    ``sim_cfg_name="$(python3 -c ...)"`` picked up an "armed" line on 11-27 and the client died
    with "Sim config file not found". The exit report also stays quiet in those helpers, which
    arm the patches through the inherited env var but start no Isaac at all.
    """
    import types

    sim_patches.register("quiet", "fake_rd_never", lambda module: None, {})
    sim_patches.install(["quiet"])
    assert capsys.readouterr().out == ""  # the armed line went to stderr

    sim_patches._report_unapplied()
    assert capsys.readouterr().err == ""  # no Isaac here: nothing to report
    monkeypatch.setitem(sys.modules, "isaacsim", types.ModuleType("isaacsim"))
    sim_patches._report_unapplied()
    captured = capsys.readouterr()
    assert "never applied" in captured.err and captured.out == ""


def test_bootstrap_is_a_noop_without_the_env_var(monkeypatch):
    monkeypatch.delenv(sim_patches.ENV_VAR, raising=False)
    monkeypatch.syspath_prepend(str(_PATCH_DIR / "bootstrap"))
    sys.modules.pop("sitecustomize", None)
    importlib.import_module("sitecustomize")  # must not raise and must arm nothing
    sys.modules.pop("sitecustomize", None)
    assert not sim_patches._PENDING


def test_bootstrap_exits_when_a_patch_cannot_be_armed(tmp_path):
    """``site`` swallows exceptions from sitecustomize, so the bootstrap has to exit itself."""
    import subprocess

    script = tmp_path / "probe.py"
    script.write_text("print('reached main')\n", encoding="utf-8")
    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": f"{_PATCH_DIR / 'bootstrap'}:{_SOURCE_ROOT}",
        "PYTHONDONTWRITEBYTECODE": "1",
        sim_patches.ENV_VAR: "no_such_patch",
    }
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env)
    assert done.returncode == 3, done.stdout + done.stderr
    assert "reached main" not in done.stdout
    assert "could not arm" in done.stderr


def test_bootstrap_leaves_stdout_clean_for_the_official_helpers(tmp_path):
    """``eval_policy.sh`` builds a path from ``$(python3 -c ...)`` with the env var inherited."""
    import subprocess

    script = tmp_path / "helper.py"
    script.write_text("print('sim_config')\n", encoding="utf-8")
    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": f"{_PATCH_DIR / 'bootstrap'}:{_SOURCE_ROOT}",
        "PYTHONDONTWRITEBYTECODE": "1",
        sim_patches.ENV_VAR: "joint_state_nocopy",
    }
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout == "sim_config\n"
    assert "armed joint_state_nocopy" in done.stderr


def test_bootstrap_refuses_a_different_loongforge_tree(tmp_path):
    import shutil
    import subprocess

    shutil.copyfile(_PATCH_DIR / "bootstrap" / "sitecustomize.py", tmp_path / "sitecustomize.py")
    done = subprocess.run(
        [sys.executable, "-c", "print('reached main')"], capture_output=True, text=True,
        env={"PYTHONPATH": f"{tmp_path}:{_SOURCE_ROOT}", "PYTHONDONTWRITEBYTECODE": "1",
             sim_patches.ENV_VAR: "joint_state_nocopy"},
    )
    assert done.returncode == 3 and "reached main" not in done.stdout
    assert "resolve to different trees" in done.stderr


def test_official_seed_manager_takes_primary_first_and_claims_shared_spares_once(tmp_path):
    import json
    import os
    import subprocess

    from loongforge.evaluation.embodied.orchestrator.runners.robodojo import layout_refill

    root = os.environ.get("ROBODOJO_ROOT")
    if not root or not (pathlib.Path(root) / "env/seed_manager/seed_manager.py").is_file():
        pytest.skip("ROBODOJO_ROOT is required for the official seed-manager contract")
    directory = tmp_path / "Eval_Layout/RoboDojo/arx_x5/0"
    directory.mkdir(parents=True)
    for i in range(8):  # Official IDs are ordinal even though suffixes are sparse.
        (directory / f"foo_{i * 2 + 10}.json").write_text("{}")
    assert layout_refill.available_layouts(directory, "foo") == list(range(8))
    program = """
import json, os, sys
from env.seed_manager import seed_manager as official
official.ASSETS_PATH = sys.argv[1]
manager = official.SeedManager({'task_name':'foo','config_name':'arx_x5','num_envs':2,'seed':0})
manager.init_eval(completed_layout_ids=json.loads(sys.argv[2]))
if sys.argv[2] == '[]':
    print('primary', json.dumps(manager.get_seeds(max_count=2)))
print('spare', json.dumps(manager.get_seeds(max_count=1)))
"""

    def run(owner, primary, completed=()):
        plan = tmp_path / f"{owner}.json"
        plan.write_text(json.dumps({"run_id": owner, "task_name": "foo", "env_cfg_type": "arx_x5",
                                    "seed": 0, "layout_ids": primary, "fallback_layout_ids": [0, 1],
                                    "pool": str(tmp_path / "claims.json")}))
        env = dict(os.environ, PYTHONPATH=f"{_PATCH_DIR / 'bootstrap'}:{_SOURCE_ROOT}:{root}",
                   PYTHONDONTWRITEBYTECODE="1", ROBODOJO_RUN_ID=owner)
        env.pop(sim_patches.ENV_VAR, None)
        env[layout_refill.PLAN_ENV] = str(plan)
        return subprocess.Popen([sys.executable, "-c", program, str(tmp_path), json.dumps(list(completed))],
                                cwd=tmp_path, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    a = run("a", [4, 7])
    b = run("b", [3, 5])
    selected = {}
    for owner, primary, proc in (("a", [4, 7], a), ("b", [3, 5], b)):
        out, err = proc.communicate(timeout=10)
        assert proc.returncode == 0, out + err
        assert "applied layout_refill" in err
        assert f"primary {primary}" in out
        selected[owner] = json.loads(out.split("spare ")[-1])[0]
    assert set(selected.values()) == {0, 1}
    c = run("a", [4, 7], (4, 7, selected["a"]))
    out, err = c.communicate(timeout=10)
    assert c.returncode == 0 and "spare null" in out, out + err


def test_runner_passes_the_patch_names_and_bootstrap_path(tmp_path):
    args = robodojo_runner.build_argparser().parse_args([])
    args.robodojo_root, args.loongforge_root = str(tmp_path), str(tmp_path)
    args.robodojo_python, args.run_id, args.eval_num = sys.executable, "rid", 1
    env = robodojo_runner.sim_client_env(args)
    assert env[robodojo_runner.SIM_PATCHES_ENV] == ",".join(robodojo_runner.DEFAULT_SIM_PATCHES)
    assert env["PYTHONPATH"].split(":")[0] == str(_PATCH_DIR / "bootstrap")
    assert (pathlib.Path(env["PYTHONPATH"].split(":")[0]) / "sitecustomize.py").is_file()
    args.sim_patches = ["joint_state_nocopy"]
    env = robodojo_runner.sim_client_env(args)
    assert env[robodojo_runner.SIM_PATCHES_ENV] == "joint_state_nocopy"
    args.sim_patches = []
    assert robodojo_runner.SIM_PATCHES_ENV not in robodojo_runner.sim_client_env(args)


def test_refill_bootstrap_is_independent_of_optional_patches(tmp_path):
    from loongforge.evaluation.embodied.orchestrator.runners.robodojo.layout_refill import PLAN_ENV

    args = robodojo_runner.build_argparser().parse_args([])
    args.robodojo_root = args.loongforge_root = str(tmp_path)
    args.run_id, args.layout_fallback_ids, args.sim_patches = "rid", [7], []
    extra_path = str(tmp_path / "custom")
    args.sim_env = {"PYTHONPATH": extra_path, PLAN_ENV: "stale", robodojo_runner.SIM_PATCHES_ENV: "unpaced_render"}
    env = robodojo_runner.sim_client_env(args)
    assert env[PLAN_ENV] == str(robodojo_runner._layout_plan_path(args))
    search_path = env["PYTHONPATH"].split(":")
    assert search_path[0] == str(_PATCH_DIR / "bootstrap")
    assert str(tmp_path) in search_path and search_path[-1] == extra_path
    assert robodojo_runner.SIM_PATCHES_ENV not in env


def test_fingerprint_can_be_computed_from_the_file_text(tmp_path, monkeypatch):
    """A recorded hash is taken from source that cannot be imported here (it needs Isaac Sim).

    The gate hashes the imported object, so both ways have to agree: same dedented source,
    decorators excluded, docstring included.
    """
    _write_module(tmp_path, "fake_rd_fp", '''
        class Thing:
            def method(self, value):
                """Doc."""
                return value + 1
    ''')
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module("fake_rd_fp")
    try:
        from_import = sim_patches.fingerprint(module.Thing.method)
    finally:
        del sys.modules["fake_rd_fp"]

    import ast
    import hashlib

    source = (tmp_path / "fake_rd_fp.py").read_text(encoding="utf-8")
    node = next(
        child
        for cls in ast.parse(source).body
        for child in getattr(cls, "body", [])
        if getattr(child, "name", None) == "method"
    )
    lines = source.splitlines(keepends=True)[node.lineno - 1 : node.end_lineno]
    from_text = hashlib.sha256(textwrap.dedent("".join(lines)).encode("utf-8")).hexdigest()[:16]
    assert from_text == from_import


def test_runner_passes_the_patch_list_to_the_sim_env(tmp_path):
    args = robodojo_runner.build_argparser().parse_args([])
    args.robodojo_root = args.loongforge_root = str(tmp_path)
    args.robodojo_python, args.run_id, args.eval_num = sys.executable, "rid", 1
    args.sim_patches = ["joint_state_nocopy"]
    env = robodojo_runner.sim_client_env(args)
    assert env[robodojo_runner.SIM_PATCHES_ENV] == "joint_state_nocopy"
    assert env["PYTHONPATH"].startswith(str(robodojo_runner._SIM_PATCH_BOOTSTRAP))


class _Robot:
    """Stand-in for a RoboDojo arm: the joint indices its state slices come from."""

    def __init__(self, arm, gripper):
        self.robot_type = "arm"
        self.arm_joint_indices = arm
        self.gripper_joint_indices = gripper


class _FakeRobotManager:
    """RoboDojo's ``RobotManager`` readers, verbatim, over a fake joint-state tensor."""

    def __init__(self, joint_pos, robots):
        import types

        self.num_envs = joint_pos.shape[0]
        self.robot_list = list(robots)
        self.robot_key = [types.SimpleNamespace(data=types.SimpleNamespace(joint_pos=joint_pos))] * len(robots)
        self.calls = []

    def get_joint(self, robot, env_idx_list=None):
        from copy import deepcopy

        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))
        results = {}
        key = self.robot_key[self.robot_list.index(robot)]
        arm_indices = robot.arm_joint_indices
        joint_state = key.data.joint_pos.clone()
        for env_idx in range(self.num_envs):
            if env_idx in env_idx_list:
                joints = deepcopy(joint_state[env_idx][arm_indices])
                results[env_idx] = np.array(joints.cpu())
            else:
                results[env_idx] = None
        return results

    def get_end_effector_real_val(self, robot, env_idx_list=None):
        from copy import deepcopy

        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))
        results = {}
        key = self.robot_key[self.robot_list.index(robot)]
        gripper_indices = robot.gripper_joint_indices
        joint_state = key.data.joint_pos.clone()
        for env_idx in range(self.num_envs):
            if env_idx in env_idx_list:
                joints = deepcopy(joint_state[env_idx][gripper_indices])
                results[env_idx] = np.array(joints.cpu())
            else:
                results[env_idx] = None
        return results

    def control_robot(self, meta_control_list=None):
        """The official shape: every robot asks every env's MetaControl again."""
        out = []
        for _robot in self.robot_list:
            for env_idx, meta_control in enumerate(meta_control_list or []):
                out.append(meta_control.get_action(self, env_idx=env_idx))
        return out


class _MetaControl:
    """Counts how often its expansion runs; the value depends only on the joint state."""

    def __init__(self):
        self.calls = 0

    def get_action(self, robot_manager, env_idx):
        self.calls += 1
        return {"env": env_idx, "gripper": robot_manager.get_end_effector_real_val(
            robot_manager.robot_list[0], env_idx_list=[env_idx])[env_idx]}


def _fake_module(joint_pos, robots):
    import types

    module = types.ModuleType("env.robot_manager.robot_manager")
    module.RobotManager = type("RobotManager", (_FakeRobotManager,), {})
    return module


def test_joint_state_nocopy_returns_the_same_values_and_expands_once(monkeypatch):
    import torch

    from loongforge.evaluation.embodied.orchestrator.runners.robodojo.sim_patches import joint_state_nocopy

    torch.manual_seed(0)
    joint_pos = torch.rand(3, 14)
    robots = [_Robot([0, 1, 2, 3, 4, 5], [6]), _Robot([7, 8, 9, 10, 11, 12], [13])]
    before = _FakeRobotManager(joint_pos, robots)
    expected_arm = before.get_joint(robots[1], env_idx_list=[0, 2])
    expected_grip = before.get_end_effector_real_val(robots[0])

    module = _fake_module(joint_pos, robots)
    joint_state_nocopy.apply(module)
    after = module.RobotManager(joint_pos, robots)
    got_arm = after.get_joint(robots[1], env_idx_list=[0, 2])
    got_grip = after.get_end_effector_real_val(robots[0])
    assert sorted(got_arm) == sorted(expected_arm) and sorted(got_grip) == sorted(expected_grip)
    for env_idx, value in expected_arm.items():
        assert (value is None and got_arm[env_idx] is None) or np.array_equal(value, got_arm[env_idx])
    for env_idx, value in expected_grip.items():
        assert np.array_equal(value, got_grip[env_idx])

    # The expansion runs once per env for the whole call instead of once per robot per env,
    # and the values the official loop sees are unchanged.
    plain = _FakeRobotManager(joint_pos, robots)
    plain_controls = [_MetaControl() for _ in range(3)]
    plain_out = plain.control_robot(meta_control_list=plain_controls)
    patched_controls = [_MetaControl() for _ in range(3)]
    patched_out = after.control_robot(meta_control_list=patched_controls)
    assert [call.calls for call in plain_controls] == [2, 2, 2]
    assert [call.calls for call in patched_controls] == [1, 1, 1]
    assert [item["env"] for item in patched_out] == [item["env"] for item in plain_out]
    assert all(np.array_equal(a["gripper"], b["gripper"]) for a, b in zip(patched_out, plain_out))
    # The wrapper leaves the objects as it found them.
    assert all("get_action" not in control.__dict__ for control in patched_controls)


def test_usd_ui_listeners_off_revokes_live_listeners_and_silences_new_ones(monkeypatch, capsys):
    """Listeners registered before the patch hold the old bound method, so they are revoked;
    ones registered afterwards bind the no-op. Fingerprints guard the two Kit callbacks."""
    import types

    from loongforge.evaluation.embodied.orchestrator.runners.robodojo.sim_patches import usd_ui_listeners

    class _Listener:
        def __init__(self, callback):
            self.callback, self.revoked = callback, False

        def Revoke(self):
            self.revoked = True

    calls = []

    class PrimCaching:
        def __init__(self):
            self._notice_listener = _Listener(self._on_usd_changed)

        def _on_usd_changed(self, notice, stage):
            calls.append("prim_caching")

        def _on_stage_opened(self, *args, **kwargs):
            self._notice_listener = _Listener(self._on_usd_changed)

    class StageModel:
        def __init__(self):
            self.__stage_listener = _Listener(self._on_objects_changed)

        def _on_objects_changed(self, notice, stage):
            calls.append("stage_model")

    utils = types.ModuleType(usd_ui_listeners.PRIM_CACHING_MODULE)
    utils.PrimCaching = PrimCaching
    stage_model = types.ModuleType(usd_ui_listeners.STAGE_MODEL_MODULE)
    stage_model.StageModel = StageModel
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    monkeypatch.setitem(sys.modules, stage_model.__name__, stage_model)
    monkeypatch.setattr(sim_patches, "fingerprint", lambda obj: {
        "_on_usd_changed": "30b9af81a80be55f",
        "_on_stage_opened": "6b9e2031c49f3b08",
        "_on_objects_changed": "cc19fe64488ef5a9",
    }[obj.__name__])
    cache, model = PrimCaching(), StageModel()
    old_cache_listener, old_model_listener = cache._notice_listener, model._StageModel__stage_listener

    usd_ui_listeners.apply(types.ModuleType(usd_ui_listeners.MODULE))
    assert old_cache_listener.revoked and cache._notice_listener is None
    assert old_model_listener.revoked and model._StageModel__stage_listener is None
    cache._on_stage_opened()  # a later stage open registers the silenced callback
    cache._notice_listener.callback(None, None)
    StageModel()._StageModel__stage_listener.callback(None, None)
    assert calls == []
    assert "revoked {'PrimCaching': 1, 'StageModel': 1}" in capsys.readouterr().err

    # A Kit whose callback source changed is refused, not silently patched.
    monkeypatch.setattr(sim_patches, "fingerprint", lambda obj: "0" * 16)
    with pytest.raises(RuntimeError, match="fingerprint"):
        usd_ui_listeners.apply(types.ModuleType(usd_ui_listeners.MODULE))


def test_usd_extra_listeners_off_revokes_ui_and_fastguards_watcher(monkeypatch):
    """usd_extra_listeners_off silences UI/scripting listeners and skips empty UsdWatcher copies."""
    import types
    from loongforge.evaluation.embodied.orchestrator.runners.robodojo.sim_patches import usd_extra_listeners as mod

    revoked = []

    class FakeListener:
        def __init__(self, tag):
            self.tag = tag

        def Revoke(self):
            revoked.append(self.tag)

    registered = []

    class FakeNotice:
        ObjectsChanged = object()

        @staticmethod
        def Register(evt, fn, stage):
            registered.append((evt, fn, stage))
            return FakeListener("rebound_watcher")

    fake_tf = types.SimpleNamespace(Notice=FakeNotice)
    fake_usd = types.SimpleNamespace(Notice=FakeNotice)

    class ScriptManager:
        def _on_usd_objects_changed(self, objects_changed, stage):
            raise AssertionError("should be silenced")

    class ViewportWidgetsManager:
        def _on_objects_changed(self, notice, stage):
            raise AssertionError("should be silenced")

    class _CameraList:
        def __on_usd_changed(self, notice, stage):
            raise AssertionError("should be silenced")

    class _USDWatch:
        def _on_usd_changed(self, notice, stage):
            raise AssertionError("should be silenced")

    class FakeDispatcher:
        def __init__(self, cbs):
            self._path_to_callbacks = cbs
            self.seen = []

        def on_changes(self, paths):
            self.seen.append(list(paths))

    class UsdWatcher:
        def _on_prim_change(self, notice, stage):
            raise AssertionError("should be replaced")

    sm = ScriptManager()
    sm._usd_listener = FakeListener("sm")
    vw = ViewportWidgetsManager()
    vw._stage_changed_subscription = FakeListener("vw")
    cl = _CameraList()
    cl._CameraList__listener = FakeListener("cl")
    uw_bar = _USDWatch()
    uw_bar._USDWatch__listener = FakeListener("uw_bar")

    watcher = UsdWatcher()
    watcher._stage = "fake_stage"
    watcher._objects_changed = FakeListener("watcher_old")
    watcher._resync_dispatcher = FakeDispatcher({})
    watcher._change_info_only_dispatcher = FakeDispatcher({})

    fake_mods = {
        mod.SCRIPT_MANAGER_MODULE: types.SimpleNamespace(ScriptManager=ScriptManager),
        mod.VIEWPORT_WIDGETS_MODULE: types.SimpleNamespace(ViewportWidgetsManager=ViewportWidgetsManager),
        mod.CAMERA_MENU_MODULE: types.SimpleNamespace(_CameraList=_CameraList),
        mod.MENUBAR_WATCH_MODULE: types.SimpleNamespace(_USDWatch=_USDWatch),
        mod.USD_WATCHER_MODULE: types.SimpleNamespace(UsdWatcher=UsdWatcher, Tf=fake_tf, Usd=fake_usd),
    }
    for name, m in fake_mods.items():
        monkeypatch.setitem(sys.modules, name, m)
    monkeypatch.setattr(mod, "check_fingerprints", lambda m, fps: None)

    mod.apply(None)

    assert set(revoked) == {"sm", "vw", "cl", "uw_bar", "watcher_old"}
    assert sm._usd_listener is None
    assert vw._stage_changed_subscription is None
    assert cl._CameraList__listener is None
    assert uw_bar._USDWatch__listener is None
    assert len(registered) == 1 and registered[0][2] == "fake_stage"

    # Silenced methods are no-ops
    sm._on_usd_objects_changed(None, None)
    vw._on_objects_changed(None, None)
    cl._CameraList__on_usd_changed(None, None)
    uw_bar._on_usd_changed(None, None)

    # UsdWatcher fast-path skips notice.Get*Paths() when no callbacks exist
    calls = []

    class ProbeNotice:
        def GetResyncedPaths(self):
            calls.append("resync")
            return ["/a"]

        def GetChangedInfoOnlyPaths(self):
            calls.append("info")
            return ["/b"]

    watcher._on_prim_change(ProbeNotice(), "fake_stage")
    assert calls == []

    # When a subscriber exists, UsdWatcher still dispatches faithfully
    watcher._change_info_only_dispatcher._path_to_callbacks["/b"] = {lambda p: None}
    watcher._on_prim_change(ProbeNotice(), "fake_stage")
    assert calls == ["info"]
    assert watcher._change_info_only_dispatcher.seen == [["/b"]]


def _install_fake_kit_modules(monkeypatch, settings_obj, loop_obj):
    import types

    fake_carb_settings = types.SimpleNamespace(get_settings=lambda: settings_obj)
    fake_carb = types.SimpleNamespace(settings=fake_carb_settings)
    fake_loop_mod = types.SimpleNamespace(acquire_loop_interface=lambda: loop_obj)
    fake_loop_pkg = types.SimpleNamespace(_loop=fake_loop_mod)
    fake_kit = types.SimpleNamespace(loop=fake_loop_pkg)
    fake_omni = types.SimpleNamespace(kit=fake_kit)
    for name, mod_obj in (
        ("carb", fake_carb),
        ("carb.settings", fake_carb_settings),
        ("omni", fake_omni),
        ("omni.kit", fake_kit),
        ("omni.kit.loop", fake_loop_pkg),
        ("omni.kit.loop._loop", fake_loop_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod_obj)


def test_unpaced_render_disables_and_restores_rate_limit(monkeypatch, capsys):
    import types
    from loongforge.evaluation.embodied.orchestrator.runners.robodojo.sim_patches import unpaced_render

    monkeypatch.setattr(unpaced_render, "_REPORTED", False)
    seen = {"rate_limit": True, "calls": [], "step_index": 7, "dt": 0.04}

    class FakeSettings:
        def get(self, key):
            assert key == unpaced_render._RATE_LIMIT_KEY
            return seen["rate_limit"]

        def set_bool(self, key, value):
            assert key == unpaced_render._RATE_LIMIT_KEY
            seen["rate_limit"] = value

    class FakeLoop:
        def get_manual_mode(self):
            return True

        def get_manual_step_size(self):
            return seen["dt"]

    class FakeInnerSim:
        def __init__(self, fail=False):
            self.fail = fail
            self.current_time_step_index = seen["step_index"]

        def get_rendering_dt(self):
            return seen["dt"]

        def render(self):
            seen["calls"].append(seen["rate_limit"])
            if self.fail:
                raise RuntimeError("boom")

    class FakeBaseEnv:
        def __init__(self, inner=None):
            self.sim = types.SimpleNamespace(sim=inner) if inner is not None else None

        def render(self):
            """
            Render the simulation. This will call the render function of the simulation backend.
            """
            if self.sim is not None:
                self.sim.sim.render()

    _install_fake_kit_modules(monkeypatch, FakeSettings(), FakeLoop())

    mod = types.SimpleNamespace(BaseEnv=FakeBaseEnv)
    sim_patches.check_fingerprints(mod, unpaced_render.FINGERPRINTS)
    unpaced_render.apply(mod)

    FakeBaseEnv(None).render()
    env = FakeBaseEnv(FakeInnerSim())
    env.render()
    env.render()
    assert seen["calls"] == [False, False]
    assert seen["rate_limit"] is True

    # Restores rate_limit even if sim.render() raises
    with pytest.raises(RuntimeError, match="boom"):
        FakeBaseEnv(FakeInnerSim(fail=True)).render()
    assert seen["rate_limit"] is True

    err = capsys.readouterr().err
    assert err.count("unpaced_render active") == 1


def test_unpaced_render_rejects_non_manual_mode(monkeypatch):
    from loongforge.evaluation.embodied.orchestrator.runners.robodojo.sim_patches import unpaced_render

    state = {"manual": False, "step": 0.04, "rate_limit": True}

    class FakeSettings:
        def get(self, key):
            return state["rate_limit"]

        def set_bool(self, key, value):
            state["rate_limit"] = value

    class FakeLoop:
        def get_manual_mode(self):
            return state["manual"]

        def get_manual_step_size(self):
            return state["step"]

    class FakeInnerSim:
        current_time_step_index = 1

        def get_rendering_dt(self):
            return 0.04

        def render(self):
            pass

    _install_fake_kit_modules(monkeypatch, FakeSettings(), FakeLoop())

    with pytest.raises(RuntimeError, match="manual loop mode"):
        unpaced_render._render_unpaced(FakeInnerSim())

    state["manual"] = True
    state["step"] = 0.05
    with pytest.raises(RuntimeError, match="manual loop mode"):
        unpaced_render._render_unpaced(FakeInnerSim())
