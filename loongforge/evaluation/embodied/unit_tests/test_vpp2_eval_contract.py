# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VPP2 LIBERO contract tests: numpy/PyYAML + unittest, no weights or simulator.

Run directly with Python 3 or collect with pytest. Missing VPP2 factory/payload
implementation is explicitly skipped, never silently registered as fake VPP2.
Real typed merge/factory tests require Torch/OmegaConf and the full LF runtime.
They are explicitly skipped on the dependency-light dev host; no schema stubs.
Transport-only imports can be mocked; planner/adapter/decoder/runner remain real.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import fields
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXAMPLE = ROOT / "examples/vpp2/eval"
CONFIGS = EXAMPLE / "configs/libero"

from loongforge.evaluation.embodied.adapters.libero import LiberoAdapter
from loongforge.evaluation.embodied.action_decoders import build_action_decoder
from loongforge.evaluation.embodied.orchestrator.config import (
    apply_config, build_rpc_payload, load_config, resolve_action_decoder_key,
)
from loongforge.evaluation.embodied.orchestrator import planning
from loongforge.evaluation.embodied.orchestrator.runners._common import (
    ChunkConsumer, EpisodePolicyStepper,
)
from loongforge.evaluation.embodied.payload_builders.base import PayloadBuilder
from loongforge.evaluation.embodied.servers.loongforge_policy import GenericPredictActionPolicy


def config(parallel=True):
    name = "libero_standard_parallel.yaml" if parallel else "libero_standard.yaml"
    return load_config(str(CONFIGS / name))


def launcher_namespace():
    """Execute the actual launcher's Python definitions, not a test reimplementation."""
    text = (EXAMPLE / "run_libero_eval_parallel.sh").read_text()
    code = text.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    namespace = {"__name__": "_vpp2_launcher_contract"}
    exec(compile(code, str(EXAMPLE / "run_libero_eval_parallel.sh"), "exec"), namespace)
    return namespace


class StubPayload(PayloadBuilder):
    """Transport stand-in only; real VPP2 payload registration is tested separately."""

    action_encoding: str = "axis_angle"
    action_dim: int = 7
    action_horizon: int = 32
    disable_action_cache: bool = False

    def build(self, canonical, ctx):
        return {"images": [canonical["images"]["primary"], canonical["images"]["wrist"]],
                "instructions": [canonical["instruction"]],
                "state": canonical["state_raw"]}


class FakeReturnedChunkModel:
    """Stand-in for the wrapper's already postprocessed/truncated (10,7) output."""

    def __init__(self):
        self.calls = 0

    def predict_action(self, images, instructions, state=None, dataset_stats=None):
        self.calls += 1
        actions = np.zeros((10, 7), dtype=np.float32)
        actions[:, 0] = 100 * self.calls + np.arange(10)
        actions[:, 6] = np.where(np.arange(10) % 2, 1, -1)
        return actions


class ConfigContractTests(unittest.TestCase):
    def setUp(self):
        self.env_patch = patch.dict(os.environ, {"LOONGFORGE_COORD_PORT_BASE": "63400"})
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.launch = launcher_namespace()

    def test_serial_and_parallel_share_the_exact_protocol(self):
        serial, parallel = config(False), config(True)
        for key in ("benchmark", "model", "env", "timeouts", "servers"):
            self.assertEqual(serial[key], parallel[key])
        self.assertEqual(serial["pools"]["cpu_sim"]["n_sims_per_server"], 1)
        self.assertEqual(parallel["pools"]["cpu_sim"]["n_sims_per_server"], 2)
        for cfg in (serial, parallel):
            self.assertEqual(len(self.launch["validate_contract"](cfg)), 40)
            self.assertTrue(cfg["server"]["ckpt_path"].endswith("action_step030000.pt"))
            self.assertTrue(cfg["model"]["video_checkpoint_path"].endswith("video_step010000.pt"))
            # Placeholder roots only: configs must not commit machine-specific paths.
            weight_root = "/absolute/path/to/vpp2_lf_eval/weights/official_vpp2_libero"
            for key in ("video_checkpoint_path", "model_id", "dataset_statistics_path", "tokenizer_model_id"):
                self.assertTrue(cfg["model"][key].startswith(weight_root),
                                f"{key} must live under the placeholder weight root")
            n = cfg["pools"]["cpu_sim"]["n_sims_per_server"]
            self.assertIn(f"n{n}", cfg["run"]["output_dir"])
            self.assertTrue(cfg["run"]["output_dir"].startswith("/absolute/path/to/"))
            self.assertEqual(cfg["server"]["log"], cfg["run"]["output_dir"] + "/policy_server.log")
            self.assertEqual(cfg["server"]["loongforge_root"],
                             "/absolute/path/to/vpp2_lf_eval/code/LoongForge")
            self.assertEqual(cfg["env"]["eval_root"],
                             cfg["server"]["loongforge_root"] + "/loongforge/evaluation/embodied")

    def test_yaml_infer_keys_are_all_declared_in_actual_source_not_aliases(self):
        # Source-level declaration/default check only: not an OmegaConf merge.
        path = ROOT / "loongforge/models/embodied/vpp2/modeling_vpp2_infer.py"
        tree = ast.parse(path.read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                   and node.name == "VPP2InferConfig")
        declared = {node.target.id for node in cls.body if isinstance(node, ast.AnnAssign)}
        post = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                    and node.name == "__post_init__")
        expected_node = next(node for node in post.body if isinstance(node, ast.Assign)
                             and any(isinstance(t, ast.Name) and t.id == "expected" for t in node.targets))
        expected = ast.literal_eval(expected_node.value)
        for cfg in (config(False), config(True)):
            typed = {k: v for k, v in cfg["model"].items() if k not in {"backend", "name"}}
            self.assertFalse(set(typed) - declared, "infer parameters must not be silently filtered")
            for key, value in expected.items():
                # Architecture defaults are not present as YAML knobs.
                if key in typed:
                    self.assertEqual(typed[key], value, f"declared protocol invariant {key}")
            for old in ("wan_model_dir", "dataset_stats_path", "replan_steps", "video_seed_offset",
                        "ckpt_path", "camera_preprocess_mode", "binarize_gripper", "action_encoding"):
                self.assertNotIn(old, cfg["model"])

    def test_strict_invariants_reject_protocol_drift(self):
        mutations = [
            ("benchmark", "env_seed_mode", "per_episode"),
            ("benchmark", "episode_offset", 1),
            ("benchmark", "episodes_per_chunk", 1),
            ("benchmark", "episodes_per_task", 10),
            ("benchmark", "scene_snapshot_dir", "/tmp/snapshots"),
            ("benchmark", "num_steps_wait", 10),
            ("benchmark", "render_resolution", 224),
            ("benchmark", "continuous_gripper", False),
            ("benchmark", "prefer_controller_ee", True),
            ("benchmark", "controller_force_update", True),
            ("benchmark", "return_action_chunk", False),
            ("benchmark", "skip_intra_chunk_obs", False),
            ("benchmark", "plan_order", "lpt"),
            ("benchmark", "sim_cpu_threads", 8),
            ("model", "action_horizon", 10),
            ("model", "sigma_shift", 1.0),
            ("model", "seed", 7),
            ("model", "dtype", "float32"),
            ("model", "num_inference_steps", 50),
            ("model", "chunk_execute_steps", 32),
            ("model", "video_seed", 42),
            ("model", "num_video_frames", 9),
            ("model", "tokenizer_max_len", 512),
            ("model", "load_text_encoder", False),
            ("model", "skip_dit_load_from_pretrain", False),
            ("model", "replan_steps", 10),
            ("server", "chunk_execute_steps", 32),
            ("server", "batching", {"enabled": True}),
            ("run", "resume", True),
            ("run", "restart", True),
            ("run", "max_retries", 2),
            ("run", "save_replay", True),
        ]
        for section, key, value in mutations:
            with self.subTest(field=f"{section}.{key}"):
                cfg = config()
                cfg[section][key] = value
                with self.assertRaises(SystemExit):
                    self.launch["validate_contract"](cfg)

    def test_real_mapping_reads_chunk_steps_from_server_not_model_or_benchmark(self):
        cfg = config()
        cfg["benchmark"]["chunk_execute_steps"] = 99
        cfg["model"]["chunk_execute_steps"] = 32
        args = apply_config(SimpleNamespace(), cfg)
        self.assertEqual(args.chunk_execute_steps, 10)
        self.assertTrue(args.return_action_chunk)
        self.assertTrue(args.skip_intra_chunk_obs)
        self.assertFalse(args.prefer_controller_ee)
        self.assertEqual(args.render_resolution, 256)
        self.assertEqual(args.seed, 42)
        # This field has no shared LIBERO mapping; the shell enforces real limits.
        self.assertFalse(hasattr(args, "sim_cpu_threads"))

    def test_parallel_plan_has_40_independent_full_tasks_at_any_concurrency(self):
        expected = {(s, t) for s in config()["benchmark"]["suites"] for t in range(10)}
        for workers in (1, 2, 16, 128):
            with self.subTest(workers=workers):
                plan = planning.plan_shards(config(), workers)
                self.assertEqual(len(plan), 40)
                self.assertEqual(sum(u["expected"] for u in plan), 2000)
                cells = set()
                for unit in plan:
                    b = unit["overrides"]["benchmark"]
                    cells.add((b["suite"], b["task_ids"][0]))
                    self.assertEqual(b["episode_offset"], 0)
                    self.assertEqual(b["episodes_per_task"], 50)
                    self.assertEqual(list(range(b["episode_offset"], b["episode_offset"] + unit["expected"])),
                                     list(range(50)))
                    self.assertEqual(b["max_steps"], 700 if b["suite"] == "libero_10" else 400)
                self.assertEqual(cells, expected)
                self.assertEqual([u["overrides"]["benchmark"]["suite"] for u in plan],
                                 [s for s in config()["benchmark"]["suites"] for _ in range(10)])
        # Backstop rejects episode-offset resume even if a future planner allows it.
        bad = planning.plan_shards(config(), 2)
        bad[0]["overrides"]["benchmark"]["episode_offset"] = 1
        with self.assertRaises(ValueError):
            planning._assert_per_task_not_split(config(), bad)

    def test_matches_official_original2000_protocol_without_importing_simulator(self):
        path = ROOT.parent / "video-prediction-policy-2/src/vpp2/libero/protocols.py"
        if not path.is_file():
            self.skipTest("official reference checkout not available")
        spec = importlib.util.spec_from_file_location("_vpp2_official_protocols", path)
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        p = official.PROTOCOLS["standard"]
        self.assertEqual((p["name"], p["trials"], p["seed"], p["settle"], p["init_start"]),
                         ("original2000", 50, 42, 30, 0))
        self.assertEqual((p["reset"], p["seed_mode"]), ("task_init_state", "sequential"))
        plan = planning.plan_shards(config(), 2)
        self.assertEqual([(None, u["overrides"]["benchmark"]["suite"],
                           u["overrides"]["benchmark"]["task_ids"][0]) for u in plan],
                         official.cells("standard"))

    def test_result_gate_never_labels_repair_or_infra_failure_strict(self):
        good = {"validation": {"ok": True, "infra_failed": 0}, "failed_units": [],
                "servers_given_up": [], "server_restarts": 0, "repair_rounds": 0,
                "n_units_launched": 40, "summary": {"n_episodes": 2000}}
        self.launch["validate_result"](good)
        for key, value in (("repair_rounds", 1), ("n_units_launched", 41),
                           ("server_restarts", 1), ("failed_units", [0]),
                           ("validation", {"ok": True, "infra_failed": 1}),
                           ("validation", {"ok": False}),
                           ("summary", {"n_episodes": 1999})):
            with self.subTest(key=key):
                bad = copy.deepcopy(good)
                bad[key] = value
                with self.assertRaises(SystemExit):
                    self.launch["validate_result"](bad)

    def test_record_audit_rejects_reseed_resume_and_reordered_initial_indices(self):
        plan = planning.plan_shards(config(), 2)[:1]
        b = plan[0]["overrides"]["benchmark"]
        records = [{"episode_idx": i, "task_suite": b["suite"], "task_id": 0,
                    "episode_id": f"libero/{b['suite']}/task=0/episode={i}",
                    "seed": 42, "attempt": 0, "scene_snapshot": None} for i in range(50)]
        with patch.object(Path, "is_file", return_value=True):
            with patch.object(Path, "read_text", return_value="\n".join(map(json.dumps, records))):
                self.launch["validate_records"]("/unused", plan)
            for key, value in (("seed", 43), ("attempt", 1), ("episode_idx", 49),
                               ("scene_snapshot", "/snapshot")):
                bad = copy.deepcopy(records)
                bad[0][key] = value
                with self.subTest(key=key), patch.object(
                    Path, "read_text", return_value="\n".join(map(json.dumps, bad))
                ):
                    with self.assertRaises(SystemExit):
                        self.launch["validate_records"]("/unused", plan)

    def test_launchers_dry_run_without_weights_or_simulator(self):
        env = dict(os.environ, BENCHMARK_PYTHON=sys.executable, PYTHONDONTWRITEBYTECODE="1")
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("LIBERO_CONTROLLER_FORCE_UPDATE", None)
        for script in ("run_libero_eval.sh", "run_libero_eval_parallel.sh"):
            with self.subTest(script=script):
                proc = subprocess.run(["bash", str(EXAMPLE / script), "--dry-run"],
                                      env=env, capture_output=True, text=True, check=True)
                result = json.loads(proc.stdout)
                self.assertEqual((result["task_units"], result["episodes"]), (40, 2000))
                self.assertFalse(result["typed_merge_verified"])

    def test_user_can_override_execution_root_output_and_log_without_changing_yaml(self):
        env = dict(os.environ, BENCHMARK_PYTHON=sys.executable, PYTHONDONTWRITEBYTECODE="1")
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("LIBERO_CONTROLLER_FORCE_UPDATE", None)
        for script in ("run_libero_eval.sh", "run_libero_eval_parallel.sh"):
            with self.subTest(script=script):
                proc = subprocess.run(
                    ["bash", str(EXAMPLE / script), "--dry-run",
                     "--loongforge-root", str(ROOT), "--output-dir", "/tmp/vpp2_contract_dry_run"],
                    env=env, capture_output=True, text=True, check=True,
                )
                result = json.loads(proc.stdout)
                self.assertEqual(result["loongforge_root"], str(ROOT))
                self.assertEqual(result["eval_root"], str(ROOT / "loongforge/evaluation/embodied"))
                self.assertEqual(result["output_dir"], "/tmp/vpp2_contract_dry_run")
                self.assertEqual(result["server_log"], "/tmp/vpp2_contract_dry_run/policy_server.log")

    def test_launcher_enforces_threads_and_process_local_no_retry_policy(self):
        source = (EXAMPLE / "run_libero_eval_parallel.sh").read_text()
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            self.assertIn(f"{name}=1", source)
        self.assertIn("coordinator.MAX_ATTEMPTS = 1", source)
        self.assertIn("coordinator.MAX_REPAIR_ROUNDS = 0", source)
        self.assertIn("coordinator.PORT_STRIDE = 10", source)
        with patch.dict(os.environ, {"LOONGFORGE_COORD_PORT_BASE": "61000"}):
            with self.assertRaises(SystemExit):
                self.launch["validate_contract"](config())
        with patch.dict(os.environ, {"LIBERO_CONTROLLER_FORCE_UPDATE": "1"}):
            with self.assertRaises(SystemExit):
                self.launch["validate_contract"](config())


class IdentityAndChunkTests(unittest.TestCase):
    def test_decoder_and_adapter_do_not_repeat_gripper_binary_invert(self):
        adapter = LiberoAdapter(continuous_gripper=True, prefer_controller_ee=False)
        self.assertEqual(resolve_action_decoder_key(StubPayload(), adapter), "")
        decoder = build_action_decoder("")
        for grip in (-1.0, 1.0):
            raw = np.asarray([[0.1, -0.2, 0.3, 0.4, 0.5, -0.6, grip]], dtype=np.float32)
            np.testing.assert_array_equal(decoder(raw, {}), raw)
            np.testing.assert_array_equal(adapter.action_from_canonical({"actions": raw[0]}), raw[0])

    def test_chunk_consumer_caps_network_32_at_10_and_drops_at_reset(self):
        consumer = ChunkConsumer()
        raw = np.arange(32 * 7, dtype=np.float32).reshape(32, 7)
        consumer.load(raw, limit=10)
        for step in range(10):
            self.assertFalse(consumer.needs_request())
            np.testing.assert_array_equal(consumer.next_action(), raw[step:step + 1])
        self.assertTrue(consumer.needs_request())
        with self.assertRaises(RuntimeError):
            consumer.next_action()
        consumer.reset()
        self.assertTrue(consumer.needs_request())
        self.assertEqual(consumer.requests, 0)

    def test_policy_metadata_and_chunk_boundary_requests(self):
        model = FakeReturnedChunkModel()
        metadata = {"model_type": "vpp2", "action_dim": 7, "action_horizon": 32,
                    "chunk_execute_steps": 10, "supports_batching": False}
        policy = GenericPredictActionPolicy(model=model, metadata=metadata, action_dim=7)
        self.assertEqual(policy.metadata["chunk_execute_steps"], 10)
        self.assertFalse(policy.supports_batching)
        stepper = EpisodePolicyStepper(chunk_steps=policy.metadata["chunk_execute_steps"],
                                       return_action_chunk=True)
        requests = []

        def request(index):
            requests.append((index, len(actions)))
            return policy.predict_action(images=[], instructions=["x"], episode_id="e0",
                                         episode_step=index, return_action_chunk=True), 1.0

        actions = []
        for _ in range(21):
            decision = stepper.next_action(request)
            actions.append(float(decision.action[0, 0]))
        self.assertEqual(requests, [(0, 0), (1, 10), (2, 20)])
        self.assertEqual(model.calls, 3)
        self.assertEqual(actions, list(range(100, 110)) + list(range(200, 210)) + [300])
        stepper.begin_episode()
        self.assertEqual(stepper.requests, 0)
        self.assertEqual(stepper.request_step, 0)

    def test_rpc_control_is_chunked_and_not_closed_loop(self):
        canonical = {"images": {"primary": np.zeros((2, 2, 3), dtype=np.uint8),
                                "wrist": np.ones((2, 2, 3), dtype=np.uint8)},
                     "state_raw": {}, "instruction": "move"}
        rpc = build_rpc_payload(StubPayload(), canonical, {"episode_id": "e", "episode_step": 0},
                                return_action_chunk=True)
        self.assertTrue(rpc["return_action_chunk"])
        self.assertFalse(rpc["disable_action_cache"])


class RunnerContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only import-time transport dependencies are stubbed when unavailable.
        # Never mock the LIBERO runner, policy stepper, decoder or adapter.
        stubs = {}
        if importlib.util.find_spec("websockets") is None:
            transport = ModuleType("loongforge.evaluation.embodied.transport")
            transport.__path__ = [str(ROOT / "loongforge/evaluation/embodied/transport")]
            client = ModuleType("loongforge.evaluation.embodied.transport.client")

            class NoNetworkClient:
                def __init__(self, *args, **kwargs):
                    raise AssertionError("contract tests must not open a policy connection")

            transport.PolicyClient = client.PolicyClient = NoNetworkClient
            exceptions = ModuleType("websockets.exceptions")
            exceptions.ConnectionClosed = type("ConnectionClosed", (Exception,), {})
            stubs = {"loongforge.evaluation.embodied.transport": transport,
                     "loongforge.evaluation.embodied.transport.client": client,
                     "websockets.exceptions": exceptions}
        cls.import_patch = patch.dict(sys.modules, stubs)
        cls.import_patch.start()
        cls.addClassCleanup(cls.import_patch.stop)
        from loongforge.evaluation.embodied.orchestrator.runners import libero_runner
        cls.runner = libero_runner

    def setUp(self):
        self.runner.close_cached_env()
        old = dict(self.runner._ENV_CACHE)
        self.runner._ENV_CACHE.clear()
        self.runner._ENV_CACHE.update({"key": None, "env": None})
        def restore():
            self.runner._ENV_CACHE.clear()
            self.runner._ENV_CACHE.update(old)
        self.addCleanup(restore)
        self.addCleanup(self.runner.close_cached_env)
        rng = np.random.get_state()
        self.addCleanup(np.random.set_state, rng)

    def run_fake_episode(self, *, horizon=21, done_at=None, env=None, episode=0):
        runner = self.runner
        args = apply_config(runner.build_argparser().parse_args([]), config())
        args.task_suite_name = "libero_spatial"
        args.max_steps = horizon
        env = env or FakeEnv(args.num_steps_wait, done_at)
        builder = StubPayload()
        adapter = RecordingAdapter(continuous_gripper=True, prefer_controller_ee=False)
        client = FakeClient(env)
        with patch.object(runner, "_get_libero_env", return_value=(env, "move")) as create:
            result = runner.run_episode(
                client=client, adapter=adapter, payload_builder=builder,
                action_decoder=build_action_decoder(""), action_decoder_key="",
                task_suite_name="libero_spatial", task_id=0, episode_idx=episode,
                task=SimpleNamespace(language="move"), initial_state=episode, args=args,
            )
            if episode == 0:
                create.assert_called_once()
                self.assertEqual(create.call_args.args[1:], (256, 42))
            else:
                create.assert_not_called()
        return result, env, adapter, client

    def test_no_policy_observation_or_camera_render_inside_chunk(self):
        result, env, adapter, client = self.run_fake_episode()
        self.assertIsNone(result.get("error_message"))
        self.assertEqual(result["steps"], 21)
        self.assertEqual(result["inference_requests"], 3)
        self.assertEqual(adapter.observed_steps, [0, 10, 20])
        self.assertEqual(client.requested_steps, [0, 10, 20])
        self.assertEqual(env.settle_calls, 30)
        self.assertEqual(env.rendered_steps, [10, 20])
        self.assertEqual(env.extra_observation_calls, 0)
        self.assertEqual(env.actions[0][-1], -1.0)
        self.assertEqual(env.actions[1][-1], 1.0)
        self.assertEqual(env.controller.forced_updates, 0)
        self.assertTrue(env.controller.use_delta)

    def test_early_done_does_not_execute_chunk_tail(self):
        for done_at in (1, 5, 10, 11):
            with self.subTest(done_at=done_at):
                self.runner.close_cached_env()
                result, env, adapter, client = self.run_fake_episode(done_at=done_at)
                self.assertEqual(result["success"], 1)
                self.assertEqual(result["steps"], done_at)
                self.assertEqual(len(env.actions), done_at)
                self.assertEqual(len(client.requested_steps), (done_at + 9) // 10)

    def test_horizon_does_not_execute_past_400_or_700(self):
        for horizon in (400, 700):
            with self.subTest(horizon=horizon):
                self.runner.close_cached_env()
                result, env, _, client = self.run_fake_episode(horizon=horizon)
                self.assertEqual(result["steps"], horizon)
                self.assertEqual(len(env.actions), horizon)
                self.assertEqual(client.requested_steps, list(range(0, horizon, 10)))

    def test_one_seeded_env_is_reused_for_initial_states_0_through_49(self):
        env = FakeEnv(30, 1)
        runner = self.runner
        with patch.object(np.random, "seed", wraps=np.random.seed) as seed:
            for episode in range(50):
                self.run_fake_episode(done_at=1, env=env, episode=episode)
            seed.assert_called_once_with(42)
        self.assertIs(runner._ENV_CACHE["env"], env)
        self.assertEqual(env.initial_states, list(range(50)))
        self.assertEqual(env.resets, 50)
        self.assertEqual(env.closed, 0)
        runner.close_cached_env()
        self.assertEqual(env.closed, 1)

    def test_existing_coordinator_fills_freed_slots_from_global_fifo(self):
        # Real scheduler, fake subprocesses: slow task0 doesn't block task2 from
        # filling task1's slot. Every dispatched unit remains a full task.
        from loongforge.evaluation.embodied.orchestrator import coordinator
        plan = planning.plan_shards(config(), 2)[:4]
        launched, active, max_active = [], [], []

        def launch(cfg, shard, index, url, output, tmp, **kwargs):
            b = shard["overrides"]["benchmark"]
            self.assertEqual((b["episode_offset"], b["episodes_per_task"]), (0, 50))
            launched.append(index)
            proc = type("FakeProcess", (), {"returncode": 0, "index": index})()
            active.append(proc)
            max_active.append(len(active))
            return proc

        def await_slot(pool, started, timeout):
            # Finish the newer slot first; task0 is deliberately the long tail.
            proc = max(pool, key=lambda p: p.index)
            active.remove(proc)
            return proc, False

        with patch.object(coordinator, "_launch_unit", side_effect=launch), \
             patch.object(coordinator, "_await_slot", side_effect=await_slot), \
             patch.object(coordinator, "_unit_completed", return_value=True), \
             patch.object(coordinator, "MAX_ATTEMPTS", 1):
            codes, failed = coordinator._run_batch(
                config(), plan, list(range(4)), [("ws://127.0.0.1:63400", 0)] * 2,
                Path("/unused"), Path("/unused"),
            )
        self.assertEqual(launched, [0, 1, 2, 3])
        self.assertEqual(max(max_active), 2)
        self.assertEqual(codes, {0: 0, 1: 0, 2: 0, 3: 0})
        self.assertEqual(failed, [])


class RecordingAdapter(LiberoAdapter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.observed_steps = []

    def obs_to_canonical(self, obs, context):
        self.observed_steps.append(obs["policy_step"])
        return super().obs_to_canonical(obs, context)


class FakeClient:
    metadata = {"chunk_execute_steps": 10, "action_horizon": 32, "supports_batching": False}

    def __init__(self, env):
        self.env = env
        self.requested_steps = []

    def reset(self, episode_id):
        pass

    def predict_action(self, **rpc):
        assert rpc["return_action_chunk"] and not rpc["disable_action_cache"]
        self.requested_steps.append(self.env.policy_steps)
        actions = np.zeros((10, 7), dtype=np.float32)
        actions[:, 6] = np.where(np.arange(10) % 2, 1, -1)
        return {"ok": True, "data": {"actions": actions, "request_id": str(len(self.requested_steps))}}


class FakeEnv:
    def __init__(self, settle, done_at):
        self.settle, self.done_at = settle, done_at
        self.resets = self.closed = self.settle_calls = self.policy_steps = 0
        self.actions, self.rendered_steps, self.initial_states = [], [], []
        self.extra_observation_calls = 0
        self.controller = SimpleNamespace(ee_pos=np.zeros(3), ee_ori_mat=np.eye(3),
                                          use_delta=False, forced_updates=0)

        def update(force=False):
            self.controller.forced_updates += int(force)

        self.controller.update = update
        observable = SimpleNamespace(_sensor=lambda cache: np.ones((2, 2, 3), dtype=np.uint8),
                                     _data_shape=(2, 2, 3))
        self.env = SimpleNamespace(robots=[SimpleNamespace(controller=self.controller)],
                                   _observables={"agentview_image": observable},
                                   _get_observations=self.get_observations)

    def obs(self):
        return {"agentview_image": np.ones((2, 2, 3), dtype=np.uint8),
                "robot0_eye_in_hand_image": np.full((2, 2, 3), 2, dtype=np.uint8),
                "robot0_eef_pos": np.ones(3), "robot0_eef_quat": [0, 0, 0, 1],
                "robot0_gripper_qpos": [0.04, -0.04], "policy_step": self.policy_steps}

    def get_observations(self, force_update=False):
        self.extra_observation_calls += 1
        return self.obs()

    def reset(self):
        self.resets += 1
        self.raw_steps = self.policy_steps = 0
        return self.obs()

    def set_init_state(self, state):
        self.initial_states.append(state)
        return self.obs()

    def step(self, action):
        self.raw_steps += 1
        if self.raw_steps <= self.settle:
            self.settle_calls += 1
        else:
            self.policy_steps += 1
            self.actions.append(action)
            sensor = self.env._observables["agentview_image"]._sensor
            if not isinstance(sensor, RunnerContractTests.runner._CheapImage):
                self.rendered_steps.append(self.policy_steps)
        done = self.done_at is not None and self.policy_steps >= self.done_at
        return self.obs(), 0, done, {"success": done}

    def close(self):
        self.closed += 1


class PendingVPP2IntegrationTests(unittest.TestCase):
    """Full-runtime pod tests: no Torch/OmegaConf/BaseModelConfig substitutes."""

    def real_runtime(self):
        missing = [name for name in ("torch", "omegaconf") if importlib.util.find_spec(name) is None]
        if missing:
            self.skipTest(f"requires execution pod for real typed merge: missing {', '.join(missing)}")
        # If dependencies exist but LF initialization/schema fails, fail the
        # test: never mask real config errors as an optional-dependency skip.
        from loongforge.evaluation.embodied.factories import registry, vpp2_factory
        from loongforge.models.embodied.vpp2 import modeling_vpp2_infer
        return registry, vpp2_factory, modeling_vpp2_infer

    def test_real_payload_registry_and_identity_capability(self):
        from loongforge.evaluation.embodied.payload_builders import registry
        registry._auto_import_payload_builder_modules()
        if importlib.util.find_spec("loongforge.evaluation.embodied.payload_builders.vpp2") is None:
            self.skipTest("mainagent pending: real vpp2 payload module/registry")
        self.assertIn("vpp2", registry.PAYLOAD_BUILDER_REGISTRY)
        builder = registry.build_payload_builder("vpp2", yaml_model=config()["model"])
        self.assertEqual(builder.action_encoding, "axis_angle")
        self.assertFalse(builder.disable_action_cache)
        self.assertEqual(resolve_action_decoder_key(builder, LiberoAdapter(continuous_gripper=True)), "")
        adapter = LiberoAdapter(continuous_gripper=True, prefer_controller_ee=False)
        primary = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        wrist = primary + 50
        obs = {"agentview_image": primary, "robot0_eye_in_hand_image": wrist,
               "robot0_eef_pos": [1, 2, 3], "robot0_eef_quat": [0, 0, 0, 1],
               "robot0_gripper_qpos": [0.04, -0.04]}
        canonical = adapter.obs_to_canonical(obs, {"instruction": "move", "ee_pos": [9, 9, 9]})
        payload = builder.build(canonical, {})
        np.testing.assert_array_equal(payload["images"][0], primary[::-1, ::-1])
        np.testing.assert_array_equal(payload["images"][1], wrist[::-1, ::-1])
        np.testing.assert_array_equal(payload["state"],
                                      np.asarray([1, 2, 3, 0, 0, 0, 0.04, -0.04], dtype=np.float32))
        self.assertEqual(payload["instructions"], [
            "A video recorded from a robot's point of view executing the following instruction: move"
        ])

    def test_real_factory_registry_and_buildconfig_keep_all_infer_fields(self):
        registry, factory, infer = self.real_runtime()
        for raw in (config(False), config(True)):
            typed_model = {k: v for k, v in raw["model"].items() if k not in {"backend", "name"}}
            known = {f.name for f in fields(infer.VPP2InferConfig)}
            self.assertFalse(set(typed_model) - known, "undeclared infer keys must not be filtered")
            strict_cfg = launcher_namespace()["build_typed_model_config"](raw)
            cfg = registry.build_model_config("vpp2", typed_model)
            self.assertIs(registry.MODEL_FACTORY_REGISTRY["vpp2"], factory.VPP2ModelFactory)
            for key, value in typed_model.items():
                with self.subTest(key=key):
                    self.assertEqual(getattr(strict_cfg, key), value)
                    self.assertEqual(getattr(cfg, key), value)

    def test_real_strict_merge_rejects_unknown_infer_fields(self):
        self.real_runtime()
        raw = config()
        raw["model"]["wan_model_dir"] = raw["model"]["model_id"]
        with self.assertRaises(SystemExit):
            launcher_namespace()["build_typed_model_config"](raw)

    def test_real_factory_metadata_and_explicit_loader_paths(self):
        registry, factory, infer = self.real_runtime()
        cfg = launcher_namespace()["build_typed_model_config"](config())
        args = factory.EvalServerArgs(
            model_type="vpp2", device="cpu", chunk_execute_steps=10,
            ckpt_path=config()["server"]["ckpt_path"],
            dataset_statistics_path=config()["server"]["dataset_statistics_path"],
        )
        # Only checkpoint/model loading is mocked, not typed cfg or factory.
        model = FakeReturnedChunkModel()
        with patch.object(infer.VPP2InferModel, "from_pretrained", return_value=model) as load:
            spec = factory.VPP2ModelFactory.build(cfg, args)
        self.assertIs(spec.model, model)
        self.assertEqual(load.call_args.kwargs["checkpoint_path"], config()["server"]["ckpt_path"])
        self.assertEqual(load.call_args.kwargs["stats_path"], config()["model"]["dataset_statistics_path"])
        for key, value in {"model_type": "vpp2", "action_dim": 7, "state_dim": 8,
                           "action_horizon": 32, "chunk_execute_steps": 10,
                           "supports_batching": False, "num_camera_views": 2,
                           "protocol": "original2000", "seed": 42, "video_seed": 43,
                           "num_inference_steps": 10, "sigma_shift": 5.0,
                           "gripper_postprocessed": True}.items():
            with self.subTest(key=key):
                self.assertEqual(spec.metadata[key], value)
        args.chunk_execute_steps = 32
        with self.assertRaises(ValueError):
            factory.VPP2ModelFactory.build(cfg, args)


if __name__ == "__main__":
    unittest.main(verbosity=2)
