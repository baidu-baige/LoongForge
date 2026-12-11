# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Phase-1 tests use native LeRobot factories, never hardware or a policy server."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from policy_config_example import example_config
from test_rpc import unverified_config

TOOL_ROOT = Path(__file__).resolve().parents[1]
CONTROL_AVAILABLE = importlib.util.find_spec("lerobot") is not None

if CONTROL_AVAILABLE:
    import torch
    from draccus.utils import ParsingError
    from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.utils.import_utils import register_third_party_plugins


@unittest.skipUnless(CONTROL_AVAILABLE, "install the locked control extra for phase-1 acceptance")
class LoadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_third_party_plugins()

    def setUp(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.config_path = Path(directory)
        (self.config_path / "config.json").write_text(json.dumps(example_config()), encoding="utf-8")

    def load_config(self):
        return PreTrainedConfig.from_pretrained(self.config_path)

    def load_policy(self):
        config = self.load_config()
        return get_policy_class(config.type).from_pretrained(self.config_path, config=config)

    def test_rollout_builds_policy_without_a_template(self) -> None:
        rollout = runpy.run_path(str(TOOL_ROOT / "scripts/run/rollout_so101.py"))
        site = {
            "service": {"host": "127.0.0.1", "port": 12345, "reset_timeout_s": 1.5},
            "model": {"checkpoint_sha256": "b" * 64},
            "robot": {
                "cameras": {"bench": {"width": 640, "height": 360}, "hand": {"width": 320, "height": 240}},
                "camera_order": ["hand", "bench"],
            },
        }
        policy, caps = rollout["site_config"](site)
        self.assertIsNone(caps)
        self.assertEqual(policy["camera_keys"], ["observation.images.hand", "observation.images.bench"])
        self.assertEqual(policy["input_features"]["observation.images.hand"]["shape"], [3, 240, 320])
        self.assertEqual(policy["input_features"]["observation.images.bench"]["shape"], [3, 360, 640])
        self.assertEqual(policy["port"], 12345)
        self.assertEqual(policy["request_timeout_s"], 1.5)
        self.assertFalse(policy["use_infer_timeout"])
        (self.config_path / "config.json").write_text(json.dumps(policy), encoding="utf-8")
        self.assertEqual(self.load_config().contract_dict(), policy)
        site["robot"]["camera_order"] = ["hand", "hand"]
        with self.assertRaisesRegex(ValueError, "camera_order"):
            rollout["site_config"](site)

    def test_rollout_endpoint_accepts_configured_model_family(self) -> None:
        rollout = runpy.run_path(str(TOOL_ROOT / "scripts/run/rollout_so101.py"))
        site = {"model": {"checkpoint_sha256": "c" * 64, "device": "cuda", "action_horizon": 8}, "service": {}}
        client = Mock(metadata={"model_type": "synthetic", "checkpoint_sha256": "c" * 64,
                                "model_device": "cuda", "action_horizon": 8, "action_dim": 6,
                                "random_init": False})
        client.ping.return_value = {"ok": True}
        rollout["endpoint"](client, site)
        site["model"]["model_type"] = "synthetic"
        rollout["endpoint"](client, site)
        site["model"]["model_type"] = "wrong-model"
        with self.assertRaisesRegex(ValueError, "Wrong local model"):
            rollout["endpoint"](client, site)

    def test_fresh_process_automatic_discovery(self) -> None:
        # No manual plugin import or registry edits: exercise installed-distribution discovery.
        code = """
from lerobot.configs import PreTrainedConfig
from lerobot.utils.import_utils import register_third_party_plugins
assert 'loongforge' not in PreTrainedConfig.get_known_choices()
register_third_party_plugins()
assert 'loongforge' in PreTrainedConfig.get_known_choices()
from lerobot.policies.factory import get_policy_class
assert get_policy_class('loongforge').__name__ == 'LoongForgePolicy'
print('PASS: native third-party discovery')
"""
        result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PASS: native third-party discovery", result.stdout)

    def test_installed_control_revision_matches_baseline(self) -> None:
        baseline = json.loads(
            (TOOL_ROOT / "compatibility.json").read_text(encoding="utf-8")
        )
        expected = baseline["repositories"]["lerobot"]
        distribution = importlib.metadata.distribution("lerobot")
        self.assertEqual(distribution.version, expected["version"])
        direct_url_text = distribution.read_text("direct_url.json")
        self.assertIsNotNone(direct_url_text)
        direct_url = json.loads(direct_url_text)
        self.assertEqual(direct_url["vcs_info"]["commit_id"], expected["revision"])

    def test_config_uses_native_feature_types(self) -> None:
        config = self.load_config()
        self.assertEqual(type(config).__name__, "LoongForgeConfig")
        self.assertEqual(config.robot_state_feature.shape, (6,))
        self.assertEqual(config.image_features["observation.images.front"].shape, (3, 480, 640))
        self.assertEqual(config.action_feature.shape, (6,))
        self.assertEqual(config.normalization_mapping["ACTION"], NormalizationMode.IDENTITY)
        self.assertEqual(config.observation_delta_indices, [0])
        self.assertEqual(config.action_delta_indices, [0])
        self.assertIsNone(config.reward_delta_indices)

    def test_only_config_is_required_no_weights_or_network(self) -> None:
        self.assertEqual({p.name for p in self.config_path.iterdir()}, {"config.json"})
        policy_class = get_policy_class("loongforge")
        # These mocks are test guards only, not production monkey patches.
        with patch("socket.socket.connect", side_effect=AssertionError("unexpected network")), patch.object(
            policy_class, "_resolve_weight_files", side_effect=AssertionError("unexpected weight load"),
        ):
            policy = policy_class.from_pretrained(self.config_path)
        self.assertEqual(len(policy.state_dict()), 0)
        self.assertFalse(policy.training)
        self.assertEqual(policy.count_queued_actions(), 0)

    def test_native_rollout_policy_loader(self) -> None:
        # Call only the policy-loading helper; never build a context or connect a Robot.
        from lerobot.rollout.context import _load_pretrained_policy

        with patch("socket.socket.connect", side_effect=AssertionError("unexpected network")):
            policy = _load_pretrained_policy(self.load_config())
        self.assertEqual(type(policy).__name__, "LoongForgePolicy")

    def test_cpu_to_eval(self) -> None:
        policy = self.load_policy()
        self.assertIs(policy.to("cpu").eval(), policy)
        self.assertFalse(policy.training)

    def test_from_pretrained_rejects_hub_without_downloading(self) -> None:
        with patch("socket.socket.connect", side_effect=AssertionError("unexpected network")):
            with self.assertRaisesRegex(ValueError, "local directory"):
                get_policy_class("loongforge").from_pretrained("not-a-local-policy/repository")

    def test_missing_local_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "config.json"):
                get_policy_class("loongforge").from_pretrained(directory)

    def test_invalid_json_config_is_rejected(self) -> None:
        raw = json.loads((self.config_path / "config.json").read_text(encoding="utf-8"))
        raw["request_timeout_s"] = -1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ParsingError) as raised:
                PreTrainedConfig.from_pretrained(path)
            self.assertIsInstance(raised.exception.__cause__, ValueError)
            self.assertIn("request_timeout_s", str(raised.exception.__cause__))

    def test_invalid_features_and_device(self) -> None:
        with self.assertRaisesRegex(ValueError, "device=cpu"):
            unverified_config(device="cuda")
        with self.assertRaisesRegex(ValueError, "ACTION"):
            unverified_config(output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))})
        with self.assertRaisesRegex(ValueError, "normalization"):
            unverified_config(normalization_mapping={"ACTION": NormalizationMode.MEAN_STD})

    def test_not_deployment_ready(self) -> None:
        with self.assertRaisesRegex(ValueError, "unconfirmed action limit"):
            self.load_config().validate_deployment_contract()

    def test_confirmed_synthetic_contract_validates(self) -> None:
        config = self.load_config()
        # Synthetic validation fixture, not real hardware limits or checkpoint evidence.
        for name in config.action_feature_names[:-1]:
            config.action_limits[name] = [-1.0, 1.0]
        config.checkpoint_contract_verified = True
        config.validate_deployment_contract()

    def test_local_model_modes_and_remote_code_rejected(self) -> None:
        for option in ({"use_amp": True}, {"use_peft": True}, {"push_to_hub": True},
                       {"dtype": "float32"}, {"trust_remote_code": True}):
            with self.subTest(option=option), self.assertRaises(ValueError):
                unverified_config(**option)
        with self.assertRaisesRegex(ValueError, "trust_remote_code"):
            get_policy_class("loongforge").from_pretrained(self.config_path, trust_remote_code=True)

    def test_training_and_chunk_interfaces_reject(self) -> None:
        policy = self.load_policy()
        for method in (policy.forward, policy.predict_action_chunk):
            with self.assertRaises(NotImplementedError):
                method({})
        for method in (policy.get_optim_params, policy.config.get_optimizer_preset, policy.config.get_scheduler_preset):
            with self.assertRaises(NotImplementedError):
                method()
        # Phase 2 adds RPC, but the unverified example must still fail before connecting.
        with self.assertRaisesRegex(ValueError, "unconfirmed action limit"):
            policy.select_action({})

    def test_native_rtc_rejects_before_hardware(self) -> None:
        from lerobot.inference.rtc import supports_rtc_inference, validate_local_chunk_policy

        policy = self.load_policy()
        self.assertFalse(supports_rtc_inference(policy))
        with self.assertRaisesRegex(ValueError, "sync"):
            validate_local_chunk_policy(policy)

    def test_reset_unique_episode_close_idempotent(self) -> None:
        policy = self.load_policy()
        previous = policy.episode_id
        policy.episode_step = 10
        policy.reset()
        self.assertNotEqual(previous, policy.episode_id)
        self.assertEqual(policy.episode_step, 0)
        self.assertNotEqual(policy.episode_id, self.load_policy().episode_id)
        policy.close()
        policy.close()
        self.assertTrue(policy._closed)

    def test_native_processor_loader_preserves_values_and_batch(self) -> None:
        config = self.load_config()
        pre, post = make_pre_post_processors(
            config,
            pretrained_path=self.config_path,
            dataset_stats={"action": {"mean": torch.ones(6) * 100, "std": torch.ones(6) * 50}},
            preprocessor_overrides={
                "device_processor": {"device": "cpu"},
                "rename_observations_processor": {"rename_map": {"observation.images.old_front": "observation.images.front"}},
            },
        )
        state = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.float32)
        image = torch.rand(1, 3, 8, 8)
        observation = pre({"observation.state": state, "observation.images.old_front": image, "task": "test task"})
        self.assertTrue(torch.equal(observation["observation.state"], state))
        self.assertTrue(torch.equal(observation["observation.images.front"], image))
        self.assertEqual(observation["task"], "test task")
        self.assertNotIn("observation.images.old_front", observation)
        action = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.float32)
        self.assertTrue(torch.equal(post(action), action))
        self.assertEqual(post(action).shape, (1, 6))
        self.assertEqual(post(action).device.type, "cpu")
        self.assertFalse(any("normaliz" in type(step).__name__.lower() for step in (*pre.steps, *post.steps)))
        pre.reset()
        post.reset()

    def test_non_pretrained_processor_factory(self) -> None:
        pre, post = make_pre_post_processors(self.load_config())
        self.assertEqual(len(pre.steps), 2)
        self.assertEqual(len(post.steps), 1)

    def test_processor_rejects_accelerator_and_normalizer_overrides(self) -> None:
        for override in ({"device_processor": {"device": "cuda"}}, {"normalizer_processor": {}}):
            with self.assertRaises(ValueError):
                make_pre_post_processors(self.load_config(), pretrained_path=self.config_path, preprocessor_overrides=override)


if __name__ == "__main__":
    unittest.main()
