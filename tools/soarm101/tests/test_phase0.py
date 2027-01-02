# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free tests for phase-0 configuration and isolation declarations."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest

from policy_config_example import example_config

TOOL_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("phase0_check_config", TOOL_ROOT / "scripts/check_config.py")
assert SPEC is not None and SPEC.loader is not None
CHECKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKER)


class ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = example_config()

    def test_example_structure(self) -> None:
        CHECKER.validate_config(self.config)

    def test_example_is_not_deployment_ready(self) -> None:
        with self.assertRaisesRegex(ValueError, "unconfirmed action limit"):
            CHECKER.validate_config(self.config, deployment_ready=True)

    def test_all_limits_still_require_checkpoint_verification(self) -> None:
        for name in CHECKER.ACTION_NAMES[:-1]:
            self.config["action_limits"][name] = [-1.0, 1.0]  # synthetic test values, not hardware recommendations
        with self.assertRaisesRegex(ValueError, "checkpoint contract"):
            CHECKER.validate_config(self.config, deployment_ready=True)

    def test_reject_history_and_boolean_observation_count(self) -> None:
        for value in (2, True, 1.0, "1"):
            config = deepcopy(self.config)
            config["n_obs_steps"] = value
            with self.assertRaisesRegex(ValueError, "current observation"):
                CHECKER.validate_config(config)

    def test_invalid_ports(self) -> None:
        for port in (0, 65536, True, "10093", 10093.5):
            with self.subTest(port=port):
                config = deepcopy(self.config)
                config["port"] = port
                with self.assertRaisesRegex(ValueError, "port"):
                    CHECKER.validate_config(config)

    def test_invalid_timeouts(self) -> None:
        for key in ("connect_timeout_s", "request_timeout_s"):
            for value in (0, -1, True, float("nan"), float("inf"), "2"):
                with self.subTest(key=key, value=value):
                    config = deepcopy(self.config)
                    config[key] = value
                    with self.assertRaisesRegex(ValueError, key):
                        CHECKER.validate_config(config)

    def test_joint_order_and_duplicates(self) -> None:
        for names in (list(reversed(CHECKER.ACTION_NAMES)), ["gripper.pos"] * 6, list(CHECKER.ACTION_NAMES[:-1])):
            config = deepcopy(self.config)
            config["action_feature_names"] = names
            with self.assertRaisesRegex(ValueError, "action names/order"):
                CHECKER.validate_config(config)

    def test_camera_mapping(self) -> None:
        for cameras in ([], ["observation.images.missing"], ["observation.images.front"] * 2, [None]):
            config = deepcopy(self.config)
            config["camera_keys"] = cameras
            with self.assertRaises(ValueError):
                CHECKER.validate_config(config)

    def test_image_shape(self) -> None:
        for shape in ([480, 640, 3], [3, 0, 640], [3, 480], [3, 480, True]):
            config = deepcopy(self.config)
            config["input_features"]["observation.images.front"]["shape"] = shape
            with self.assertRaisesRegex(ValueError, "CHW shape"):
                CHECKER.validate_config(config)

    def test_state_and_action_features(self) -> None:
        for feature in ("input_features", "output_features"):
            for shape in ([7], [6.0]):
                config = deepcopy(self.config)
                key = "observation.state" if feature == "input_features" else "action"
                config[feature][key]["shape"] = shape
                with self.subTest(feature=feature, shape=shape), self.assertRaises(ValueError):
                    CHECKER.validate_config(config)

    def test_reject_delta_and_other_units(self) -> None:
        for key, value in (("action_semantics", "delta"), ("joint_unit", "radians")):
            config = deepcopy(self.config)
            config[key] = value
            with self.assertRaises(ValueError):
                CHECKER.validate_config(config)

    def test_no_duplicate_normalization(self) -> None:
        self.config["normalization_mapping"]["ACTION"] = "MEAN_STD"
        with self.assertRaisesRegex(ValueError, "normalization"):
            CHECKER.validate_config(self.config)

    def test_invalid_limits(self) -> None:
        for value in ([1, -1], [float("nan"), 1], [0], [False, 1], "unknown"):
            config = deepcopy(self.config)
            config["action_limits"]["shoulder_pan.pos"] = value
            with self.assertRaisesRegex(ValueError, "invalid action limit"):
                CHECKER.validate_config(config)

    def test_cli_rejects_deployment_example(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.json"
            config_path.write_text(json.dumps(self.config), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-B", str(TOOL_ROOT / "scripts/check_config.py"),
                 str(config_path), "--require-deployment-ready"],
                capture_output=True, text=True, check=False,
            )
        self.assertEqual(result.returncode, 1)
        self.assertIn("unconfirmed action limit", result.stdout)


class IsolationTests(unittest.TestCase):
    def test_dependency_sources_match_baseline(self) -> None:
        project = tomllib.loads((TOOL_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        baseline = json.loads(
            (TOOL_ROOT / "compatibility.json").read_text(encoding="utf-8")
        )
        dependencies = project["project"]["dependencies"]
        self.assertIn("LoongForge==0.2.3", dependencies)
        self.assertFalse(any("lerobot" in name.lower() for name in dependencies))
        self.assertFalse(any("[gpu]" in name or "[xpu]" in name for name in dependencies))
        sources = project["tool"]["uv"]["sources"]
        self.assertEqual(sources["lerobot"]["rev"], baseline["repositories"]["lerobot"]["revision"])
        self.assertIn("git", sources["lerobot"])
        self.assertNotIn("path", sources["lerobot"])
        self.assertEqual(sources["LoongForge"]["path"], "../..")
        self.assertTrue(project["project"]["optional-dependencies"]["control"])

    def test_package_registration_does_not_import_policy_or_transport(self) -> None:
        code = (
            "import lerobot_policy_loongforge, sys; "
            "assert 'lerobot_policy_loongforge.modeling_loongforge' not in sys.modules; "
            "assert 'loongforge.evaluation.embodied.transport.client' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", code], cwd=TOOL_ROOT / "src", capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
