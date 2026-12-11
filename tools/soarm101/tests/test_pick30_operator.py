# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Rollout entry config handling: site.yaml driven; never constructs a device."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    'rollout_entry', Path(__file__).resolve().parents[1] / 'scripts/run/rollout_so101.py')
operator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(operator)

POLICY_TEMPLATE = Path(__file__).resolve().parents[1] / \
    'tests/fixtures/loongforge_pick30_policy/config.json'


def make_site(d, **limits):
    """Build a temp outputs tree: configs/site.yaml + the real policy template."""
    root = Path(d)
    policy_path = root / 'configs/policies/loongforge_pick30_policy/config.json'
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    policy_path.write_text(POLICY_TEMPLATE.read_text())
    site = {
        'service': {'host': '127.0.0.1', 'port': 10101},
        'model': {
            'name': 'pi05_pick30', 'install_dir': 'models/pi05_pick30', 'device': 'mps',
            'checkpoint_sha256': operator_test_digest(), 'task': 'Pick up the cube.',
            'fps': 15, 'action_horizon': 50, 'action_dim': 6,
        },
        'robot': {
            'type': 'so101_follower', 'port': '/dev/null', 'id': 'cube_follower',
            'calibration_dir': 'calibration/unused', 'use_degrees': True,
            'cameras': {'front': {'type': 'opencv', 'index_or_path': 0, 'width': 640, 'height': 480, 'fps': 30},
                        'wrist': {'type': 'opencv', 'index_or_path': 1, 'width': 640, 'height': 480, 'fps': 30}},
        },
        'limits': limits,
    }
    import yaml
    (root / 'configs/site.yaml').write_text(yaml.safe_dump(site))
    return root / 'configs/site.yaml'


def operator_test_digest():
    return '078cb3b22463da9e63808bb68a5526c4e9f5b29675ef2db1de7a0add00154222'


@unittest.skipUnless(importlib.util.find_spec('lerobot_policy_loongforge'), 'requires installed bridge')
class OperatorTests(unittest.TestCase):
    def test_default_limits_use_native_default(self):
        with tempfile.TemporaryDirectory() as d:
            for limits in ({}, {'max_relative_target': None, 'action_limits': {}},
                           {'max_relative_target': dict.fromkeys(operator.JOINTS)}):
                with self.subTest(limits=limits):
                    site = operator.load_site(make_site(d, **limits))
                    policy, caps = operator.site_config(site)
                    self.assertIs(policy['use_infer_timeout'], False)
                    self.assertEqual(3.0, policy['request_timeout_s'])  # reset remains bounded
                    self.assertEqual(operator_test_digest(), policy['expected_checkpoint_sha256'])
                    self.assertEqual(10101, policy['port'])
                    self.assertIsNone(caps)
                    args = operator.native_argv(site['robot'], Path(d), operator.native_cap_args(caps), site)
                    self.assertEqual([x for x in args if x.startswith('--duration=')], ['--duration=0'])
                    self.assertIn('--fps=15', args)
                    self.assertIn('--task=Pick up the cube.', args)
                    self.assertFalse(any(x.startswith('--robot.max_relative_target') for x in args))

    def test_explicit_limits_retained_and_partial_motor_cap_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = make_site(d, max_relative_target=1.25,
                             action_limits={'shoulder_pan.pos': [-10, 10]})
            site = operator.load_site(path)
            policy, caps = operator.site_config(site)
            self.assertEqual([-10, 10], policy['action_limits']['shoulder_pan.pos'])
            self.assertEqual(1.25, json.loads(operator.native_cap_args(caps)[0].split('=', 1)[1]))
            site = operator.load_site(make_site(d, max_relative_target=dict.fromkeys(operator.JOINTS, 1.25)))
            policy, caps = operator.site_config(site)
            self.assertEqual(dict.fromkeys(operator.JOINTS, 1.25),
                             json.loads(operator.native_cap_args(caps)[0].split('=', 1)[1]))
        for invalid in ({'shoulder_pan': 1.25}, dict.fromkeys(operator.JOINTS, -1), False, float('nan')):
            with self.assertRaises(ValueError):
                operator.native_cap_args(invalid)

    def test_ctrl_c_waits_for_one_child_without_kill_or_restart(self):
        with patch.object(operator.subprocess, 'Popen') as launch:
            child = launch.return_value.__enter__.return_value
            child.wait.side_effect = [KeyboardInterrupt, 0]
            self.assertEqual(operator.run_once(['unused']), 0)
            launch.assert_called_once_with(['unused'], stdin=operator.subprocess.DEVNULL)
            self.assertEqual(child.wait.call_count, 2)
            child.kill.assert_not_called()
            child.terminate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
