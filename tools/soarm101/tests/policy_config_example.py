# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0


def example_config():
    """Return a fresh, synthetic policy config without deployment approval."""
    return {'type': 'loongforge',
     'device': 'cpu',
     'use_amp': False,
     'use_peft': False,
     'push_to_hub': False,
     'n_obs_steps': 1,
     'input_features': {'observation.state': {'type': 'STATE', 'shape': [6]},
                        'observation.images.front': {'type': 'VISUAL', 'shape': [3, 480, 640]}},
     'output_features': {'action': {'type': 'ACTION', 'shape': [6]}},
     'normalization_mapping': {'STATE': 'IDENTITY', 'VISUAL': 'IDENTITY', 'ACTION': 'IDENTITY'},
     'host': '127.0.0.1',
     'port': 10093,
     'connect_timeout_s': 5.0,
     'request_timeout_s': 2.0,
     'camera_keys': ['observation.images.front'],
     'action_feature_names': ['shoulder_pan.pos',
                              'shoulder_lift.pos',
                              'elbow_flex.pos',
                              'wrist_flex.pos',
                              'wrist_roll.pos',
                              'gripper.pos'],
     'joint_unit': 'degrees',
     'gripper_range': [0.0, 100.0],
     'action_semantics': 'absolute_joint_position',
     'action_limits': {'shoulder_pan.pos': None,
                       'shoulder_lift.pos': None,
                       'elbow_flex.pos': None,
                       'wrist_flex.pos': None,
                       'wrist_roll.pos': None,
                       'gripper.pos': [0.0, 100.0]},
     'checkpoint_contract_verified': False}
