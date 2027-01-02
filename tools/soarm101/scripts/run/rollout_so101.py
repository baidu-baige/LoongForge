# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""SO-ARM101 rollout entry: preview one prediction, then a gated native rollout.

Reads outputs/soarm101/configs/site.yaml for every site value (service endpoint,
model digest/task, robot ports/cameras/calibration). No ports, digests, tasks
or joint orders live in this file beyond the SO101 contract itself.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack, closing
from pathlib import Path
from uuid import uuid4

TOOL_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = TOOL_ROOT.parent.parent / "outputs/soarm101"
DEFAULT_SITE = OUTPUTS / "configs/site.yaml"
JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_site(path):
    import yaml
    site = yaml.safe_load(path.read_text())
    root = path.resolve().parent.parent
    site['_root'] = str(root)
    site['model']['install_dir'] = str(root / site['model']['install_dir'])
    site['robot']['calibration_dir'] = str(root / site['robot']['calibration_dir'])
    return site


def camera_names(cfg):
    names = cfg.get('camera_order', list(cfg['cameras']))
    require(isinstance(names, list) and bool(names) and len(names) == len(cfg['cameras'])
            and set(names) == set(cfg['cameras']), 'robot.camera_order must list each configured camera once')
    return names


def service_timeouts(site):
    from lerobot_policy_loongforge.contract import finite_number

    service = site['service']
    values = tuple(service.get(key, default) for key, default in (
        ('connect_timeout_s', 5.0), ('preview_timeout_s', 180.0), ('reset_timeout_s', 3.0),
    ))
    require(all(finite_number(value) and value > 0 for value in values), 'Service timeouts must be positive and finite')
    return values


def site_config(site):
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot_policy_loongforge.configuration_loongforge import LoongForgeConfig

    robot = site['robot']
    names = camera_names(robot)
    cameras = robot['cameras']
    keys = [f'observation.images.{name}' for name in names]
    features = {'observation.state': PolicyFeature(FeatureType.STATE, (len(JOINTS),))}
    for name, key in zip(names, keys):
        camera = cameras[name]
        features[key] = PolicyFeature(FeatureType.VISUAL, (3, camera['height'], camera['width']))
    service = site['service']
    connect_timeout, _, reset_timeout = service_timeouts(site)
    model = site['model']
    require(bool(model['checkpoint_sha256']), 'A checkpoint SHA-256 digest is required for rollout')
    config = LoongForgeConfig(
        input_features=features, camera_keys=keys, host=service['host'], port=service['port'],
        connect_timeout_s=connect_timeout, request_timeout_s=reset_timeout, use_infer_timeout=False,
        expected_checkpoint_sha256=model['checkpoint_sha256'],
    )
    limits = site.get('limits') or {}
    config.action_limits.update(limits.get('action_limits') or {})
    config.validate_deployment_contract()
    policy = config.contract_dict()
    caps = limits.get('max_relative_target')
    # A six-null dict means unspecified (LeRobot default), not six zeros.
    if isinstance(caps, dict) and set(caps) == set(JOINTS) and all(v is None for v in caps.values()):
        caps = None
    return policy, caps


def native_cap_args(cap):
    if cap is None:
        return []  # Keep LeRobot's SO101 default (None).
    if isinstance(cap, dict):
        require(set(cap) == set(JOINTS), 'LeRobot per-axis cap keys must match the six motor names')
        values = cap.values()
    else:
        values = [cap]
    require(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in values),
            'Explicit max_relative_target must be a positive scalar or six positive values')
    return ['--robot.max_relative_target=' + json.dumps(cap)]


def robot_settings(site):
    cfg = dict(site['robot'])
    require(cfg['type'] == 'so101_follower' and cfg['use_degrees'] is True, 'Expected SO101 in degree mode')
    ident = cfg['id']
    require(isinstance(ident, str) and bool(ident.strip()) and Path(ident).name == ident
            and ident not in ('.', '..'), 'robot.id must be a single calibration file stem')
    camera_names(cfg)
    require(all(cam.get('type') == 'opencv' for cam in cfg['cameras'].values()), 'Only OpenCV cameras are supported')
    require(Path(cfg['port']).is_char_device(), 'Follower serial port not present: ' + cfg['port'])
    cal = json.loads((Path(cfg['calibration_dir']) / (cfg['id'] + '.json')).read_text())
    require(set(cal) == set(JOINTS) and all(cal[k]['id'] == i for i, k in enumerate(JOINTS, 1)),
            'Follower calibration missing or IDs changed')
    return cfg


def capture(cfg):
    """Use only bus handshake/calibration reads, RGB reads and Present_Position.

    Not SOFollower.connect/configure: those also write mode/PID and toggle torque.
    Never change the existing torque state on close (including destructor fallback).
    """
    import numpy as np
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.cameras.opencv import OpenCVCameraConfig
    cameras = {k: OpenCVCameraConfig(**{f: v for f, v in c.items() if f != 'type'})
               for k, c in cfg['cameras'].items()}
    arm = SO101Follower(SO101FollowerConfig(port=cfg['port'], id=cfg['id'],
                                            calibration_dir=Path(cfg['calibration_dir']),
                                            use_degrees=True, disable_torque_on_disconnect=False,
                                            cameras=cameras))
    with ExitStack() as stack:
        arm.bus.connect()
        stack.callback(arm.bus.disconnect, disable_torque=False)
        require(arm.bus.is_calibrated, 'Calibration mismatch; stopping without calibration or writes')
        for cam in arm.cameras.values():
            cam.connect()
            stack.callback(cam.disconnect)
        obs = arm.get_observation()
        state = np.array([obs[k + '.pos'] for k in JOINTS], dtype=np.float32)
        names = camera_names(cfg)
        images = [obs[k].copy() for k in names]
    require(np.isfinite(state).all() and 0 <= state[-1] <= 100, 'Invalid joint observation')
    for name, image in zip(names, images):
        camera = cfg['cameras'][name]
        require(image.shape == (camera['height'], camera['width'], 3) and image.dtype == np.uint8,
                f'Unexpected camera image: {name}')
    return state, images


def endpoint(client, site):
    meta = client.metadata
    expected = dict(model_device=site['model']['device'],
                    checkpoint_sha256=site['model']['checkpoint_sha256'],
                    action_dim=6, action_horizon=site['model']['action_horizon'], random_init=False)
    if 'model_type' in site['model']:
        expected['model_type'] = site['model']['model_type']
    require(all(meta.get(k) == v for k, v in expected.items()), 'Wrong local model/service')
    if 'num_images' in meta:
        require(meta['num_images'] == len(camera_names(site['robot'])), 'Camera count differs from checkpoint')
    require(client.ping(timeout=service_timeouts(site)[0]).get('ok') is True, 'Local service ping failed')


def predict(client, state, images, site):
    import numpy as np
    model = site['model']
    episode = 'shadow-' + uuid4().hex
    # Inspect one whole chunk; no cache and no action dispatch. This episode is never reused for movement.
    # The preview is the designated cold-start warmup: budget well past observed
    # cold/warm MPS latencies (up to ~60s under load), so a slow first reply is
    # reported, not mistaken for a dead service.
    reply = client.request('infer', dict(images=images, state=state, instructions=[model['task']],
                           episode_id=episode, episode_step=0, return_action_chunk=True,
                           disable_action_cache=True), timeout=service_timeouts(site)[1])
    require(reply.get('ok') is True and reply.get('type') == 'inference_result',
            f"Inference failed: {reply.get('error')}")
    data = reply['data']
    request_id = data.get('request_id')
    require(isinstance(request_id, str) and request_id.endswith(f'-{episode}-0'), 'Wrong prediction identity')
    chunk = data['actions']
    require(isinstance(chunk, np.ndarray) and chunk.shape == (model['action_horizon'], 6)
            and chunk.dtype == np.float32
            and np.isfinite(chunk).all() and ((0 <= chunk[:, -1]) & (chunk[:, -1] <= 100)).all(),
            'Invalid SO101 chunk')
    print(json.dumps(dict(mode='SHADOW_NO_ACTION_SENT', state=state.tolist(), first_target=chunk[0].tolist(),
                          first_delta=(chunk[0]-state).tolist(), chunk_shape=list(chunk.shape), joints=JOINTS),
                     indent=2))
    return chunk


def native_argv(cfg, policy_path, cap_args, site):
    return [sys.executable, '-IB', '-m', 'lerobot.scripts.lerobot_rollout', '--strategy.type=base',
            '--inference.type=sync', '--device=cpu', '--policy.path=' + str(policy_path),
            '--task=' + site['model']['task'], f"--fps={site['model']['fps']}", '--duration=0',
            '--interpolation_multiplier=1', '--return_to_initial_position=false', '--play_sounds=false',
            '--robot.type=so101_follower', '--robot.port=' + cfg['port'], '--robot.id=' + cfg['id'],
            '--robot.calibration_dir=' + cfg['calibration_dir'], '--robot.use_degrees=true',
            '--robot.disable_torque_on_disconnect=true', *cap_args,
            '--robot.cameras=' + json.dumps(cfg['cameras'])]


def run_once(argv):
    # Keep the child in the terminal's foreground process group: Ctrl-C reaches
    # native LeRobot too. Wait out a Ctrl-C rather than killing the child,
    # so native teardown (disconnect, torque release) still runs.
    with subprocess.Popen(argv, stdin=subprocess.DEVNULL) as child:
        while True:
            try:
                return child.wait()
            except KeyboardInterrupt:
                continue  # Wait for this child; never restart the rollout.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('shadow', 'move'))
    p.add_argument('--site', type=Path, default=DEFAULT_SITE)
    args = p.parse_args()
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
                      HF_DATASETS_OFFLINE='1', WANDB_MODE='disabled')
    site = load_site(args.site)
    moving = args.mode == 'move'
    if moving:
        policy, caps = site_config(site)  # before any camera/serial connection
        require(sys.stdin.isatty(), 'Motion needs an operator terminal')
    cfg = robot_settings(site)
    if moving:
        cap_args = native_cap_args(caps)
    from loongforge.evaluation.embodied.transport.client import PolicyClient
    with closing(PolicyClient(site['service']['host'], site['service']['port'], timeout=service_timeouts(site)[0])) as client:
        endpoint(client, site)
        state, images = capture(cfg)
        chunk = predict(client, state, images, site)
    if not moving:
        return 0
    for i, k in enumerate(JOINTS):
        bounds = policy['action_limits'][k + '.pos']
        if bounds is None:
            continue
        low, high = bounds
        require(low <= float(state[i]) <= high and float(chunk[:, i].min()) >= low
                and float(chunk[:, i].max()) <= high, 'Pose or preview outside confirmed range: ' + k)
    print('Next: NEW predictions, not replay of this preview. Native connect writes motor settings and '
          'enables torque. Disconnect requests torque off. Keep arm supported, space clear, and an '
          'independent stop at hand. No time limit or automatic success detection. Press Ctrl-C when the '
          'task is complete. Ctrl-C requests a stop; it may not interrupt a pending inference. '
          'Abort on an unexpected calibration prompt.')
    if input('At the arm, ready to stop, type MOVE to start: ') != 'MOVE':
        raise SystemExit('Cancelled before motion')
    with tempfile.TemporaryDirectory(dir=TOOL_ROOT.parent, prefix='validated_policy_') as d:
        policy_path = Path(d)
        (policy_path / 'config.json').write_text(json.dumps(policy))
        # Noninteractive base strategy needs no stdin. An unexpected calibration
        # prompt must get EOF, not an Enter keystroke that writes calibration.
        return run_once(native_argv(cfg, policy_path, cap_args, site))


if __name__ == '__main__':
    raise SystemExit(main())
