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


def policy_template(site):
    policy = json.loads((Path(site['_root']) / 'configs/policies/loongforge_pick30_policy/config.json').read_text())
    policy.update(
        host=site['service']['host'], port=site['service']['port'],
        expected_checkpoint_sha256=site['model']['checkpoint_sha256'],
        # The local model may compute past any small deadline on first call;
        # infer has no reply timeout, reset keeps a bounded one.
        use_infer_timeout=False, request_timeout_s=3.0,
    )
    return policy


def site_config(site):
    from lerobot_policy_loongforge.contract import validate_config
    policy = policy_template(site)
    limits = site.get('limits') or {}
    policy['action_limits'].update(limits.get('action_limits') or {})
    validate_config(policy, deployment_ready=True)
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
    require(cfg['type'] == 'so101_follower' and cfg['id'] == 'cube_follower' and cfg['use_degrees'] is True
            and list(cfg['cameras']) == ['front', 'wrist'], 'Unexpected SO101 hardware configuration')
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
        images = [obs[k].copy() for k in ('front', 'wrist')]
    require(np.isfinite(state).all() and 0 <= state[-1] <= 100, 'Invalid joint observation')
    front = cfg['cameras']['front']
    require(all(a.shape == (front['height'], front['width'], 3) and a.dtype == np.uint8 for a in images),
            'Unexpected camera image')
    return state, images


def endpoint(client, site):
    meta = client.metadata
    expected = dict(model_type='pi05', model_device=site['model']['device'],
                    checkpoint_sha256=site['model']['checkpoint_sha256'],
                    action_dim=6, action_horizon=site['model']['action_horizon'], random_init=False)
    require(all(meta.get(k) == v for k, v in expected.items()), 'Wrong local model/service')
    require(client.ping(timeout=5).get('ok') is True, 'Local service ping failed')


def predict(client, state, images, site):
    import numpy as np
    model = site['model']
    prefix = f"loongforge-pi05-{model['name'].removeprefix('pi05_')}"
    episode = 'shadow-' + uuid4().hex
    # Inspect one whole chunk; no cache and no action dispatch. This episode is never reused for movement.
    # The preview is the designated cold-start warmup: budget well past observed
    # cold/warm MPS latencies (up to ~60s under load), so a slow first reply is
    # reported, not mistaken for a dead service.
    reply = client.request('infer', dict(images=images, state=state, instructions=[model['task']],
                           episode_id=episode, episode_step=0, return_action_chunk=True,
                           disable_action_cache=True), timeout=180)
    require(reply.get('ok') is True and reply.get('type') == 'inference_result',
            f"Inference failed: {reply.get('error')}")
    data = reply['data']
    require(data['request_id'] == f'{prefix}-{episode}-0', 'Wrong prediction identity')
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
    with closing(PolicyClient(site['service']['host'], site['service']['port'], timeout=5)) as client:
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
          'cube is picked up. Ctrl-C requests a stop; it may not interrupt a pending inference. '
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
