# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Optional synchronous LIBERO training optimizations for RLinf."""

import copy
import logging
import multiprocessing
from collections import deque
from functools import partial

import numpy as np
import torch
from rlinf.envs.sim.libero import libero_env, venv
from rlinf.envs.venv import BaseVectorEnv, CloudpickleWrapper, EnvWorker

from . import register as register_models


logger = logging.getLogger(__name__)


def register() -> None:
    """RLinf resolves the LIBERO class from this module on each environment creation."""
    register_models()
    libero_env.LiberoEnv = LoongForgeLiberoEnv


class _ChunkPipe:
    """Expand one request inside RLinf's simulator worker, including after reconfiguration."""

    def __init__(self, pipe, frames, compact):
        self.pipe = pipe
        self.frames = frames
        self.compact = compact
        self.pending = deque()
        self.results = []

    def close(self):
        self.pipe.close()

    def recv(self):
        if not self.pending:
            command, data = self.pipe.recv()
            if command == "prepare_reset":
                # RLinf seeds the new environment again before the hard reset.
                self.pending.extend([("reconfigure", data), ("seed", data["seed"]), ("reset", {})])
                return self.pending[0]
            if command != "chunk_step":
                return command, data
            self.pending.append(("set_camera_rendering", False))
            self.pending.extend(("step", action) for action in data[:-1])
            self.pending.append(("set_camera_rendering", True))
            self.pending.append(("step", data[-1]))
        return self.pending[0]

    def send(self, result):
        if not self.pending:
            self.pipe.send(result)
            return
        command, _ = self.pending.popleft()
        if command in ("reconfigure", "seed", "reset"):
            if not self.pending:
                self.pipe.send(None)
            return
        if command == "set_camera_rendering":
            return
        obs, reward, done, info = result
        if self.pending:
            obs = None if self.compact else obs.copy()
        elif self.frames:
            obs = obs.copy()
            for name, buffer in self.frames.items():
                image = obs.get(name)
                if isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.size == len(buffer):
                    np.copyto(np.frombuffer(buffer, np.uint8).reshape(image.shape), image)
                    obs[name] = image.shape
        self.results.append((obs, reward, done, info.copy()))
        if not self.pending:
            self.pipe.send(self.results)
            self.results.clear()


def _split_step_worker(parent, pipe, env_fn):
    """Share MuJoCo's position and velocity stages with OSC inside this worker."""
    import mujoco
    from robosuite.controllers.osc import OperationalSpaceController
    from robosuite.environments.base import MujocoEnv
    from robosuite.utils.binding_utils import MjSim

    original_step = MujocoEnv.step
    callbacks = (
        mujoco.get_mjcb_control,
        mujoco.get_mjcb_passive,
        mujoco.get_mjcb_sensor,
        mujoco.get_mjcb_contactfilter,
        mujoco.get_mjcb_act_dyn,
        mujoco.get_mjcb_act_gain,
        mujoco.get_mjcb_act_bias,
    )
    active = False

    def step(env, action):
        nonlocal active
        sim = env.sim
        if (
            type(sim) is not MjSim
            or len(env.robots) != 1
            or type(env.robots[0].controller) is not OperationalSpaceController
            or env.robots[0].controller.sim is not sim
            or sim.model._model.opt.integrator != mujoco.mjtIntegrator.mjINT_EULER
            or "forward" in vars(sim)
            or "step" in vars(sim)
            or any(get_callback() is not None for get_callback in callbacks)
        ):
            return original_step(env, action)

        if not active:
            logger.info("LoongForge LIBERO using split MuJoCo steps with OSC")
            active = True
        model, data = sim.model._model, sim.data._data
        prepared = False
        first = True

        def forward():
            nonlocal prepared
            # The policy step records force/torque sensors before control.
            if first:
                MjSim.forward(sim)
            elif not prepared:
                # The environment and OSC both call forward before applying torques.
                mujoco.mj_step1(model, data)
                prepared = True

        def advance():
            nonlocal first, prepared
            if prepared:
                mujoco.mj_step2(model, data)
                prepared = False
            else:
                MjSim.step(sim)
            first = False

        sim.forward = forward
        sim.step = advance
        try:
            return original_step(env, action)
        finally:
            del sim.forward, sim.step

    # RLinf recreates the environment on each reconfiguration in this process.
    MujocoEnv.step = step
    try:
        venv._worker(parent, pipe, env_fn)
    finally:
        MujocoEnv.step = original_step


class _ChunkWorker(venv.ReconfigureSubprocEnvWorker):
    """Use RLinf's worker loop with one private pair of RGB buffers per simulator."""

    def __init__(self, env_fn, frame_bytes, compact, split_step):
        ctx = multiprocessing.get_context("spawn")
        self.frames = {}
        if frame_bytes:
            self.frames = {name: ctx.RawArray("B", frame_bytes) for name in venv.LIBERO_CAMERA_OBS_NAMES}
        self.parent_remote, self.child_remote = ctx.Pipe()
        self.share_memory = False  # The generic gym observation-space buffer is unused.
        self.buffer = None
        pipe = _ChunkPipe(self.child_remote, self.frames, compact)
        args = (self.parent_remote, pipe, CloudpickleWrapper(env_fn))
        target = _split_step_worker if split_step else venv._worker
        self.process = ctx.Process(target=target, args=args, daemon=True)
        self.process.start()
        self.child_remote.close()
        EnvWorker.__init__(self, env_fn)

    def receive_chunk(self):
        results = self.parent_remote.recv()
        obs = results[-1][0]
        for name, buffer in self.frames.items():
            shape = obs.get(name)
            if isinstance(shape, tuple):
                # Detach before the next request can overwrite this frame.
                obs[name] = np.frombuffer(buffer, np.uint8).reshape(shape).copy()
        return results


class _LiberoVector(venv.ReconfigureSubprocEnv):
    def __init__(self, env_fns, cfg, batch_chunks):
        options = cfg.get("loongforge", {})
        self.parallel_reconfigure = options.get("parallel_reconfigure", True)
        self.parallel_init_state = options.get("parallel_init_state", True)
        self.settle_remaining = 0
        self.suspended_ids = None
        self.chunk = deque()
        self.spare = None
        self.prepared = None
        if not batch_chunks:
            super().__init__(env_fns)
            return
        params = cfg.init_params
        height, width = params.get("camera_heights"), params.get("camera_widths")
        frame_bytes = 0
        if options.get("shared_memory", True) and isinstance(height, int) and isinstance(width, int):
            frame_bytes = height * width * 3
        compact = options.get("compact_intermediate_obs", True)
        worker_fn = partial(
            _ChunkWorker, frame_bytes=frame_bytes, compact=compact, split_step=options.get("split_step", False)
        )
        BaseVectorEnv.__init__(self, env_fns, worker_fn)
        if (
            options.get("prefetch_reset", False)
            and len(env_fns) == 1
            and cfg.auto_reset
            and not cfg.use_ordered_reset_state_ids
            and cfg.init_params.get("hard_reset", True)
            and cfg.get("libero_variant", "standard") == "standard"
        ):
            self.spare = worker_fn(env_fns[0])

    def prepare_reset(self, params):
        if self.prepared == params:
            return
        self.finish_reset(None)
        self.spare.parent_remote.send(("prepare_reset", params))
        self.prepared = params

    def finish_reset(self, params):
        """Drain the single outstanding request and swap only on an exact match."""
        if self.prepared is None:
            return False
        expected, self.prepared = self.prepared, None
        self.spare.parent_remote.recv()
        if params != expected:
            return False
        self.workers[0], self.spare = self.spare, self.workers[0]
        return True

    def close(self):
        try:
            if self.spare is not None:
                try:
                    self.finish_reset(None)
                finally:
                    self.spare.close()
        finally:
            super().close()

    def _parallel_request(self, command, payloads, ids):
        self._assert_is_not_closed()
        requests = list(zip(self._wrap_id(ids), payloads, strict=True))
        for index, payload in requests:
            self.workers[index].parent_remote.send((command, payload))
        return [self.workers[index].parent_remote.recv() for index, _ in requests]

    def reconfigure_env_fns(self, env_fns, id=None):
        if not self.parallel_reconfigure:
            return super().reconfigure_env_fns(env_fns, id)
        self._parallel_request("reconfigure", env_fns, id)

    def set_init_state(self, init_state=None, id=None, **kwargs):
        if not self.parallel_init_state:
            return super().set_init_state(init_state, id, **kwargs)
        return np.stack(self._parallel_request("set_init_state", init_state, id))

    def submit_chunk(self, actions):
        self._assert_is_not_closed()
        if len(actions) != self.env_num:
            raise ValueError(f"Expected actions for {self.env_num} simulators, got {len(actions)}.")
        for worker, sequence in zip(self.workers, actions, strict=True):
            worker.parent_remote.send(("chunk_step", sequence))
        results = [worker.receive_chunk() for worker in self.workers]
        self.chunk.extend(zip(*results, strict=True))

    def set_camera_rendering(self, enabled, id=None):
        # Batched commands already toggle both cameras inside each simulator.
        if not self.chunk:
            super().set_camera_rendering(enabled, id)

    def step(self, action, id=None):
        if self.chunk:
            results = self.chunk.popleft()
            for index, result in enumerate(results):
                result[-1]["env_id"] = index
            return tuple(np.stack(field) for field in zip(*results, strict=True))
        if self.settle_remaining:
            self.settle_remaining -= 1
            if self.settle_remaining == 0:
                self.restore_cameras()
            elif self.suspended_ids is None:
                self.suspended_ids = self._wrap_id(id)
                self.set_camera_rendering(False, self.suspended_ids)
        return super().step(action, id)

    def restore_cameras(self):
        if self.suspended_ids is not None:
            self.set_camera_rendering(True, self.suspended_ids)
            self.suspended_ids = None
        self.settle_remaining = 0


class LoongForgeLiberoEnv(libero_env.LiberoEnv):
    """Keep RLinf's episode accounting, masks and auto-reset logic on the parent."""

    def _init_env(self):
        self._batch_chunks = False
        self._settle_steps = 0
        if self.is_eval or self.is_libero_mem or libero_env.get_libero_type() in ("pro", "plus"):
            return super()._init_env()
        options = self.cfg.get("loongforge", {})
        self._batch_chunks = self.skip_intermediate_renders and options.get("chunk_step", True)
        if options.get("reset_last_frame_only", True):
            self._settle_steps = int(self.cfg.get("num_steps_wait", 15))
        self.env = _LiberoVector(self.get_env_fns(), self.cfg, self._batch_chunks)
        if self.seed_offset == 0:
            logger.info(
                "LoongForge LIBERO chunk_step=%s shared_cameras=%d settle_steps=%d prefetch_reset=%s",
                self._batch_chunks,
                len(getattr(self.env.workers[0], "frames", {})),
                self._settle_steps,
                self.env.spare is not None,
            )

    def update_reset_state_ids(self):
        super().update_reset_state_ids()
        # A rollout boundary can advance the generator mid-episode.
        self._refresh_preview = True

    def _prefetch_reset(self):
        if self.env.prepared is not None and not self._refresh_preview:
            return
        # Sample only on a private copy. The real trial is selected at reset.
        preview = copy.copy(self)
        preview._generator = copy.deepcopy(self._generator)
        preview.update_reset_state_ids()
        preview._init_task_and_trial_ids()
        self.env.prepare_reset(preview.get_env_fn_params()[0])
        self._refresh_preview = False

    def _reconfigure(self, reset_state_ids, env_idx):
        if self._batch_chunks and self.env.prepared is not None and list(env_idx) == [0]:
            self.task_ids, self.trial_ids = self._get_task_and_trial_ids_from_reset_state_ids(reset_state_ids)
            params = self.get_env_fn_params(env_idx)[0]
            if self.env.finish_reset(params):
                self.env.set_init_state(init_state=self._get_reset_states(env_idx), id=env_idx)
                return
        return super()._reconfigure(reset_state_ids, env_idx)

    def reset(self, env_idx=None, reset_state_ids=None):
        if self._settle_steps <= 1:
            return super().reset(env_idx, reset_state_ids)
        self.env.settle_remaining = self._settle_steps
        try:
            return super().reset(env_idx, reset_state_ids)
        finally:
            self.env.restore_cameras()

    def chunk_step(self, chunk_actions):
        if not self._batch_chunks or chunk_actions.shape[1] <= 1:
            return super().chunk_step(chunk_actions)
        if self.env.spare is not None:
            self._prefetch_reset()
        if isinstance(chunk_actions, torch.Tensor):
            chunk_actions = chunk_actions.detach().cpu().numpy()
        try:
            self.env.submit_chunk(chunk_actions)
            return super().chunk_step(chunk_actions)
        finally:
            self.env.chunk.clear()
