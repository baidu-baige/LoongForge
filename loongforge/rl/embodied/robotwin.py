# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Training optimizations for RLinf's synchronous RoboTwin Click Bell recipe."""

import logging
from functools import partial

from rlinf.envs.sim.robotwin import robotwin_env

from . import register as register_models


def register() -> None:
    register_models()
    robotwin_env.RoboTwinEnv = LoongForgeRoboTwinEnv


def _check_stable(check, lock):
    # SubEnv.reset holds the setup lock around setup_demo. Only the settling
    # steps use exclusively scene-local state. Reacquire before retries/cleanup.
    lock.release()
    try:
        return check()
    finally:
        lock.acquire()


class _TrainingSubEnv:
    """Keep the simulator's own thread pool, step ordering and retry logic."""

    def __init__(self, env, parallel, reuse):
        self.env = env
        self.parallel = parallel
        self.reuse = reuse
        self.terminal = None

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, env_seed=None):
        self.terminal = None
        if not self.parallel:
            return self.env.reset(env_seed=env_seed)
        task = self.env.task
        task.check_stable = partial(_check_stable, task.check_stable, self.env.global_lock)
        try:
            return self.env.reset(env_seed=env_seed)
        finally:
            del task.check_stable

    def step(self, actions):
        # Click Bell freezes physics after eval_success and repeats the same
        # sparse reward, termination flag and observation for the rest of the rollout.
        if self.terminal is not None:
            return self.terminal
        result = self.env.step(actions)
        if self.reuse and self.env.task.eval_success:
            self.terminal = result
        return result


class LoongForgeRoboTwinEnv(robotwin_env.RoboTwinEnv):
    def _init_env(self):
        super()._init_env()
        options = self.cfg.get("loongforge", {})
        if (
            not options
            or self.task_name != "click_bell"
            or self.cfg.get("is_eval", False)
            or self.cfg.get("enable_offload", False)
            or self.auto_reset
            or self.video_cfg.save_video
            or not self.skip_intermediate_renders
            or self.cfg.task_config.domain_randomization.random_light
        ):
            return

        parallel = options.get("parallel_reset", False)
        reuse = options.get("reuse_terminal_obs", False)
        self.venv.envs = [_TrainingSubEnv(env, parallel, reuse) for env in self.venv.envs]
        if parallel:
            self.venv.get_obs = self._parallel_obs
        logging.getLogger(__name__).info("RoboTwin parallel_reset=%s reuse_terminal_obs=%s", parallel, reuse)

    def _parallel_obs(self):
        return list(self.venv.env_thread_pool.map(lambda env: env.get_obs(), self.venv.envs))
