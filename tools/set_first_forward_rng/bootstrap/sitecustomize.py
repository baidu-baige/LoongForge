# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Install the hook when the target interpreter imports PyTorch."""

import importlib.abc
import importlib.machinery
import os
import sys

_SEED_ENV = "SHARED_FIRST_FORWARD_SEED"
_MODULE = "torch.nn.modules.module"


def _install_hook(module) -> None:
    base_seed = int(os.environ[_SEED_ENV])

    def seed_once(model, _args):
        import torch
        from torch.utils.data import get_worker_info

        if not model.training or not torch.is_grad_enabled() or get_worker_info() is not None:
            return

        import random

        import numpy as np

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
        else:
            rank = int(os.environ.get("RANK", "0"))
        seed = base_seed + rank
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        handle.remove()

        cls = type(model)
        print(
            f"[first-forward-rng] rank={rank} seed={seed} "
            f"module={cls.__module__}.{cls.__qualname__}",
            file=sys.stderr,
            flush=True,
        )

    handle = module.register_module_forward_pre_hook(seed_once)


class _TorchModuleLoader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        _install_hook(module)


class _TorchModuleFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = _TorchModuleLoader(spec.loader)
            sys.meta_path.remove(self)
        return spec


# Startup flow:
# sitecustomize.py is loaded
#     |-- torch.nn.modules.module is already imported
#     |       `-- install the forward hook immediately
#     `-- not imported yet
#             `-- insert _TorchModuleFinder into sys.meta_path
#                     `-- later import of torch.nn.modules.module
#                             |-- Finder wraps the original loader
#                             |-- Loader executes the original module
#                             `-- install the forward hook after module load

if _SEED_ENV in os.environ:
    if _MODULE in sys.modules:
        _install_hook(sys.modules[_MODULE])
    else:
        # Let earlier finders run normally and keep Torch imports out of
        # Python auxiliary processes that never use it.
        finder_index = sys.meta_path.index(importlib.machinery.PathFinder)
        sys.meta_path.insert(finder_index, _TorchModuleFinder())
