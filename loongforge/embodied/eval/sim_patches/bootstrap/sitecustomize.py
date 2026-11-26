# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Interpreter bootstrap for the RoboDojo sim-patch switches.

Python imports a top-level ``sitecustomize`` at startup, so putting *this directory* on
``PYTHONPATH`` runs the patches' installer before RoboDojo's ``main.py`` -- early enough to
reach PhysX settings and the env classes -- without touching the RoboDojo checkout or its
command line. The runner adds the directory only when ``benchmark.sim_patches`` is set.

Nothing happens unless ``LOONGFORGE_ROBODOJO_SIM_PATCHES`` names at least one patch, because
the same ``PYTHONPATH`` also reaches the small ``python3 -c`` helpers in ``eval_policy.sh``.
Any other ``sitecustomize`` further along ``sys.path`` still runs: Python imports only the
first one it finds, so this module loads the next one itself.
"""

import importlib.machinery
import importlib.util
import os
import sys


def _chain_to_other_sitecustomize():
    """Import the next ``sitecustomize`` on ``sys.path``; Python only imports the first."""
    here = os.path.dirname(os.path.abspath(__file__))
    rest = [entry for entry in sys.path if os.path.abspath(entry or os.curdir) != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is None or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    sys.modules["sitecustomize_chained"] = module
    spec.loader.exec_module(module)


def _install():
    """Arm the patches named in the environment; a failure must stop the run, not warn."""
    if not os.environ.get("LOONGFORGE_ROBODOJO_SIM_PATCHES", "").strip():
        return
    from loongforge.embodied.eval.sim_patches import install_from_env

    install_from_env()


_chain_to_other_sitecustomize()
_install()
