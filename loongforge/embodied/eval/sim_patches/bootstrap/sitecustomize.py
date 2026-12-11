# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Interpreter bootstrap for the RoboDojo sim-patch switches.

Python imports a top-level ``sitecustomize`` at startup, so putting *this directory* on
``PYTHONPATH`` runs the patches' installer before RoboDojo's ``main.py`` -- early enough to
reach PhysX settings and the env classes -- without touching the RoboDojo checkout or its
command line. The runner adds the directory whenever at least one patch is armed; the
hardware-independent patches are armed by default.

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
    """Arm the patches named in the environment, or kill the process.

    ``site`` runs this module inside a ``try/except`` and only prints "Error in
    sitecustomize" before carrying on, so raising here would leave the run going with the
    switch on and the patch missing -- the measurement would then be noise presented as a
    gain. The only way to make the failure loud is to leave: print the traceback and
    ``os._exit``, which ``site`` cannot swallow.
    """
    if not os.environ.get("LOONGFORGE_ROBODOJO_SIM_PATCHES", "").strip():
        return
    try:
        from loongforge.embodied.eval.sim_patches import install_from_env

        install_from_env()
    except BaseException:  # noqa: BLE001  (including SystemExit: nothing may be swallowed)
        import traceback

        traceback.print_exc()
        sys.stderr.write(
            "[loongforge sim patch] could not arm "
            f"{os.environ['LOONGFORGE_ROBODOJO_SIM_PATCHES']!r}; stopping this sim process so "
            "the round is not scored as if the patch had been applied\n"
        )
        sys.stderr.flush()
        os._exit(3)


_chain_to_other_sitecustomize()
_install()
