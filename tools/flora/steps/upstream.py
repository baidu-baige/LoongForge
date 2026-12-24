# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility boundary around the external FLORA checkout.

The verified upstream commit, file locations, module names, the annotation
functions this adapter calls, and the GPU preconditions of both runtimes are
declared here; `doctor` checks them.  Annotation modules are imported in-process and returned as a
namespace; the Rewarder is run as the subprocess modules in REWARDER_MODULES.
An upstream update should be diagnosed here first.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Mapping

from steps.config import WorkspaceConfig


# The NVlabs/Flora commit this adapter was verified against (README "Requirements").
# The adapter calls internal upstream functions, so another commit is rejected.
VERIFIED_UPSTREAM_COMMIT = "8a75bf46f9181848ba8c022bcef40eb69e3d5a05"

REQUIRED_ANNOTATION_SIGNATURES = {
    "segment": ("videos", "pool", "session", "instruction", "progress"),
    "caption_single": ("videos", "segments", "profile", "session", "instruction", "progress"),
    "caption_three": ("videos", "segments", "session", "instruction", "progress", "profile"),
}

REWARDER_MODULES = {
    "outcome": "rewarder.batch_utils.terminal_reward",
    "dense": "rewarder.batch_utils.dense_reward",
}

OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}

# Upstream ``models.ready()`` requires CUDA and >= 75 GiB of GPU memory in
# total, but ``Session.load`` does not call it and downloads about 130 GB
# first.  ready() also requires HF_TOKEN, which upstream AGENTS.md documents
# as optional, so only the hardware condition is checked here.
MIN_ANNOTATION_GPU_TOTAL_GIB = 75
# Upstream puts TempSeg whole on cuda:0 and spreads the Captioner over every
# visible GPU with a budget of total memory minus 12 GiB per device
# (captioner/batch_utils/models.py), so it assumes each visible GPU is idle.
# A GPU with less free memory than that budget is shared with another job.
UPSTREAM_GPU_RESERVE_GIB = 12

# Upstream Rewarder downloads the 56 GB checkpoint before vLLM checks the GPU,
# and vLLM refuses to start when free memory is below
# --gpu-memory-utilization * total.  The probe checks the same condition with
# upstream's own default.
_REWARDER_GPU_PROBE = """
import json, sys
import torch
sys.path.insert(0, sys.argv[1])
from rewarder.batch_utils.engine import base_parser
need = base_parser("probe").get_default("gpu_memory_utilization")
if not torch.cuda.is_available():
    print(json.dumps({"error": "no GPU is visible"}))
else:
    free, total = torch.cuda.mem_get_info(0)
    print(json.dumps({"free_gib": free / 2**30, "need_gib": need * total / 2**30}))
"""


class UpstreamCompatibilityError(RuntimeError):
    """The external FLORA checkout no longer provides what this adapter calls."""


def check_annotation_gpu() -> None:
    """Raise RuntimeError unless the visible GPUs match upstream's model placement.

    Every visible GPU needs at least its total memory minus
    ``UPSTREAM_GPU_RESERVE_GIB`` free, and the visible GPUs together at least
    ``MIN_ANNOTATION_GPU_TOTAL_GIB`` of memory.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "FLORA annotation needs CUDA; no GPU is visible (check CUDA_VISIBLE_DEVICES)"
        )
    gib = 1024**3
    memory = [torch.cuda.mem_get_info(index) for index in range(torch.cuda.device_count())]
    shared = [
        f"cuda:{index} has {free / gib:.1f} of {total / gib:.1f} GiB free"
        for index, (free, total) in enumerate(memory)
        if free < total - UPSTREAM_GPU_RESERVE_GIB * gib
    ]
    if shared:
        raise RuntimeError(
            "FLORA annotation needs whole GPUs (upstream may use each visible GPU up to its total "
            f"memory minus {UPSTREAM_GPU_RESERVE_GIB} GiB), but " + "; ".join(shared)
            + "; set CUDA_VISIBLE_DEVICES to idle GPUs"
        )
    total_gib = sum(total for _, total in memory) / gib
    if total_gib < MIN_ANNOTATION_GPU_TOTAL_GIB:
        raise RuntimeError(
            f"FLORA annotation needs >= {MIN_ANNOTATION_GPU_TOTAL_GIB} GiB of GPU memory across "
            f"visible GPUs, found {total_gib:.1f} GiB"
        )


def check_rewarder_gpu(config: WorkspaceConfig, env: dict[str, str]) -> None:
    """Raise RuntimeError when the GPU selected by ``env`` cannot start upstream vLLM.

    Args:
        config: Supplies the Rewarder interpreter and upstream checkout.
        env: Environment of the shard process, including CUDA_VISIBLE_DEVICES.
    """
    devices = env.get("CUDA_VISIBLE_DEVICES", "<all>")
    status = _run_probe(config.rewarder_python, _REWARDER_GPU_PROBE, config.upstream_repo, env, timeout=120)
    if not status.get("ok"):
        raise RuntimeError(f"Rewarder GPU probe failed (CUDA_VISIBLE_DEVICES={devices}): {status.get('error')}")
    if status.get("error"):
        raise RuntimeError(f"Rewarder needs a GPU (CUDA_VISIBLE_DEVICES={devices}): {status.get('error')}")
    free_gib, need_gib = status.get("free_gib"), status.get("need_gib")
    if not all(type(value) in (int, float) for value in (free_gib, need_gib)):
        raise RuntimeError(f"Rewarder GPU probe failed (CUDA_VISIBLE_DEVICES={devices}): unexpected output {status}")
    if free_gib < need_gib:
        raise RuntimeError(
            f"Rewarder needs {need_gib:.1f} GiB free on CUDA_VISIBLE_DEVICES={devices}, found {free_gib:.1f} GiB"
        )


@dataclass(frozen=True)
class UpstreamStatus:
    """Result of `doctor`: probe details per runtime and the errors that make it fail."""

    ok: bool
    repo: str
    commit: str | None
    files: dict[str, bool]
    annotation: dict[str, Any]
    rewarder: dict[str, Any]
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable copy for ``doctor --json``."""
        return {
            "ok": self.ok,
            "repo": self.repo,
            "commit": self.commit,
            "files": self.files,
            "annotation": self.annotation,
            "rewarder": self.rewarder,
            "errors": list(self.errors),
        }


def runtime_env(config: WorkspaceConfig, base: Mapping[str, str]) -> dict[str, str]:
    """Return ``base`` plus the model-cache and offline variables both upstream runtimes read.

    Args:
        config: Supplies the model cache and offline switch.
        base: Environment to extend; it is copied, not modified.
    """
    env = dict(base)
    if config.model_cache is not None:
        env["FLORA_MODEL_CACHE"] = str(config.model_cache)
    if config.offline:
        env.update(OFFLINE_ENV)
    return env


def configure_runtime_environment(config: WorkspaceConfig) -> None:
    """Export the variables upstream annotation reads at import and load time."""
    os.environ.update(runtime_env(config, {}))


def _git(repo: Path, *args: str) -> str:
    """Run a read-only git command in ``repo``; raise UpstreamCompatibilityError on failure."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False, timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise UpstreamCompatibilityError(f"cannot run git in {repo}: {exc}") from exc
    if result.returncode != 0:
        raise UpstreamCompatibilityError(f"git {' '.join(args)} failed in {repo}: {result.stderr.strip()}")
    return result.stdout.strip()


def check_upstream_commit(config: WorkspaceConfig) -> str:
    """Return the upstream commit; raise UpstreamCompatibilityError unless it is the verified, unmodified one."""
    repo = config.upstream_repo
    if not (repo / ".git").exists():
        raise UpstreamCompatibilityError(
            f"{repo} is not a git checkout; clone NVlabs/Flora at {VERIFIED_UPSTREAM_COMMIT} (README)"
        )
    commit = _git(repo, "rev-parse", "HEAD")
    if commit != VERIFIED_UPSTREAM_COMMIT:
        raise UpstreamCompatibilityError(
            f"upstream checkout is at {commit}, but this adapter is verified with {VERIFIED_UPSTREAM_COMMIT}; "
            f"run `git -C {repo} checkout {VERIFIED_UPSTREAM_COMMIT}`"
        )
    # Untracked files (the two venvs) are allowed; edits to tracked upstream files are not.
    if _git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise UpstreamCompatibilityError(f"upstream checkout {repo} has local modifications to tracked files")
    return commit


def _check_annotation_files(config: WorkspaceConfig) -> dict[str, bool]:
    root = config.upstream_annotation_root / "batch_utils"
    names = ("api.py", "pipeline.py", "media.py", "models.py", "config.py", "preprocessing.py")
    return {name: (root / name).is_file() for name in names}


def _check_rewarder_files(config: WorkspaceConfig) -> dict[str, bool]:
    root = config.upstream_repo / "rewarder" / "batch_utils"
    names = ("terminal_reward.py", "dense_reward.py", "core.py", "engine.py")
    return {name: (root / name).is_file() for name in names}


def _annotation_probe_script() -> str:
    """Return code that reports the upstream annotation API from inside its venv."""
    return f"""
import inspect, json, sys
sys.path.insert(0, sys.argv[1])
from batch_utils import pipeline, api, media, models, config
names = {sorted(REQUIRED_ANNOTATION_SIGNATURES)!r}
params = {{
    name: list(inspect.signature(getattr(pipeline, name)).parameters)
    for name in names if hasattr(pipeline, name)
}}
print(json.dumps({{
    "module": "batch_utils",
    "prefix": sys.prefix,
    "executable": sys.executable,
    "parameters": params,
    "has_input_resolver": hasattr(getattr(api, "DataEnginePipeline", None), "_inputs"),
    "has_session": hasattr(models, "Session"),
}}))
"""


def _rewarder_probe_script() -> str:
    """Return code that imports the upstream Rewarder modules from inside its venv."""
    return f"""
import importlib, json, sys
sys.path.insert(0, sys.argv[1])
for name in {sorted(REWARDER_MODULES.values())!r}:
    importlib.import_module(name)
print(json.dumps({{
    "module": "rewarder.batch_utils",
    "imports": "ok",
    "prefix": sys.prefix,
    "executable": sys.executable,
}}))
"""


def _run_probe(
    python: Path, script: str, import_root: Path, env: Mapping[str, str], *, timeout: float = 45
) -> dict[str, Any]:
    """Run a probe script with ``python`` and return its JSON report plus ``ok``."""
    if not python.is_file():
        return {"ok": False, "error": f"interpreter not found: {python}"}
    try:
        result = subprocess.run(
            [str(python), "-B", "-c", script, str(import_root)],
            capture_output=True, text=True, timeout=timeout, env=env, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": str(exc)}
    if result.returncode != 0:
        return {
            "ok": False,
            "error": (result.stderr or result.stdout).strip()[-2000:],
        }
    try:
        payload = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        return {"ok": False, "error": f"invalid probe output: {exc}; {result.stdout[-500:]}"}
    if not isinstance(payload, dict):
        return {"ok": False, "error": f"invalid probe output: {result.stdout[-500:]}"}
    return {"ok": True, **payload}


def _annotation_api_problem(
    parameters: dict[str, list[str]], has_input_resolver: bool, has_session: bool
) -> str | None:
    """Describe the first upstream annotation symbol this adapter can no longer call."""
    for name, required in REQUIRED_ANNOTATION_SIGNATURES.items():
        if name not in parameters:
            return f"missing upstream function pipeline.{name}"
        missing = [parameter for parameter in required if parameter not in parameters[name]]
        if missing:
            return f"pipeline.{name} no longer accepts {missing}: {parameters[name]}"
    if not has_input_resolver:
        return "missing upstream api.DataEnginePipeline._inputs"
    if not has_session:
        return "missing upstream models.Session"
    return None


def doctor(config: WorkspaceConfig) -> UpstreamStatus:
    """Check the upstream checkout and both interpreters without loading any model."""
    errors: list[str] = []
    files = {
        **{f"captioner/batch_utils/{k}": v for k, v in _check_annotation_files(config).items()},
        **{f"rewarder/batch_utils/{k}": v for k, v in _check_rewarder_files(config).items()},
        "captioner/infer.py": (config.upstream_annotation_root / "infer.py").is_file(),
    }
    missing = [name for name, present in files.items() if not present]
    if missing:
        errors.append("missing upstream assets: " + ", ".join(missing))
    commit = None
    try:
        commit = check_upstream_commit(config)
    except UpstreamCompatibilityError as exc:
        errors.append(str(exc))
    env = runtime_env(config, os.environ)
    env["PYTHONPATH"] = str(config.upstream_repo)

    annotation = _run_probe(
        config.annotation_python,
        _annotation_probe_script(),
        config.upstream_annotation_root,
        env,
    )
    if annotation.get("ok"):
        problem = _annotation_api_problem(
            annotation.get("parameters", {}),
            bool(annotation.get("has_input_resolver")),
            bool(annotation.get("has_session")),
        )
        if problem:
            annotation["ok"] = False
            annotation["error"] = problem
    if not annotation.get("ok"):
        errors.append("annotation runtime: " + str(annotation.get("error", "probe failed")))

    rewarder = _run_probe(
        config.rewarder_python,
        _rewarder_probe_script(),
        config.upstream_repo,
        env,
    )
    if not rewarder.get("ok"):
        errors.append("rewarder runtime: " + str(rewarder.get("error", "probe failed")))

    annotation_prefix = annotation.get("prefix")
    rewarder_prefix = rewarder.get("prefix")
    if annotation_prefix and annotation_prefix == rewarder_prefix:
        errors.append(
            "annotation and rewarder must use separate environments "
            f"(both resolved to sys.prefix={annotation_prefix}; "
            "upstream pins incompatible PyTorch/vLLM builds)"
        )
    return UpstreamStatus(
        ok=not errors,
        repo=str(config.upstream_repo),
        commit=commit,
        files=files,
        annotation=annotation,
        rewarder=rewarder,
        errors=tuple(errors),
    )


def load_annotation_modules(config: WorkspaceConfig) -> SimpleNamespace:
    """Import the tested annotation API inside the annotation environment."""
    root = config.upstream_annotation_root
    missing = [name for name, present in _check_annotation_files(config).items() if not present]
    if missing:
        raise UpstreamCompatibilityError(
            f"FLORA annotation checkout {root / 'batch_utils'} is incomplete; missing: " + ", ".join(missing)
        )
    check_upstream_commit(config)
    configure_runtime_environment(config)
    # Keep the upstream checkout unmodified: no __pycache__ under it.  This
    # stays set for the process because Session.load imports upstream vendor
    # modules lazily, long after this function returns.
    sys.dont_write_bytecode = True
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    pipeline = importlib.import_module("batch_utils.pipeline")
    api = importlib.import_module("batch_utils.api")
    media = importlib.import_module("batch_utils.media")
    models = importlib.import_module("batch_utils.models")
    config_module = importlib.import_module("batch_utils.config")
    parameters = {
        name: list(inspect.signature(getattr(pipeline, name)).parameters)
        for name in REQUIRED_ANNOTATION_SIGNATURES
        if hasattr(pipeline, name)
    }
    problem = _annotation_api_problem(
        parameters,
        hasattr(getattr(api, "DataEnginePipeline", None), "_inputs"),
        hasattr(models, "Session"),
    )
    if problem:
        raise UpstreamCompatibilityError(f"{problem}; run `cli.py doctor`")
    return SimpleNamespace(
        root=root,
        pipeline=pipeline,
        api=api,
        media=media,
        models=models,
        config=config_module,
    )
