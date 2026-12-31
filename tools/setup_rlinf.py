# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Install the RLinf checkout pinned by LoongForge, or locate it for a launcher."""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = {"pi05": "libero", "gr00t_n1_7": "libero", "lingbot_vla_v2": "robotwin"}
LAUNCHER = "examples/embodiment/run_embodiment.sh"


def read_config() -> tuple[dict, list[str]]:
    try:
        import tomllib
    except ImportError:  # Python 3.10
        try:
            import tomli as tomllib
        except ImportError:
            # The bootstrap interpreter may only have pip before the first install.
            from pip._vendor import tomli as tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    config = project["tool"]["loongforge"]["rlinf"]
    if not re.fullmatch(r"[0-9a-f]{40}", config["commit"]):
        raise ValueError("Set tool.loongforge.rlinf.commit to a full Git commit SHA in pyproject.toml.")
    return config, project["project"]["optional-dependencies"]["gpu"]


def libero_requirements(gpu: list[str]) -> list[str]:
    """Use LoongForge's GPU model dependencies alongside RLinf's simulator and Ray stack."""
    packages = (
        "transformers", "tokenizers", "sentencepiece", "peft", "accelerate", "huggingface_hub",
        "safetensors", "diffusers", "albumentations", "opencv-python-headless", "av", "dm-tree", "draccus",
    )
    requirements = {re.split(r"[<>=!~\s]", spec, maxsplit=1)[0]: spec for spec in gpu}
    return [requirements[name] for name in packages]


def docker_version(argument: str) -> str:
    dockerfile = (ROOT / "docker/Dockerfile").read_text(encoding="utf-8")
    match = re.search(rf"""^ARG {argument}=["']?v?([\w.]+)["']?$""", dockerfile, re.MULTILINE)
    if not match:
        raise ValueError(f"Missing or invalid {argument} in docker/Dockerfile.")
    return match[1]


def verify_checkout(path: Path, commit: str, *, strict: bool) -> None:
    if not (path / LAUNCHER).is_file() or not (path / "rlinf").is_dir():
        raise ValueError(f"Missing RLinf source at {path}. Run python tools/setup_rlinf.py or set RLINF_ROOT.")

    # A deployment image can contain an exported source tree without Git metadata.
    if not (path / ".git").exists() or not shutil.which("git"):
        problem = f"Cannot verify the RLinf commit at {path} without Git and .git metadata."
    else:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
        if head != commit:
            problem = f"RLinf at {path} is at {head}, expected {commit}."
        else:
            files = ("rlinf", "examples/embodiment", "pyproject.toml", "requirements/embodied", "requirements/install.sh")
            changes = subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no", "--", *files], cwd=path, text=True,
            )
            if not changes:
                return
            problem = f"RLinf at {path} has local changes to the training or installation files."
    if strict:
        raise ValueError(f"{problem} Use --rlinf-root with a clean checkout or a new directory.")
    print(f"Warning: {problem}", file=sys.stderr)


def clone_source(path: Path, repository: str, commit: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete checkout. A failed fetch leaves the destination free for retries.
    with TemporaryDirectory(dir=path.parent, prefix=".rlinf-") as staging:
        source = Path(staging) / "RLinf"
        subprocess.run(["git", "clone", "--no-checkout", "--", repository, source], check=True)
        subprocess.run(["git", "checkout", "--detach", commit], cwd=source, check=True)
        verify_checkout(source, commit, strict=True)
        try:
            source.rename(path)
        except OSError:
            # Another installer may have published its checkout while we were cloning.
            if not path.is_dir():
                raise


def install_model(path: Path, model: str, gpu: list[str]) -> None:
    """Share the LIBERO runtime between π0.5 and GR00T N1.7."""
    if not shutil.which("uv"):
        raise ValueError("Install uv before setting up a model environment.")
    simulator = ENVIRONMENTS[model]
    name = "libero" if simulator == "libero" else model
    venv = path / f".venv-loongforge-{name}"
    command = ["bash", "requirements/install.sh", "embodied", "--venv", str(venv), "--no-root", "--env", simulator]
    install = ["uv", "pip", "install", "--python", str(venv / "bin/python")]
    install_groups = []
    if simulator == "libero":
        # LeRobot needs Python 3.12 or newer. RLinf defaults to 3.11.
        command.extend(["--python", (ROOT / ".python-version").read_text(encoding="utf-8").strip()])
        install_groups.append(libero_requirements(gpu))
        # LeRobot's transitive pins would replace the selected Torch and Diffusers versions.
        install_groups.append(["--no-deps", "lerobot==" + docker_version("LEROBOT_VERSION")])
        # RLinf's uv sync removes extra packages. Restore GR00T on subsequent π0.5 installs too.
        if model == "gr00t_n1_7" or any(venv.glob("lib/python*/site-packages/gr00t_n1_7_op")):
            flash_attn = "flash-attn==" + docker_version("FLASH_ATTN_VERSION")
            install_groups.append(["--no-build-isolation", flash_attn, str(ROOT / "ops/cuda_source/gr00t_n1_7_op")])
    else:
        command.extend(["--model", "lingbotvlav2"])

    subprocess.run(command, cwd=path, check=True)
    for args in install_groups:
        subprocess.run([*install, *args], check=True)
    subprocess.run([*install, "--no-deps", "-e", ROOT], check=True)
    print(f"Activate with: source {shlex.quote(str(venv / 'bin/activate'))}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="By default, install RLinf editable with --no-deps in the current Python environment.",
    )
    parser.add_argument("--rlinf-root", type=Path, help="Override RLINF_ROOT and the configured checkout directory.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--source-only", action="store_true", help="Only fetch and verify the pinned source.")
    modes.add_argument("--check", action="store_true", help="Check the selected source and commit without installing.")
    modes.add_argument("--print-root", action="store_true", help="Resolve the source directory for training.")
    modes.add_argument("--model", choices=ENVIRONMENTS, help="Install a model-specific RLinf environment.")
    parser.add_argument("--env", choices=("libero", "robotwin"), help="Simulator (defaults to the model's recipe).")
    args = parser.parse_args()
    if args.env and args.env != ENVIRONMENTS.get(args.model):
        parser.error("--env requires a matching --model: pi05/libero, gr00t_n1_7/libero or lingbot_vla_v2/robotwin")

    config, gpu = read_config()
    commit = config["commit"]
    override = args.rlinf_root or os.environ.get("RLINF_ROOT")
    default_path = ROOT / config["source_dir"]
    path = Path(override or default_path).expanduser().resolve()
    if args.print_root or args.check:
        if not override and not path.exists() and (ROOT.parent / "RLinf").is_dir():
            path = ROOT.parent / "RLinf"
        managed = not override and path == default_path.resolve() and (path / ".git").exists()
        verify_checkout(path, commit, strict=args.check or managed)
        print(path if args.print_root else f"RLinf {commit} at {path}")
        return

    if not path.exists():
        clone_source(path, config["repository"], commit)
    if not (path / LAUNCHER).is_file():
        raise ValueError(f"{path} already exists and lacks {LAUNCHER}. Choose a new --rlinf-root.")
    # RLinf's installer temporarily edits its own pyproject.toml during dependency resolution.
    with (path / LAUNCHER).open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        verify_checkout(path, commit, strict=True)
        print(f"RLinf {commit} at {path}", flush=True)
        if args.source_only:
            return
        if args.model:
            install_model(path, args.model, gpu)
        else:
            install = [sys.executable, "-m", "pip", "install"]
            if shutil.which("uv"):
                install = ["uv", "pip", "install", "--python", sys.executable]
            subprocess.run([*install, "--no-deps", "-e", path], check=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ModuleNotFoundError, subprocess.CalledProcessError) as error:
        sys.exit(f"RLinf setup failed: {error}")
