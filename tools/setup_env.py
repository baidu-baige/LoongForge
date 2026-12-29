# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Setup LoongForge environment — TransformerEngine only.

This script handles cloning, patching, and building TransformerEngine.
For Megatron-LM, use: git clone --recurse-submodules
For LoongForge itself, use: uv pip install -e ".[gpu]"
"""
import os
import subprocess
import sys
import argparse
from pathlib import Path


def run_command(command, cwd=None, shell=True, check=True, env=None):
    """Run a shell command."""
    print(f"Running: {command} in {cwd if cwd else os.getcwd()}")
    try:
        subprocess.check_call(command, cwd=cwd, shell=shell, env=env)
        return True
    except subprocess.CalledProcessError:
        if check:
            print(f"Error executing command: {command}")
            sys.exit(1)
        return False


def main():
    """main process"""
    parser = argparse.ArgumentParser(
        description="Setup TransformerEngine for LoongForge.")
    parser.add_argument("--te-tag", required=True,
                        help="Tag for TransformerEngine (e.g., v2.9)")
    parser.add_argument("--workspace", default=None,
                        help="Directory where TransformerEngine will be cloned "
                             "(default: parent of the LoongForge repository)")

    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    workspace = Path(args.workspace).resolve() if args.workspace else repo_root.parent
    # Preserve the previous behavior when --workspace points at the repo itself.
    if workspace == repo_root:
        workspace = repo_root.parent
    te_path = workspace / "TransformerEngine"
    omni_path = repo_root

    print(f"Workspace              : {workspace}")
    print(f"TransformerEngine Path : {te_path}")
    print(f"LoongForge Path        : {omni_path}")

    # 1. Clone TransformerEngine from upstream
    print("\n[1/3] Setting up TransformerEngine...")
    if not os.path.exists(te_path):
        run_command(
            f"git clone https://github.com/NVIDIA/TransformerEngine.git {te_path}")
    else:
        print(f"TransformerEngine already exists at {te_path}")

    # Checkout TransformerEngine tag
    print(f"Checking out TransformerEngine tag: {args.te_tag}")
    run_command("git fetch --all --tags", cwd=te_path)

    branch_name = f"loongforge_{args.te_tag}"
    if run_command(f"git rev-parse --verify {branch_name}", cwd=te_path, shell=True, check=False):
        print(f"Branch {branch_name} already exists, checking it out.")
        run_command(f"git checkout {branch_name}", cwd=te_path)
    else:
        print(f"Creating branch {branch_name} from tag {args.te_tag}...")
        run_command(f"git checkout {args.te_tag} -b {branch_name}", cwd=te_path)

    run_command("git restore .", cwd=te_path)

    # 2. Apply patches to TransformerEngine
    print("\n[2/3] Applying patches to TransformerEngine...")
    patch_dir = os.path.join(omni_path, "third_party", "patches")
    apply_script = os.path.join(patch_dir, "apply_patches.sh")
    if not os.path.exists(apply_script):
        print(f"Error: Patch script not found at {apply_script}")
        sys.exit(1)

    te_patch_dir = os.path.join(patch_dir, f"TransformerEngine_{args.te_tag}")
    if not os.path.isdir(te_patch_dir):
        print(f"Error: TE patch directory not found: {te_patch_dir}")
        sys.exit(1)

    env = os.environ.copy()
    env["NON_INTERACTIVE"] = "true"
    run_command(f"bash {apply_script} {te_patch_dir} {te_path}", env=env)

    # 3. Build and install TransformerEngine
    print("\n[3/3] Building and installing TransformerEngine...")
    run_command("git submodule update --init --recursive", cwd=te_path)

    env = os.environ.copy()
    env["NVTE_FRAMEWORK"] = "pytorch"
    run_command("pip3 install --no-build-isolation .", cwd=te_path, env=env)

    print("\nTransformerEngine setup completed successfully!")
    print(f"  TransformerEngine : {te_path}  (tag {args.te_tag}, branch {branch_name})")


if __name__ == "__main__":
    main()
