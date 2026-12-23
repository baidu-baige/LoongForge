# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of the action-validation launch contract."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import runpy
import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "examples/vpp2/finetuning/composable/run_vpp2_sft_ddp_finetune.sh"


def launcher_command():
    """Capture the shell launcher's final exec without starting training."""
    return [
        "bash", "-c",
        """exec() { /usr/bin/python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "$@"; }
launcher=$1
shift
source "$launcher"
""",
        "capture-launcher", str(SCRIPT),
    ]


def environment(tmp_path):
    assets = tmp_path / "assets"
    (assets / "Wan2.1-I2V-14B-480P").mkdir(parents=True)
    (assets / "libero").mkdir()
    for name in ("video_step010000.pt", "action_init.pt"):
        (assets / "libero" / name).touch()
    projection_init = tmp_path / "vpp2_projection_init_seed42.pt"
    import torch
    from omegaconf import OmegaConf
    from loongforge.models.embodied.composable.factory.vpp2.config import Vpp2Config
    from loongforge.models.embodied.composable.factory.vpp2.modeling import Vpp2ArchModel
    from loongforge.models.embodied.composable.factory.vpp2.transfer import (
        VPP2_PROJECTION_MODULE_PATHS,
    )
    export_projection_init = runpy.run_path(str(
        ROOT / "examples/vpp2/finetuning/composable/generate_vpp2_projection_init.py"
    ))["export_projection_init"]

    cfg = OmegaConf.to_object(OmegaConf.merge(
        OmegaConf.structured(Vpp2Config),
        OmegaConf.load(ROOT / "configs/models/vpp2/composable/vpp2.yaml").model))
    spec = cfg.build_spec()
    with torch.device("meta"):
        core = Vpp2ArchModel.build_core(spec)
    export_projection_init(core, VPP2_PROJECTION_MODULE_PATHS, projection_init)
    env = dict(os.environ)
    for name in ("LOONGFORGE_PATH", "LOONGFORGE_PYTHON_BIN", "DETERMINISTIC_MODE",
                 "GPUS_PER_NODE", "TRAIN_ITERS"):
        env.pop(name, None)
    return dict(
        env,
        VPP2_MODEL_ID=str(assets / "Wan2.1-I2V-14B-480P"),
        VPP2_VIDEO_CHECKPOINT=str(assets / "libero/video_step010000.pt"),
        ACTION_DIT_PRETRAINED_PATH=str(assets / "libero/action_init.pt"),
        VPP2_PROJECTION_INIT_CHECKPOINT=str(projection_init),
        OUTPUT_DIR=str(tmp_path / "train"),
        VPP2_PROJECTION_INIT_SHA256=hashlib.sha256(projection_init.read_bytes()).hexdigest(),
    )


def test_launch_keeps_master_optimizer_and_action_stage(tmp_path):
    python = tmp_path / "capture_python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json,os,sys\n"
        "if sys.argv[1] == '-c':\n"
        f"    os.execv({sys.executable!r}, [{sys.executable!r}] + sys.argv[1:])\n"
        "print(json.dumps(sys.argv[1:]))\n"
    )
    python.chmod(0o755)
    env = environment(tmp_path)
    env["LOONGFORGE_PYTHON_BIN"] = str(python)
    result = subprocess.run(
        ["bash", str(SCRIPT)],
        env=env, capture_output=True, text=True, check=True,
    )
    command = json.loads(result.stdout)
    expected = {
        "--train-iters": "100", "--per-device-batch-size": "1",
        "--gradient-accumulation-steps": "1", "--seed": "42",
        "--lr-base": "1.0e-4", "--lr-warmup-iters": "500",
        "--min-lr": "1.0e-6", "--weight-decay": "0.01",
        "--adam-beta1": "0.9", "--adam-beta2": "0.95",
        "--clip-grad": "0.0", "--save-interval": "0",
    }
    for key, value in expected.items():
        assert command[command.index(key) + 1] == value
    assert sum(arg == "--seed" for arg in command) == 1
    assert "--no-ddp-find-unused-parameters" in command
    assert not (tmp_path / "train").exists()


@pytest.mark.parametrize("bundle", [False, True])
def test_optional_bundle_and_hash_with_default_output(tmp_path, bundle):
    env = environment(tmp_path)
    env.pop("OUTPUT_DIR")
    if bundle:
        env.pop("VPP2_PROJECTION_INIT_SHA256")
    else:
        env.pop("VPP2_PROJECTION_INIT_CHECKPOINT")
        # A stale hash must never be read without a bundle.
        env["VPP2_PROJECTION_INIT_SHA256"] = "invalid"
    result = subprocess.run(launcher_command(),
                            env=env, capture_output=True, text=True, check=True)
    command = json.loads(result.stdout)
    assert str(ROOT / "loongforge/train.py") in command
    output = command[command.index("--output-dir") + 1]
    assert output.startswith(str(ROOT / "outputs/vpp2_composable_sft_"))
    assert command[command.index("--model-name") + 1] == "vpp2"
    assert command[command.index("--config-file") + 1] == str(ROOT / "configs/models/vpp2/composable/vpp2.yaml")
    assert not Path(output).exists()
    assert any(x.startswith("model.projection_init_checkpoint=") for x in command) == bundle
    assert "data.text_embedding_cache_dir=/ssd2/loongforge_embodied_ci/vla_artifacts/vpp2/text_cache_real" in command


@pytest.mark.parametrize("failure", ["hash", "missing_bundle"])
def test_bundle_file_checks_reject_before_launch(tmp_path, failure):
    env = environment(tmp_path)
    if failure == "hash":
        env["VPP2_PROJECTION_INIT_SHA256"] = "0" * 64
    else:
        env.pop("VPP2_PROJECTION_INIT_SHA256")
        env["VPP2_PROJECTION_INIT_CHECKPOINT"] += ".missing"
    result = subprocess.run(launcher_command(),
                            env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert not result.stdout.strip()
    if failure == "hash":
        assert "projection init hash mismatch" in result.stderr


def test_run_never_overwrites_existing_output(tmp_path):
    (tmp_path / "train").mkdir()
    result = subprocess.run(
        ["bash", str(SCRIPT)], env=environment(tmp_path),
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "Refusing existing output directory" in result.stderr


def test_validation_captures_command_without_launching_training(tmp_path):
    result = subprocess.run(
        launcher_command(),
        env=environment(tmp_path), capture_output=True, text=True, check=True,
    )
    command = json.loads(result.stdout)
    assert command[1:4] == ["-m", "torch.distributed.run", "--nproc_per_node"]
    assert command[command.index("--seed") + 1] == "42"
    assert not (tmp_path / "train").exists()
