# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Build registered trainers without executing launch scripts or loading weights."""

from functools import lru_cache
from pathlib import Path
import re
import sys

import pytest
import yaml

from loongforge.models.catalog import TrainingEngine, get_config_path
from loongforge.training.embodied.sft import FinetuneTrainer
from loongforge.training.trainer_builder import build_model_trainer

_ROOT = Path(__file__).resolve().parents[4]


@lru_cache(maxsize=1)
def launcher_flags() -> dict[str, list[str]]:
    """Read literal strategy and sampler arguments from the first regression launcher per recipe."""
    manifest = yaml.safe_load((_ROOT / "tests/embodied/config/scripts.yaml").read_text())
    flags = {}
    for relative in manifest.values():
        text = (_ROOT / "examples" / relative).read_text()
        match = re.search(r'^MODEL_NAME=\$\{MODEL_NAME:-"?([\w-]+)', text, re.MULTILINE)
        if not match:
            raise ValueError(f"Cannot resolve MODEL_NAME in {relative}")
        args = []
        for key in ("distributed-strategy", "distributed-sampler-mode"):
            value = re.search(rf"^\s*--{key}\s+([\w-]+)", text, re.MULTILINE)
            if value:
                args.extend([f"--{key}", value[1]])
        flags.setdefault(match[1], args)
    return flags


def build_recipe(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str) -> FinetuneTrainer:
    pytest.importorskip("lerobot")
    pytest.importorskip("hydra")
    monkeypatch.setenv("NO_ALBUMENTATIONS_UPDATE", "1")
    monkeypatch.delenv("LINGBOT_SAMPLE_ORDER_EXPORT_DIR", raising=False)
    monkeypatch.delenv("LINGBOT_BALANCED_SAMPLER", raising=False)
    config = extra[extra.index("--config-file") + 1] if "--config-file" in extra else get_config_path(name)
    for key in re.findall(r"\$\{oc\.env:(\w+)\}", Path(config).read_text()):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--model-name", name, "--training-phase", "sft", *launcher_flags().get(name, []),
        "--per-device-batch-size", "2", "--gradient-accumulation-steps", "2", "--num-workers", "0",
        "--no-save-training-state", *extra,
    ])
    return build_model_trainer(TrainingEngine.TORCH)
