# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Build registered trainers without executing launch scripts or loading weights."""

from functools import lru_cache
from pathlib import Path
import re
import sys

import pytest
import yaml

from loongforge.engines.torch.utils import global_vars
from loongforge.models.catalog import TrainingEngine, get_config_path
from loongforge.training.embodied.sft import FinetuneTrainer
from loongforge.training.trainer_builder import build_model_trainer

_ROOT = Path(__file__).resolve().parents[4]


_VALUES = {
    "distributed-strategy", "distributed-sampler-mode", "dataset-strategy", "sampler-epoch-mode",
    "optimizer", "deepspeed-config", "config-file", "save-format",
}
_SWITCHES = {
    "use-lora", "zero-optimizer", "use-tensor-wise-optimizer", "batch-drop-last",
    "no-check-for-nan-in-loss-and-grad", "no-async-save",
}


@lru_cache(maxsize=1)
def launcher_flags() -> dict[str, dict[str, tuple[str, ...]]]:
    """Read literal launch options and simple shell defaults without executing a script."""
    manifest = yaml.safe_load((_ROOT / "tests/embodied/config/scripts.yaml").read_text())
    paths = [_ROOT / "examples" / path for path in manifest.values()]
    paths += sorted((_ROOT / "examples").glob("**/run*.sh"))
    paths += sorted((_ROOT / "cookbook").glob("*/run*.sh"))
    flags = {}
    for path in dict.fromkeys(paths):
        text = path.read_text()
        if "--distributed-strategy" not in text:
            continue
        defaults = dict(re.findall(r'^([A-Z_]+)=\$\{\1:-"?([^"}]+)', text, re.MULTILINE))
        defaults.update(LOONGFORGE_PATH=str(_ROOT), SCRIPT_DIR=str(path.parent))
        args = []
        name = defaults.get("MODEL_NAME")
        for line in text.splitlines():
            option = re.match(r'^\s*--([\w-]+)(?:[ =]+"?([^"\s]+))?', line)
            if not option:
                continue
            key, value = option.groups()
            if key in _SWITCHES:
                args.append("--" + key)
            elif value and key in _VALUES | {"model-name"}:
                value = re.sub(r"\$\{\w+:-([^}]+)\}", r"\1", value)
                for _ in range(2):
                    value = re.sub(r"\$([A-Z_]+)", lambda m: defaults.get(m[1], m[0]), value)
                if key == "model-name":
                    name = value
                else:
                    args.extend(("--" + key, value))
        if name and "--distributed-strategy" in args:
            flags.setdefault(name, {})[path.stem] = tuple(args)
    return flags


def build_recipe(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str, launcher: str | None = None,
) -> FinetuneTrainer:
    pytest.importorskip("lerobot")
    pytest.importorskip("hydra")
    monkeypatch.setenv("NO_ALBUMENTATIONS_UPDATE", "1")
    monkeypatch.delenv("LINGBOT_SAMPLE_ORDER_EXPORT_DIR", raising=False)
    monkeypatch.delenv("LINGBOT_BALANCED_SAMPLER", raising=False)
    variants = launcher_flags().get(name, {})
    flags = variants[launcher] if launcher else next(
        (args for args in variants.values() if "--config-file" not in args), ()
    )
    extra = (*flags, *extra)
    config = extra[extra.index("--config-file") + 1] if "--config-file" in extra else get_config_path(name)
    for key, default in re.findall(r"\$\{oc\.env:(\w+)(,[^}]*)?\}", Path(config).read_text()):
        if default:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, str(tmp_path))
    for attr in ("_EMBODIED_TRAINING_ARGS", "_EMBODIED_MODEL_CONFIG", "_EMBODIED_DATA_CONFIG"):
        monkeypatch.setattr(global_vars, attr, None)
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--model-name", name, "--training-phase", "sft",
        "--per-device-batch-size", "2", "--gradient-accumulation-steps", "2", "--num-workers", "0",
        "--no-save-training-state", *extra,
    ])
    return build_model_trainer(TrainingEngine.TORCH)
