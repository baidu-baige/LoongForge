# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Default SFT dataset configuration lookup."""

from loongforge.config_paths import CONFIGS_DIR

DEFAULT_DATASET_CONFIG = "sft_dataset_config.yaml"


def get_default_sft_dataset_config() -> str | None:
    """Return the first existing default SFT dataset config, if any."""
    config_dir = CONFIGS_DIR / "data"
    candidates = [
        config_dir / DEFAULT_DATASET_CONFIG,
        config_dir / "sft_dataset_config.yml",
    ]

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return None
