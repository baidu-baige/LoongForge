#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

# Usage:
#   bash examples/vpp2/finetuning/composable/generate_vpp2_projection_init.sh \
#     --output /path/to/vpp2_projection_init_seed42.pt --seed 42
# Optional: --config /path/to/vpp2.yaml; LOONGFORGE_PYTHON_BIN selects Python.
# The output parent directory must exist; existing files are never overwritten.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOONGFORGE_PATH=${LOONGFORGE_PATH:-"$(cd "$SCRIPT_DIR/../../../.." && pwd)"}
PYTHON_BIN=${LOONGFORGE_PYTHON_BIN:-python3}
export PYTHONPATH="$LOONGFORGE_PATH${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1

exec "$PYTHON_BIN" "$SCRIPT_DIR/generate_vpp2_projection_init.py" "$@"
