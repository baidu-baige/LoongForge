# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import sys

from .errors import ConfigError, InfeasibleError, SolverError
from .pipeline import solve_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a static PanPipe workload model and solve non-uniform boundaries."
    )
    parser.add_argument("config", help="input YAML path")
    args = parser.parse_args()
    try:
        result = solve_config(args.config)
    except (ConfigError, InfeasibleError, SolverError) as error:
        parser.exit(2, f"error: {error}\n")
    objective = result["objective"]
    output = result["boundaries"]
    print(
        f"solver={result['certificate']['solver']} objective={objective['value']:.12g} "
        f"bottleneck={objective.get('bottleneck_group')} "
        f"forward_max={objective['forward_max']:.12g} backward_max={objective['backward_max']:.12g}"
    )
    print("boundaries=" + ",".join(str(value) for value in output))


if __name__ == "__main__":
    main()
