# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Launch an existing training command with one-shot per-rank RNG seeding."""

import argparse
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Set each rank's RNG immediately before its first training forward.",
        usage="%(prog)s --first_forward_seed SEED -- COMMAND [ARG ...]",
        allow_abbrev=False,
    )
    parser.add_argument("--first_forward_seed", required=True, type=int)
    argv = sys.argv[1:]
    separator = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:separator])
    command = argv[separator + 1:]
    if not command:
        parser.error("provide the training command after --")
    if not 0 <= args.first_forward_seed < 2**32:
        parser.error("--first_forward_seed must be in [0, 2**32)")

    bootstrap = Path(__file__).resolve().parent / "bootstrap"
    env = os.environ.copy()
    env["SHARED_FIRST_FORWARD_SEED"] = str(args.first_forward_seed)
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(bootstrap), pythonpath)))
    try:
        os.execvpe(command[0], command, env)
    except FileNotFoundError as error:
        parser.exit(127, f"{parser.prog}: {error}\n")
    except OSError as error:
        parser.exit(126, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
