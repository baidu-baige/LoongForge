# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Explicit CPU-only export of VPP2's six canonical projection tensors.

Run from the repository with ``python -m tools.embodied.generate_vpp2_projection_init
--output /path/to/vpp2_projection_init_seed42.pt [--seed 42]
[--config /path/to/vpp2.yaml]``.
The config's model section is merged with Vpp2Config; the core is built on meta
so even the production topology allocates only the six output tensors.
This optional projection init checkpoint is for numerical alignment. Normal training retains the
three Linears' constructor initialization and does not require this tool.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch import Tensor, nn

from loongforge.embodied.model.arch.factory.vpp2.initialization import (
    SplitCheckpointSpec,
    _ALGORITHM,
    _BUNDLE_FORMAT,
    _random_targets,
    _seed,
)


def canonical_projection_init(core: nn.Module, spec: SplitCheckpointSpec,
                              seed: int = 42) -> dict[str, Tensor]:
    """Generate CPU FP32 tensors in the original, versioned Linear.reset order.

    A private generator preserves ambient RNG. Prefix order, dtype and the
    weight-then-bias draw order must stay fixed for existing bundles.
    """
    _seed(seed)
    targets = _random_targets(core, spec)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    out = {}
    for prefix in spec.linear_prefixes:
        weight = torch.empty(targets[f"{prefix}.weight"].shape,
                             device="cpu", dtype=torch.float32)
        nn.init.kaiming_uniform_(weight, a=math.sqrt(5), generator=generator)
        bias = torch.empty(targets[f"{prefix}.bias"].shape,
                           device="cpu", dtype=torch.float32)
        bound = 1 / math.sqrt(weight.shape[1])
        nn.init.uniform_(bias, -bound, bound, generator=generator)
        out[f"{prefix}.weight"], out[f"{prefix}.bias"] = weight, bias
    return out


def export_projection_init(core, spec, path, seed=42):
    """Export the legacy bundle envelope, refusing to overwrite any output."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite projection init checkpoint: {path}")
    state = canonical_projection_init(core, spec, seed)
    # Exclusive creation also guards against another exporter racing this one.
    with path.open("xb") as output:
        torch.save({"format": _BUNDLE_FORMAT, "algorithm": _ALGORITHM,
                    "seed": seed, "state_dict": state}, output)


def main():
    from omegaconf import OmegaConf

    from loongforge.embodied.model.arch.factory.vpp2.config import Vpp2Config
    from loongforge.embodied.model.arch.factory.vpp2.modeling import Vpp2ArchModel
    from loongforge.embodied.model.arch.factory.vpp2.transfer import VPP2_SPLIT_CHECKPOINT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=(
        Path(__file__).resolve().parents[2] / "configs/models/embodied/arch/vpp2.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite projection init checkpoint: {args.output}")
    cfg = OmegaConf.to_object(OmegaConf.merge(
        OmegaConf.structured(Vpp2Config), OmegaConf.load(args.config).get("model", {})))
    spec = cfg.build_spec()
    with torch.device("meta"):
        core = Vpp2ArchModel.core_cls(
            spec, engine=Vpp2ArchModel.build_engine(spec), layout=spec.build_layout())
    export_projection_init(core, VPP2_SPLIT_CHECKPOINT, args.output, args.seed)


if __name__ == "__main__":
    main()
