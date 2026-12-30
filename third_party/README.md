# Third Party
* Loong-Megatron: a fork of Megatron-LM serving as the backend training engine for LoongForge, with in-depth customizations including performance optimization strategies, XPU support, bug fixes, and other functional enhancements.
* [patches](patches/README.md): versioned TransformerEngine patches and the patch application script used by `tools/setup_env.py` and the GPU Dockerfile.
* RLinf: optional source checkout for embodied PPO and GRPO. The launchers use its Python modules, training scripts and Hydra configs.

## RLinf setup

Run the following commands from the LoongForge root. The `[tool.loongforge.rlinf]` section in
[`pyproject.toml`](../pyproject.toml) pins the repository, full commit and checkout directory.
Use Python 3.11+ or install `tomli` on Python 3.10.

```bash
# For an existing training environment, fetch the checkout and install it editable with --no-deps.
python tools/setup_rlinf.py
python tools/setup_rlinf.py --check
```

Use `--source-only` to fetch just the source. For a separate NVIDIA training environment,
install `uv` and the simulator's system dependencies first, then choose one model.
The tool runs RLinf's installer with `--no-root` and prints the activation command.
π0.5 and GR00T N1.7 share a LIBERO environment. Both use Python from `.python-version`,
model dependencies from `project.optional-dependencies.gpu` and LeRobot from the version
specified in `docker/Dockerfile`.
For both models, run the GR00T command once. It also installs FlashAttention and builds the
LoongForge CUDA operators with the local CUDA toolkit.

```bash
python tools/setup_rlinf.py --model pi05 --env libero
python tools/setup_rlinf.py --model gr00t_n1_7 --env libero
python tools/setup_rlinf.py --model lingbot_vla_v2 --env robotwin
```

Activate LIBERO with `source third_party/RLinf/.venv-loongforge-libero/bin/activate`
before running a script under `examples/pi05/rl/` or `examples/gr00t_n1_7/rl/`.

The launchers look for `RLINF_ROOT`, then the configured checkout, then a sibling `../RLinf`.
Use `--rlinf-root PATH` to install into a custom directory and export `RLINF_ROOT` to select it
for training. Setup verifies existing checkouts before installation. To test a different revision,
point `RLINF_ROOT` at a separate checkout. Launchers warn about unverified external revisions,
and `--check` requires the pinned commit and clean tracked training files.

## Maintenance Principles
Loong-Megatron tracks recent upstream release versions of NVIDIA/Megatron-LM. Each primary version is maintained on a dedicated loong-main/core_v* branch and updated promptly as the upstream evolves.

* Modifications to the original codebase are added or removed in response to upstream changes. When an equivalent feature becomes available upstream and meets expectations, we default to adopting the upstream implementation.
* Changes to upstream code should be made conservatively. Whenever possible, modifications are preferred in the upper-level codebase to reduce maintenance complexity.
* Patches should primarily consist of bug fixes and new features; existing upstream capabilities should not be removed by default. Critical changes should be considered for contribution back to the upstream repository.
