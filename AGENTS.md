# AGENTS.md

LoongForge is a large-scale transformer training framework built on Loong-Megatron and TransformerEngine. The Megatron engine supports LLMs, VLMs, and diffusion models across NVIDIA GPUs and Kunlun XPUs. The Torch engine supports embodied models such as VLAs and WAMs. Training phases are pretrain and SFT (supervised fine-tuning).

Before changing a covered area, read the relevant implementation, callers, tests, configuration, and `CONTRIBUTING.md`, README, or design note. Write code comments in concise English and follow the language and style of the target document for documentation.

- Make the smallest change that completely solves the requested behavior. Preserve existing interfaces, error behavior, validation, and dependency choices unless the task requires a change.
- Give each concept, parameter, and type one clear owner. Prefer existing factories, registries, and runners. Add configuration, abstractions, or helpers only for a concrete need.
- Validate unknown input at its owning boundary. Keep temporary experiments and test-only controls out of production code.
- Commit, push, merge, rebase, or publish only on an explicit user request.

## Build & setup

Clone the repository with its Loong-Megatron submodule.

```bash
git clone --recurse-submodules https://github.com/baidu-baige/LoongForge.git
```

Build the GPU Docker image from the checkout's parent directory. `COMPILE_ENV` accepts `ampere`, `hopper`, or `blackwell`.

```bash
docker build --build-arg COMPILE_ENV=hopper --build-arg ENABLE_LEROBOT=false \
  -t loongforge:latest -f ./LoongForge/docker/Dockerfile .
```

For a source install, use `uv` with Python `>=3.10`. The GPU setup is shown below.

```bash
cd LoongForge
uv venv .venv
source .venv/bin/activate
uv pip install -e ".[gpu]"
python tools/setup_env.py --te-tag v2.9
```

`tools/setup_env.py` handles TransformerEngine cloning, patching, and installation. Loong-Megatron is the git submodule at `third_party/Loong-Megatron`. Kunlun XPU installations use `uv pip install -e ".[xpu]"` and `docker/Dockerfile.xpu`.

Build distribution packages with the repository's hatchling build backend.

```bash
python -m build --sdist --wheel --outdir dist/
```

## Architecture and model integration

Training scripts use `torchrun` for distributed execution. Megatron launch scripts include both Loong-Megatron and LoongForge in `PYTHONPATH`.

```bash
PYTHONPATH=$MEGATRON_PATH:$LOONGFORGE_PATH:$PYTHONPATH \
    torchrun --nproc_per_node 8 --nnodes $NNODES ... \
    $LOONGFORGE_PATH/loongforge/train.py \
    --model-name <model-name> \
    --training-phase pretrain|sft \
    ...
```

Example scripts provide launch parameters and environment defaults. Megatron recipes bind model, dataset, and forward-step callbacks to the engine runtime.

- `loongforge/train.py` selects the engine through `models/catalog.py:get_model_spec()` and calls `build_model_trainer(engine).train()`.
- `loongforge/models/catalog.py` owns the single `MODEL_CONFIG_REGISTRY`, grouped as `engine -> model family -> model name`. Megatron bindings are YAML path strings. Torch bindings are `(yaml_file, model_config_type, data_config_type)` tuples. The same module defines the model-family constants.
- `loongforge/engines/megatron/parser.py` merges Megatron CLI arguments with Hydra YAML configs. `loongforge/training/megatron_args.py` owns LoongForge arguments and validation, with task-specific arguments under `training/llm/`, `training/vlm/`, and `training/diffusion/`.
- `loongforge/training/torch_args.py` merges CLI and YAML into `TrainingArgs`, `ModelConfig`, and `DataConfig`. Generic runtime parameters belong to `TrainingArgs`, model structure to `ModelConfig`, and preprocessing to `DataConfig`.
- `loongforge/training/trainer_builder.py` loads the selected engine's parser and recipes. `register_model_trainer(model_family, training_phase, engine=...)` registers recipes or trainer classes in `TRAINERS_BY_ENGINE`. Dispatch uses `(engine, model_family, training_phase)`. `TRAINERS_BY_NAME["torch"]` contains trainers registered without a family, selected by `--trainer-type`.
- `loongforge/training/llm/`, `training/vlm/`, and `training/diffusion/` contain Megatron recipes. `engines/megatron/runner.py:MegatronTrainer` binds their providers and forward step to the pretrain loop. `training/embodied/sft.py:FinetuneTrainer` implements Torch SFT, with model-specific trainers under `training/embodied/custom/`.
- `loongforge/engines/megatron/` and `loongforge/engines/torch/` own distributed execution, precision, optimizers, training loops, and checkpoints. The Torch lifecycle is implemented in `engines/torch/base_trainer.py:BaseTrainer`.

`--model-name` resolves through the catalog before the selected engine parses the complete configuration. Megatron also accepts `--config-file` as a direct YAML path. Torch requires `--model-name` to select its typed config classes when `--config-file` is supplied.

Model implementations and configs live in `loongforge/models/foundation/`, `models/encoder/`, `models/omni_models/`, `models/diffusion/`, and `models/embodied/`. `models/common/` contains shared layers. `models/dispatch.py` provides hardware abstraction through `MultiAccModules`.

- `loongforge/models/factory.py` registers Megatron configs with `register_model_config(family, arch)` and providers with `register_model_provider(family)`. Lookups include `get_model_config()`, `get_model_provider()`, and `get_model_family()`.
- `loongforge/models/embodied/registry.py` registers Torch model classes with `register_model(model_type)` and builds them through `build_model(model_cfg)`.
- `loongforge/data/llm/`, `data/vlm/`, `data/diffusion/`, `data/embodied/`, and `data/chat_templates/` own datasets, preprocessing, collators, samplers, and templates. `data/dp_balance/` handles data-parallel load balancing for packed sequences.
- `loongforge/evaluation/embodied/` contains embodied evaluation adapters, servers, and metrics.

Hydra/OmegaConf YAML configs under `configs/models/<family>/<model>.yaml` define model architecture parameters. Data configuration templates are under `configs/data/`. Example launch scripts are under `examples/<model>/`, and Kunlun XPU scripts are under `examples_xpu/`. `cookbook/` contains end-to-end project recipes, `ops/` contains custom kernels, and `docs/` contains English and Chinese documentation.

For a new model, identify its model, data, training, configuration, and example owners. Reuse an existing provider, recipe, or trainer when it fits. Add the required config/provider or Torch model registration, YAML config, catalog binding, and example scripts. Keep the catalog family, YAML `model_type`, and trainer registration consistent.

Checkpoint conversion uses `tools/mcore_checkpoint_convert/module_convertor/model.py`. VLM conversion handles the language model, vision encoder, and projector separately, then merges them through `tools/mcore_checkpoint_convert/mcore/merge_megatron.py`. Conversion examples are under `examples/<model>/checkpoint_convert/`. `tools/mcore_bridge/` handles supported online HF/Megatron checkpoint loading and saving.

## Coding style, testing and review

- Follow PEP 8 and the surrounding module style. Use four spaces, no tabs, and keep imports grouped as standard library, third-party, and local imports. Avoid wildcard imports except where an existing package export requires them.
- Use `snake_case` for functions, methods, variables, and modules. Use `PascalCase` for classes and `UPPER_SNAKE_CASE` for constants. Keep model names, model families, model types, and trainer names distinct.
- Add parameter and return annotations to new public functions and to non-trivial internal interfaces. Prefer concrete types and typed dataclasses or schemas at configuration boundaries. Avoid `Any` unless the boundary is genuinely untyped.
- Use built-in generics and union syntax supported by Python 3.10 for new code when consistent with the surrounding file. Do not rewrite existing annotations only for style.
- Keep functions focused and interfaces small. Remove redundant variables, forwarding parameters, wrappers, and calls. Extract a helper when it represents an independent boundary or makes a complex call easier to understand.
- Do not use mutable default arguments. Make ownership of mutable state explicit and avoid hidden module-level state unless the registry or runtime contract requires it.
- Validate and normalize external values once at the owning boundary. Do not repeat checks already guaranteed by a schema, constructor, or type contract.
- Raise a specific exception with useful context for invalid input. Do not silently coerce unsupported values, catch `Exception` without recovery, or discard the original exception context.
- Use `try`/`except` only to recover, add useful context, or translate an exception. Use context managers for files, locks, temporary resources, and other closable objects.
- Use the module logger for library and training diagnostics. Do not use `print` for normal production logging, and never log secrets, complete environments, or sensitive paths.
- Pass subprocess arguments as a list and avoid `shell=True` for user-controlled values. Set timeouts and handle process cleanup where a subprocess can block.
- Keep device, dtype, random-state, and distributed behavior explicit in Torch code. Preserve collective ordering and avoid introducing synchronization or allocation into hot loops without evidence.
- Keep comments and docstrings brief and accurate. Explain a non-obvious reason, constraint, or compatibility requirement. Do not restate the code or record editing history. Public APIs should document meaningful arguments, returns, and raised errors.
- Add user-facing configuration only when users must choose between multiple valid behaviors. If one value is always correct, determine it in code.
- Preserve SPDX, copyright, license, and external attribution headers. Record provenance when copying code from another project.

Keep secrets, credentials, private URLs, private filesystem paths, and sensitive dataset metadata out of code, tests, logs, and documentation.

Run focused checks for the changed files.

```bash
uv run ruff check <changed-python-files>
uv run python -m py_compile <changed-python-file.py>
git diff --check
pre-commit run --files <changed-files>
python3 .github/scripts/sensitive_scan.py --paths <changed-files>
```

The Ruff configuration in `pyproject.toml` uses 120-character lines, Python 3.10, and the `E4`, `E7`, `E9`, `F`, and `S506` rule groups. `third_party` is excluded. Follow the repository's configured ignores and formatting conventions.

The LLM/VLM E2E suite uses the YAML-driven framework in `tests/llm_vlm/main.py`. Provision the datasets, Hugging Face base models, and converted checkpoints referenced by the selected configs before running the entry script.

```bash
bash tests/llm_vlm/main_start.sh
```

CI configs are under `tests/llm_vlm/configs/`, and optional regressions are under `tests/llm_vlm/optional_configs/`. Each YAML defines model parameters and multi-step checkpoint-conversion and training scenarios. Select models through `model_names` in `tests/llm_vlm/main_start.sh`. Optional regressions also use `include_optional=true`. Set `model_names="NONE"` and `optional_subdir` to select a whole model series. Read `tests/llm_vlm/README.md` for asset preparation and scenario details.

The embodied regression suite starts at `tests/embodied/run.sh`. Execution, metric parsing, and baseline comparison are owned by `tests/embodied/cli.py`. Targets are registered in `tests/embodied/config/scripts.yaml` with paths relative to `examples/` and run serially in manifest order.

```bash
bash tests/embodied/run.sh --list_models
bash tests/embodied/run.sh --chip a
bash tests/embodied/run.sh --chip a --models fastwam_ddp fastwam_ddp_zero1
bash tests/embodied/run.sh --chip a --auto_collect_baseline
bash tests/embodied/run.sh --chip a --dry_run
```

- `tests/embodied/config/env.sh` centralizes `EMBODIED_CI_ROOT`, `LOCAL_VLA_ARTIFACTS_ROOT`, log, and baseline paths. Prefer environment overrides or this file when moving the suite to another machine.
- Add every new training script to the manifest and add a baseline under `tests/embodied/baseline/<chip>/<name>.json` for each supported chip. The executor injects `OUTPUT_DIR`, `TENSORBOARD_DIR`, and model-specific environment variables. Training scripts should expose overrides for data, checkpoints, caches, and output paths.
- Loss and `grad_norm` regressions fail by default. Missing baselines, non-zero training exits, insufficient metrics, NaN/Inf, or skipped iterations fail the regression. Performance regressions warn by default, and clear improvements may update the baseline.
- `--auto_collect_baseline` collects results without comparison. Baselines are chip-specific and require validation on the hardware that uses them.
- For video/action preprocessing, text-embedding caches, or distributed-strategy changes, run the affected target's `--dry_run`, then run the regression when its artifacts and hardware are available.

Read `tests/embodied/README.md` for baselines and hardware requirements. The Mcore-Bridge roundtrip suite is under `tests/mcore_bridge_roundtrip/`.

Choose tests by observable behavior and the smallest useful layer. Reuse nearby tests and helpers, and check affected entry points and consumers. Runtime, distributed, GPU, simulator, checkpoint, and numerical changes need corresponding runtime evidence. Report the commands actually run, failures with their scope, and relevant untested boundaries.

For a review, read the full diff, affected files, direct callers, tests, configs, and public interfaces. Follow `skills/code-review/SKILL.md` exactly for its checklist, severity tags, and output format. Report changed or directly affected behavior with exact file and line locations, severity, impact, and a concrete correction.

For GitHub reviews, post findings tied to specific code as inline comments on the exact PR file and line using `mcp__github_inline_comment__create_inline_comment`. The top-level summary contains the `Verdict`, the 2-4 sentence `Summary`, the `Tests` line, and the `Checklist` table. Set `confirmed: true` only for real review findings. Keep PR and change descriptions concise, stating the behavior, reason, and checks actually run.
