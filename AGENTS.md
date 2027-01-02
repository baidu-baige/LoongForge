# AGENTS.md

LoongForge is a large-scale transformer training framework built on Loong-Megatron and TransformerEngine. The Megatron engine supports LLMs, VLMs, and diffusion models across NVIDIA GPUs and Kunlun XPUs. The Torch engine supports embodied models such as VLAs and WAMs. Supported training phases are `pretrain` and `sft` (supervised fine-tuning).

## Core workflow & principles

Before modifying any module, read its implementation, direct callers, tests, configuration, and relevant docs (`CONTRIBUTING.md`, `README.md`, or design notes). Write code comments in concise English, and match the language and style of the target file when editing documentation.

- **Minimal diff:** Make the smallest change that completely solves the task. Preserve existing interfaces, error behavior, validation rules, and dependency choices unless the task explicitly requires changing them.
- **Single ownership:** Give each concept, parameter, and type one clear owner. Reuse existing factories, registries, and runners; add configuration, abstractions, or helpers only for a concrete need.
- **Boundary validation:** Validate and normalize unknown input once at its owning boundary. Keep temporary experiments and test-only controls out of production code.
- **Explicit git actions:** Commit, push, merge, rebase, or publish only when explicitly requested by the user.

## Build & setup

Clone the repository with its `third_party/Loong-Megatron` submodule:

```bash
git clone --recurse-submodules https://github.com/baidu-baige/LoongForge.git
```

Build the GPU Docker image from the checkout's parent directory (`COMPILE_ENV` accepts `ampere`, `hopper`, or an optional profile defined in the Dockerfile):

```bash
docker build --build-arg COMPILE_ENV=hopper --build-arg ENABLE_LEROBOT=false \
  -t loongforge:latest -f ./LoongForge/docker/Dockerfile .
```

For a source GPU install, use `uv` with Python `>=3.10`:

```bash
cd LoongForge
uv venv .venv
source .venv/bin/activate
uv pip install -e ".[gpu]"
python tools/setup_env.py --te-tag v2.9
```

`tools/setup_env.py` clones, patches, and installs TransformerEngine. For Kunlun XPU setups, install with `uv pip install -e ".[xpu]"` or build from `docker/Dockerfile.xpu`.

Build distribution packages using the repository's hatchling backend:

```bash
python -m build --sdist --wheel --outdir dist/
```

## Architecture & model integration

Training runs use `torchrun` for distributed execution. Megatron launch scripts prepend both Loong-Megatron and LoongForge to `PYTHONPATH`:

```bash
PYTHONPATH=$MEGATRON_PATH:$LOONGFORGE_PATH:$PYTHONPATH \
    torchrun --nproc_per_node 8 --nnodes $NNODES ... \
    $LOONGFORGE_PATH/loongforge/train.py \
    --model-name <model-name> \
    --training-phase pretrain|sft \
    ...
```

### Engine dispatch & training runtime

- **Entrypoint & catalog:** `loongforge/train.py` resolves the target engine via `models/catalog.py:get_model_spec()` and runs `build_model_trainer(engine).train()`. `loongforge/models/catalog.py` maintains `MODEL_CONFIG_REGISTRY` and model-family constants, grouping YAML paths by engine, model family, and model name.
- **Argument parsing:** `loongforge/engines/megatron/parser.py` merges Megatron CLI flags with Hydra YAML configs, while `loongforge/training/megatron_args.py` handles LoongForge flags and validation (with task-specific flags under `training/llm/`, `training/vlm/`, and `training/diffusion/`). Hydra overrides edit their target YAML node. Component settings take precedence over shared training settings, which take precedence over ordinary CLI flags. Two spellings of the same option in one node must agree. For Torch, `loongforge/training/torch_args.py` loads family config classes and merges CLI and YAML inputs into `TrainingArgs` (runtime), `ModelConfig` (architecture), and `DataConfig` (preprocessing).
- **Config selection flags:** `--model-name` selects the engine and default YAML. Megatron also allows passing `--config-file` standalone without `--model-name`, whereas Torch requires `--model-name` to resolve config classes and uses `--config-file` strictly as an override.
- **Trainer registration:** `loongforge/training/trainer_builder.py` loads the active engine's parser and recipes. `register_model_trainer(model_family, training_phase, engine=...)` registers recipes or trainer classes in `TRAINERS_BY_ENGINE`, dispatched by `(engine, model_family, training_phase)`.
- **Recipes & execution loops:** `loongforge/engines/megatron/` and `loongforge/engines/torch/` implement distributed execution, precision, optimizers, training loops, and checkpointing.
  - *Megatron:* `training/llm/`, `training/vlm/`, and `training/diffusion/` provide recipes whose providers and forward-step callbacks are bound to the pretrain loop by `engines/megatron/runner.py:MegatronTrainer`.
  - *Torch:* `engines/torch/base_trainer.py:BaseTrainer` defines the training lifecycle. `training/embodied/sft.py:FinetuneTrainer` implements Torch SFT, with model-specific trainers under `training/embodied/custom/`. Passing `--use-tensor-wise-optimizer` enables tensor-wise updates under DDP.

### Models, data, evaluation & repository layout

- **Model registries:** Implementations live under `loongforge/models/foundation/`, `models/encoder/`, `models/omni_models/`, `models/diffusion/`, and `models/embodied/`, with shared layers in `models/common/` and hardware abstraction (`MultiAccModules`) in `models/dispatch.py`.
  - *Megatron:* `loongforge/models/factory.py` registers configs (`register_model_config(family, arch)`) and providers (`register_model_provider(family)`), exposed via `get_model_config()`, `get_model_provider()`, and `get_model_family()`.
  - *Torch:* `loongforge/models/embodied/registry.py` registers model classes with `register_model(model_type)` and instantiates them via `build_model(model_cfg)`.
- **Data & evaluation:** `loongforge/data/llm/`, `data/vlm/`, `data/diffusion/`, `data/embodied/`, and `data/chat_templates/` implement datasets, preprocessing, collators, samplers, and chat templates; `data/dp_balance/` handles data-parallel load balancing for packed sequences. Embodied evaluation adapters, servers, and metrics live in `loongforge/evaluation/embodied/`.
- **Configs, scripts & tooling:**
  - `configs/models/<family>/<model>.yaml` & `configs/data/`: Hydra/OmegaConf model architecture configs and data templates.
  - `examples/<model>/` & `examples_xpu/`: GPU and Kunlun XPU launch scripts setting environment defaults and CLI flags.
  - `cookbook/`, `ops/`, & `docs/`: End-to-end project recipes, custom kernels, and bilingual (English/Chinese) documentation.
- **Checkpoint conversion:** Offline conversion uses `tools/mcore_checkpoint_convert/module_convertor/model.py` (VLM conversion processes the language model, vision encoder, and projector separately before merging via `tools/mcore_checkpoint_convert/mcore/merge_megatron.py`), with examples under `examples/<model>/checkpoint_convert/`. `tools/mcore_bridge/` handles online Hugging Face/Megatron checkpoint loading and saving.

### Onboarding a new model or Torch family

1. **Identify owners:** Map out the model, data, training, configuration, and example owners, reusing an existing provider, recipe, or trainer whenever it fits.
2. **Register & bind:** Add the required config/provider or Torch model registration, model YAML, catalog binding, and launch scripts. Keep the catalog family, YAML `model_type`, and trainer registration aligned.
3. **Torch family conventions:** Register only the YAML path under the Torch family in `MODEL_CONFIG_REGISTRY`. The first directory in that path names the Python package under both `models/embodied/` and `data/embodied/`. Define the model dataclass in `model_configuration_<package>.py` (also supports `modeling_configuration_<package>.py`), with a `model_type` default matching the catalog family. Define one data dataclass in `data_configuration_<package>.py` at the data package root or under `transforms/`. All variants of a family share these classes.
4. **Register embodied regression (if applicable):** Add every new embodied training script to `tests/embodied/config/scripts.yaml` and commit chip-specific baselines under `tests/embodied/baseline/<chip>/<name>.json`.

## Coding style & security

### Formatting, naming & typing

- Follow PEP 8 and surrounding module conventions: 4 spaces (no tabs), imports grouped into standard library, third-party, and local blocks, and no wildcard imports unless required by an existing package export.
- Use `snake_case` for functions, methods, variables, and modules; `PascalCase` for classes; and `UPPER_SNAKE_CASE` for constants. Keep model names, model families, model types, and trainer names distinct.
- Add parameter and return type annotations to new public functions and non-trivial internal interfaces. Prefer concrete types and typed dataclasses or schemas at configuration boundaries; avoid `Any` unless a boundary is genuinely untyped.
- Use Python 3.10+ built-in generics and union syntax (`|`) in new code when consistent with the file, without rewriting untouched legacy annotations purely for style.

### Structure, state & error handling

- Keep functions focused and interfaces small. Remove redundant variables, pass-through parameters, and unnecessary wrappers. Extract a helper only when it isolates an independent boundary or clarifies a complex call.
- Never use mutable default arguments. Make mutable state ownership explicit, and avoid hidden module-level state unless required by a registry or runtime contract.
- Keep engine-specific or optional dependencies (such as Megatron, TransformerEngine, or LeRobot) scoped to their owning packages or lazy-imported at runtime so unrelated entrypoints and checks still load.
- Do not duplicate input checks already guaranteed by an owning schema, constructor, or type contract.
- Raise specific exceptions with actionable context for invalid input. Never silently coerce unsupported values, catch `Exception` without recovery, or discard original exception causes (`raise ... from err`).
- Use `try`/`except` only to recover, enrich context, or translate exceptions. Use context managers for files, locks, temporary resources, and closable handles.

### Runtime, distributed & security

- Use the module logger for library and training diagnostics rather than `print`. Gate rank-0-only logs, directory creation, and file writes in distributed paths so worker ranks do not race or spam output.
- Keep device, dtype, RNG state, and distributed behavior explicit in Torch code. Avoid hardcoding `.cuda()` or NVIDIA-only APIs in shared paths; route accelerator-specific logic through `models/dispatch.py:MultiAccModules` or explicit device variables. Preserve collective call ordering and avoid adding synchronization or memory allocations inside hot loops without profiling evidence.
- Pass subprocess arguments as a list, avoid `shell=True` on user-controlled values, set timeouts, and clean up child processes that could block.
- Parse YAML with `yaml.safe_load` (never raw `yaml.load`, matching Ruff `S506`) and avoid unsafe deserialization (`eval`, `exec`, or untrusted `pickle`) on external inputs.
- Keep secrets, credentials, private URLs, private filesystem paths, full environment dumps, and sensitive dataset metadata out of code, tests, logs, and documentation.

### Comments, config & licensing

- Keep comments and docstrings brief and accurate, explaining non-obvious constraints or compatibility requirements rather than restating code or recording edit history. Document meaningful arguments, returns, and raised exceptions on public APIs.
- Add user-facing configuration only when users must choose between multiple valid behaviors; determine single-choice values in code.
- Preserve SPDX, copyright, license, and external attribution headers, and record provenance when copying external code.

## Testing, verification & review

### Static & style checks

Run focused checks on changed files before completing a task:

```bash
uv run ruff check <changed-python-files>
uv run python -m py_compile <changed-python-file.py>
git diff --check
pre-commit run --files <changed-files>
python3 .github/scripts/sensitive_scan.py --paths <changed-files>
```

`pyproject.toml` configures Ruff for Python 3.10 with a 120-character line limit, `E4`, `E7`, `E9`, `F`, and `S506` rules, and `third_party` excluded. Follow the repository's configured ignores and formatting conventions.

### Integration & regression suites

Check existing tests for the affected entry points and consumers first. If an existing test would catch the regression, run it and skip adding another. When coverage is missing, extend the closest existing test or add a case at the smallest layer that exercises the behavior. Runtime, distributed, GPU, simulator, checkpoint, and numerical changes require corresponding runtime execution evidence.

- **LLM/VLM E2E (`tests/llm_vlm/`):** Driven by the YAML framework in `tests/llm_vlm/main.py`. Provision required datasets, Hugging Face base models, and converted checkpoints first (see `tests/llm_vlm/README.md`), then run:
  ```bash
  bash tests/llm_vlm/main_start.sh
  ```
  CI configs live in `tests/llm_vlm/configs/` and optional regressions in `tests/llm_vlm/optional_configs/`. Filter targets via `model_names` in `tests/llm_vlm/main_start.sh` (set `include_optional=true` for optional suites, or `model_names="NONE"` with `optional_subdir` to run an entire model series).
- **Embodied regression (`tests/embodied/`):** `tests/embodied/run.sh` invokes `tests/embodied/cli.py` to execute registered targets serially from `tests/embodied/config/scripts.yaml` (paths relative to `examples/`), parse metrics, and compare against baselines (see `tests/embodied/README.md`):
  ```bash
  bash tests/embodied/run.sh --list_models
  bash tests/embodied/run.sh --chip a
  bash tests/embodied/run.sh --chip a --models fastwam_ddp fastwam_ddp_zero1
  bash tests/embodied/run.sh --chip a --auto_collect_baseline
  bash tests/embodied/run.sh --chip a --dry_run
  ```
  - `tests/embodied/config/env.sh` centralizes `EMBODIED_CI_ROOT`, `LOCAL_VLA_ARTIFACTS_ROOT`, log, and baseline paths; prefer environment overrides or this file when relocating the suite.
  - The executor injects `OUTPUT_DIR`, `TENSORBOARD_DIR`, and model-specific environment variables. Training scripts should expose overrides for data, checkpoints, caches, and output paths.
  - Loss and `grad_norm` regressions, missing baselines, non-zero exits, insufficient metrics, NaN/Inf values, and skipped iterations fail the run by default. Performance regressions emit warnings by default, and verified speedups may update the baseline.
  - `--auto_collect_baseline` records metrics without comparison; baselines are chip-specific and must be validated on target hardware.
  - For video/action preprocessing, text-embedding caches, or distributed-strategy changes, run `--dry_run` on affected targets first, then run full regressions once artifacts and hardware are available.
- **Mcore-Bridge roundtrip:** Online checkpoint conversion roundtrip tests live under `tests/mcore_bridge_roundtrip/`.

When reporting verification results, state the exact commands run, any failures and their scope, and relevant untested boundaries.

### Code & PR review

- Read the full diff, affected files, direct callers, tests, configs, and public interfaces. Follow `skills/code-review/SKILL.md` exactly for checklist items, severity tags, and output structure, citing exact file and line numbers, severity, impact, and a concrete fix for every finding.
- For GitHub PR reviews, post code-specific findings as inline comments on the exact file and line via `mcp__github_inline_comment__create_inline_comment` (setting `confirmed: true` only for verified findings). Keep the top-level summary concise with `Verdict`, a 2–4 sentence `Summary`, the `Tests` line, and the `Checklist` table, stating the behavior, reason, and checks actually run.
