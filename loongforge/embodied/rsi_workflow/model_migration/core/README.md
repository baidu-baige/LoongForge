# Model-migration RSI — `core/`

The scheduler that turns a natural-language skill invocation into an auditable
run of the two skill cards in `../skills/`:

- `model-adaptation` — port a model's training stack from BASE into TRANSPLANT.
- `precision-alignment` — prove the port produces the same loss/gradients.

The scheduler is stdlib-only: it does not import torch or the training stack, so
it can run before the environment is built.

## Invocation

Both forms below are equivalent. The natural-language form is the contract the
skills document:

```bash
python -m loongforge.embodied.rsi_workflow.model_migration.core run \
  "使用skill:model-adaptation对my-model进行模型移植，
base_path = /path/to/base-a、/path/to/base-b
transplant_path = /path/to/transplant
landing_dir = loongforge/embodied
scope = all
base_log_dir = /tmp/rsi/base_log
transplant_log_dir = /tmp/rsi/transplant_log"
```

```bash
python -m loongforge.embodied.rsi_workflow.model_migration.core run \
  --skill model-adaptation --model my-model \
  --base-path /path/to/base-a --base-path /path/to/base-b \
  --transplant-path /path/to/transplant \
  --landing-dir loongforge/embodied --scope all \
  --base-log-dir /tmp/rsi/base_log \
  --transplant-log-dir /tmp/rsi/transplant_log
```

`base_path` is a list (`、` separated). Every other parameter is scalar.
`spec_path` is optional: it points at a pre-built **port profile** and skips
profile synthesis (see *Port profiles* below).
`scope = all` means every rule in the skill card is in scope. A
`model-adaptation` run chains precision alignment automatically; use
`--skip-precision` to stop after the port, or invoke `precision-alignment`
directly for a parity-only run.

## Stages

| stage | what happens |
|---|---|
| `intake` | resolve paths, create `run_dir`, write `invocation.json` / `config.json` |
| `preflight` | BASE roots exist, transplant/landing writable, both skills present, log dirs distinct, agent available |
| `model-adaptation` | flatten the dataset dir, run the skill, flatten again, audit registries |
| `precision-alignment` | run the skill, read the parity artifact, apply tolerances |
| `report` | write `RSI_REPORT.json` + `RSI_REPORT.md` |

Exit codes: `0` PASS, `1` FAIL, `2` BLOCKED, `64` usage.

`--resume` reuses stages recorded in `run_dir/state.json` when the invocation
fingerprint (config + skill card hashes) is unchanged.

## Dataset rule

`<landing>/data/datasets/<model-slug>/` must stay flat:

- regular files at the top level;
- at most one sub-directory, named `transforms`;
- no other sub-directory.

The scheduler plans and applies the flatten **before** and **after** the
migration agent runs. Collisions block the apply and are never overwritten; the
move is recorded in `dataset_layout_pre.json` / `dataset_layout_post.json`.
`__pycache__` is removed; nothing else is deleted.

Model names are normalized to registry keys: `my-model0.7` → `my_model07`.

## Port profiles

`core/` carries no model knowledge. A deterministic `builtin` run executes a
*port profile*: `spec.json` plus `generator.py` / `probe.py`.

- **With** `spec_path` (invocation or `--spec-path`): the profile is used as-is.
- **Without** `spec_path`: the pipeline synthesises the profile per run with the
  backend selected by `--synth-agent` / `--synth-cmd` (default `auto`, i.e.
  Claude when available), writing it to:

  ```
  loongforge/embodied/rsi_workflow/model_migration/temp/<run_id>/
  ```

  The directory is removed in a `finally` block after the run — success,
  failure or exception — and `temp/` is pruned when empty. It is git-ignored.

Profile format:

```json
{
  "model": "<display name>",
  "generator": "generator.py",
  "probe": "probe.py"
}
```

Relative plugin paths resolve against the spec's directory; extra keys are
passed to the plugins as `ctx.spec`. A plugin implements one function:

- `generator.generate(ctx) -> dict` — status, summary, changed_files,
  registration, contract, errors.
- `probe.probe(ctx) -> dict` — status, summary, `step1.loss_rel_diff`,
  `step1.max_grad_rel_diff`, `step1.grad_tensors_compared`, finite.

`ctx` is `core.port.PortContext` (model, slug, base paths, transplant, landing,
dataset dir, run dir, log dirs, spec). The scheduler adds model-agnostic
compile checks over the generated modules and writes the artifact; everything
model-specific stays in the profile. With `--agent claude` / `--agent command`
no profile is needed at all: the agent reads the skill card directly.

### Agent-authored profile without an LLM CLI

When the current agent can run shell/file tools, use the two-phase flow:

```bash
# 1. write the hand-off prompt into temp/<run_id>/
python -m ...core synth "<invocation>"

# 2. the agent writes spec.json + generator.py + probe.py there

# 3. run with the profile
python -m ...core run "<invocation>" --agent builtin \
  --spec-path loongforge/embodied/rsi_workflow/model_migration/temp/<run_id>/spec.json
```

A profile passed from `temp/` is deleted with its directory when the run ends;
a profile outside `temp/` is never touched. `--spec-path` may be combined with
invocation text (the flag wins).

## Artifacts and gates

The agent must write strict JSON to `run_dir/artifacts/<skill>.json`.

- `model-adaptation.json`: `status`, `changed_files`, `registration`,
  `dataset_layout`, `open_issues`.
- `precision-alignment.json`: `status`, `parity` (`bitwise` or `band`),
  `step1_loss_rel_diff`, `max_grad_rel_diff`, `band.runs_base`,
  `band.runs_transplant`, `logs`.

Structural gates then check the landing itself: model package, `config_map.py`
registration, dataset package, `dataset_builder.py` registration, flat dataset
tree, YAML config and an example script. Parity gates require `status=pass`,
diffs within `--loss-rel-tol` / `--grad-rel-tol`, and for `parity=band` at least
three runs per side.

These gates are structural evidence around the skill; the skill's own probes
remain the authoritative parity procedure.

## Agent backends

- `--agent auto` (default): `claude` if on PATH, else `codex`, else blocked.
- `--agent claude` / `--agent codex`.
- `--agent manual`: the current IDE agent executes the prompt out-of-band (the
  Skill tool / the skill card). The scheduler still owns intake, preflight,
  dataset flatten, gates and reporting; the gates validate the landing and the
  artifact. Use this when running the RSI from inside an agent session.
- `--agent command --agent-cmd "<template>"`: any runner. Placeholders:
  `{prompt_file}`, `{prompt_json}`, `{skill}`, `{cwd}`. The structured prompt is
  also exported as `RSI_PROMPT_JSON` in the child environment.
- `--agent none`: prepare prompts and stop (useful with `--dry-run`).

Each skill's stdout/stderr is teed to `run_dir/logs/<skill>.agent.log`.

## Audit without an agent

```bash
# Registries / dataset shape / YAML / example of an existing landing
python -m ...core check --model my-model \
  --base-path /path/to/base \
  --transplant-path /path/to/transplant --landing-dir loongforge/embodied --scope all

# Add --preflight for BASE/log dirs, --with-parity for the precision artifact.

# Resolve paths and print the flatten plan; writes nothing
python -m ...core plan "<invocation text>"
```

## Self-test

```bash
python -m ...core selftest        # synthetic BASE + fake agent, no GPU
python -m pytest loongforge/embodied/rsi_workflow/model_migration/core/tests -q
```
