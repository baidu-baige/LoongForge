# Embodied Tools

Run these tools from the repository root with `PYTHONPATH=.`.

| Tool | Purpose |
| --- | --- |
| `composable_probe` | Inspect a resolved model spec without changing files. |
| `code_checks` | Check source code against the architecture rules. |

## Wan T5 text caches

Text caches are written by the data packages, not by this directory.
`loongforge.data.embodied.fastwam.transforms.precompute_text_embeds` serves FastWAM and VPP2;
`loongforge.data.embodied.internw0_delta.precompute_text_embeds` adds the InternW0
pretraining manifest, `--prompt-template`, `--cache-tag` and `--check-only`.

For posttraining, pass one or more LeRobot roots and a destination directory.
The default cache tag comes from the encoder model ID. For example,
`Wan-AI/Wan2.2-TI2V-5B` gives `wan22ti2v5b`. Use `--cache-tag` to match a
custom reader configuration.

```bash
PYTHONPATH=. python -m loongforge.data.embodied.internw0_delta.precompute_text_embeds \
    --dataset-root /data/libero --output-dir /data/cache/t5 --context-len 128
```

For mixed pretraining, the InternW0 manifest supplies the task template,
cache directory and tag for each source.

```bash
PYTHONPATH=. python -m loongforge.data.embodied.internw0_delta.precompute_text_embeds \
    --manifest /data/pretrain/manifest.yaml --check-only
```

`--check-only` checks the exact destination filenames without loading the
encoder or writing files. It exits with status 1 if any target is missing.
Without that flag, the tool writes missing entries. Add `--overwrite` to
replace existing entries. The FastWAM command also supports prompt files
and uses the same Wan encoder and cache format.

Use the same `--prompt-template` for posttraining cache generation and
`data.prompt_template` for InternW0 training. Templates take one plain
`{task}` field. Double literal braces to escape them. Preserve task whitespace
when computing cache keys. Pretraining takes each template from the manifest.
For custom T5 templates, provide the raw task for online VLM encoding.

The FastWAM launcher sets `PYTHONPATH` to the checkout root. To run the
Python entry point directly, install the package or set `PYTHONPATH` to the
same root. An existing cache hit does not require the model or video reader.

## `composable_probe` — read a spec out loud

The providers are real, with their widths and geometry shrunk, so a probe runs
in a few seconds on CPU. Topology is **not** shrunk: the condition table, the
visibility rules, the head table, and the clean prefix are whatever the
provider declares.

```bash
# every state_dict key with its shape, plus the geometry and the tables
PYTHONPATH=. python -m tools.embodied.composable_probe keys vpp2_composable

# show the action VLM and proprio keys selected by the training recipe
PYTHONPATH=. python -m tools.embodied.composable_probe keys internw0_delta \
    --config-file configs/models/internw0_delta/composable/internw0_delta.yaml

# check the paired video/text and action streams at the configured depth
PYTHONPATH=. python -m tools.embodied.composable_probe keys wall_wm_2_0_vap \
    --config-file configs/models/wall_wm_2_0_vap/composable/wall_wm_2_0_vap.yaml

# the shapes the entry stage produces, per stream and per context slot
PYTHONPATH=. python -m tools.embodied.composable_probe entry fastwam_composable

# the per-token timestep, next to the two legacy formulas it reproduces
PYTHONPATH=. python -m tools.embodied.composable_probe timestep fastwam_composable
```

Pick a subcommand by the question you have:

- **`keys`** — reach for this first when `load_state_dict(strict=True)` reports
  a missing or unexpected key. Pass `--config-file` to inspect the keys from an
  architecture training recipe. The probe keeps the recipe's conditions,
  heads and layer counts and uses smaller stream widths. Joint noising keeps
  the declared geometry and rotary axes to preserve chunk and memory layouts.
- **`entry`** — hidden, modulation, timestep embedding, RoPE table, and the
  projected cross-attention keys. Use it when a parity harness disagrees at the
  entry rather than inside the stack.
- **`timestep`** — the per-token tensor a stream expands a `[B]` draw into.
  It shows the first and last real video frames and the delta query rows when
  present. Both reference formulas run directly from the spec. For joint noising,
  `matches_layout` compares each stream's packed timesteps to the layout labels.

The base `internw0_delta` provider contains only its four buildable objectives.
`--drop-head` remains repeatable for inspecting an opt-in recipe with selected
heads removed. It removes each head together with the loss terms that name it,
because spec validation requires every `LossSpec.head` to exist.

## `code_checks` — six rules no installed linter enforces

```bash
# all six rules, at the repository's 120-column limit
PYTHONPATH=. python -m tools.embodied.code_checks loongforge/models/embodied

# one rule, at a subtree's narrower local convention
PYTHONPATH=. python -m tools.embodied.code_checks \
    --rule code_style --limit 79 tools/embodied
```

Directories are expanded to the `.py` files below them. The exit status is the
number of findings, capped at 125, so the module works as a shell gate.

| Rule | Fires on | Deliberate exception |
| --- | --- | --- |
| `comment_language` | Chinese in a comment or docstring | Chinese inside any other string literal, because callers and tests match on error and log text |
| `unused_imports` | An imported name no code node references | A `noqa` import line (kept for a registration side effect) and any name listed in `__all__` |
| `code_style` | Over-long lines, trailing whitespace, missing blank lines above a top-level definition | — |
| `reflection` | `getattr` and relatives, `object.__setattr__`, `inspect`, `importlib`, `MappingProxyType` under `loongforge/models/embodied/composable` | Sites registered in `REFLECTION_ALLOWED` by file, scope and name |
| `model_attributes` | In `factory/<model>/modeling.py`: a function, method, nested class, `lambda`, or an assignment outside `MODEL_ATTRIBUTES` (`composable/AGENTS.md` C1) | The class docstring; `factory/families/` |
| `model_modules` | In `factory/<model>/`: a class whose base is `Module`, `nn.<X>` or `torch.nn.<X>` (C2) | `factory/families/` and the `factory/` top-level files |

`model_modules` sees only the spelled base. `test_composable_style.py` also imports
every model package and fails on any class it defines that is an `nn.Module`,
apart from the model class in `modeling.py`.

Two details worth knowing before you trust the output:

- `tests/embodied/unit/test_composable_style.py` uses the repository's 120-column
  limit. Pass `--limit` when checking a subtree with a different convention.
- The blank-line rule is computed from the AST, not from a regex over the
  previous line. A definition behind a multi-line decorator sits directly under
  that decorator's closing bracket, which every textual form of the rule
  reports as a violation.

## Enforced, not remembered

`tests/embodied/unit/test_composable_style.py` points `code_checks` at the
architecture package, its tests, and this directory, and asserts zero findings.
`tests/embodied/unit/test_composable_probe.py` runs all three probes against all
three providers. Both are part of:

```bash
PYTHONPATH=. python -m pytest $(ls tests/embodied/unit/test_composable_*.py) -q
```

Half the style cases check the *checkers*: each rule is handed a snippet it
must reject, because a rule that has quietly stopped firing passes every file
and looks exactly like a clean tree.
