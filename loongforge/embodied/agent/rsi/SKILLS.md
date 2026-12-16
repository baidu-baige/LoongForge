# Shared program skills

Program-mode RSI can extract a reusable Python helper from a task program,
verify it with a fresh driver on separate RoboDojo layouts, and publish it to a
shared directory. Later RSI tasks retrieve related helpers by words in the task
recipe and skill names, triggers and tags. The generated driver calls helpers by name. The runner
bundles their definitions into the saved program and records each invocation.

Enable discovery and verification in an existing RSI command with these options.

```bash
python -m loongforge.embodied.agent.rsi.loop \
  --task stack_blocks --dev 0-4 --skill-verify 5-14 --holdout 15-19 \
  --model gpt-6.3-astra --api-style responses --max-asks 0 \
  --transfer-task stack_blocks_random --transfer-layouts 0-4 \
  --method-library runs/shared_methods --method-verify 5-9 \
  --skill-library runs/shared_skills \
  --experience-context robodojo-arx-rgb-v1 \
  --out runs/blocks_discovery
```

### Measured grasp and lift

With ten independent `--skill-verify` layouts, each evaluated development
version is archived in `--experience-dir` (default `OUT/experience`).
`subskills.jsonl` maps the measured lifts to the experience IDs, program hashes
and trace files. Three distinct development layouts must show the same action.
Failed tasks and rolled-back versions can supply evidence. The model extracts
one helper from a program with measured lift evidence.

The RoboDojo measurement uses normalized gripper opening and measured wrist
height. It looks for an open gripper (at least 0.8), a close command (at most
0.02), an obstructed grip (0.05–0.70) and a lift of at least 5 cm with opening
drift at most 0.08. This is a proxy for retaining an object. Object identity
and placement require separate checks. A fresh driver gets one blind pass,
with infrastructure retries using the identical program. Only the first
invocation per layout counts. The helper must report success and still hold
the lifted grip at return. Eight measured passes publish a schema 2 card.
Whole-task successes are reported separately.

`--transfer-task` selects a similar target. The model writes a control policy
with a matching helper signature. The treatment substitutes the frozen helper.
Both run on the same five `--transfer-layouts`. Four measured treatment lifts,
five judged pairs and zero lost whole-task successes enable method derivation.
`skill_transfer/transfer.json` records both arms. `--method-verify` runs three
fresh control/text-only program pairs on disjoint target layouts. Each
`method_test/pairN.json` reports gains, losses and the actual denominators.

### Legacy whole-task verification

Five `--skill-verify` layouts select the legacy whole-task protocol. These must be disjoint from development and
holdout. The verifier runs the proposed driver with zero runtime model calls and records
both task completion and every invocation of the proposed helper. A verification attempt
is `verified` when at least four of the five layouts finish successfully and all evidence
is complete. Three or fewer successful layouts produce `refuted`. Missing results,
infrastructure failures, invalid metrics, source changes, hash mismatches or snapshots
that cannot be checked produce `void`.

The report also assigns a skill-level disposition. `sound` requires at least four
successful helper calls and a successful helper call on every successful task layout.
A helper that is called and falls short of those requirements is `defective`.
A proposed helper that is never invoked is `untested`. The whole attempt can therefore be `verified` while the skill remains
`defective` or `untested`. Only a `verified` attempt with a `sound` skill is published
to the shared library.

The verifier can use a separate device with `--skill-verifier-device-id N`. This keeps
the verifier's episode process, evidence directory and selected GPU independent from the
main task evaluation. The current loop executes verifier layouts serially. A coordinator
that schedules verifier and task episodes concurrently across multiple GPUs is not part
of this integration.


Verification allows two driver attempts. After a complete, refuted first attempt,
the second conversation receives the previous driver, per-layout helper outcomes,
logs and available failure frames while keeping the proposed helper fixed. The
retry feedback includes the rejection reason.
Each driver gets one retry for infrastructure-invalid layouts. Judged episode
results are retained during that retry. Source changes during either evaluation
invalidate its evidence.

The first attempt retains the proposal, driver, logs and verdict under
`skill_verification/`. A corrected driver and its evidence are recorded under
`skill_verification/attempt2/`. Each attempt writes `verification_report.json`.
The final discovery report lists all attempts and identifies the directory
containing its final evidence. Model generation failures return a recorded
`proposal_failed` outcome. Model usage and served model identities include
discovery and both driver generations, including replies consumed before failure.
Only evidence with a `verified` whole-attempt verdict and `sound` skill disposition publishes a JSON skill card atomically into the shared directory.
The verification layouts contribute to learning exposure and remain separate from
the final holdout results.

Use the same directory for a later task.

```bash
python -m loongforge.embodied.agent.rsi.loop \
  --task stack_blocks --dev 0-1 --holdout 5-6 \
  --model gpt-6.2-sol --max-asks 0 \
  --skill-library runs/shared_skills \
  --experience-context robodojo-arx-rgb-v1 \
  --out runs/blocks_with_skills
```

`summary.json` records retrieved cards, bundled helper IDs per version, and the
discovery verdict. Actual invocations appear as `[shared skill] <id>` in
`program_stdout.txt`. Retrieval uses lexical overlap with skill names, triggers and tags, the robot adapter,
RGB/depth setting, deployment label and public API fingerprint. Cards carry
transitive task/layout exposure, so an entry learned from a current task's
holdout layout is excluded. Repeated publication with identical evidence is
idempotent and concurrent publication uses independent atomic files.

Existing programs can call catalog helpers directly through program mode.

```bash
python -m loongforge.embodied.agent.run \
  --embodiment robodojo --mode program --program blocks_driver.py \
  --suite robodojo --tasks stack_blocks --episodes 0 \
  --max-asks 0 \
  --skill-library runs/shared_skills --skill-context robodojo-arx-rgb-v1 \
  --out runs/blocks_driver
```

Each helper is a self-contained `skill_<name>(api, ...)` function with a trigger,
limits, tags and code. Driver files reference a helper by name and supply inputs
from current observations. Saved bundled programs include the helper source and
can be replayed on their own. In `rsi.loop`, `--skill-top-k` limits ranked
suggestions shown to the program writer. Setting it to zero permits discovery
with proposal retrieval disabled. In direct program mode, explicit
`skill_<name>(...)` calls resolve their explicitly referenced catalog names.
The runtime lookup limit follows the number of referenced names. `--skill-top-k`
is an RSI proposal option.
Existing definitions and already bundled programs are preserved during runtime
composition. `--seed-program` accepts an existing
self-contained program as the first RSI candidate.

The existing `--experience-dir` archives complete task programs and version
evidence. It can be enabled alongside `--skill-library`. Skill discovery and
verification have their own model usage totals in the run summary. Store writes
and generated programs run in the same trusted local environment as ProgramPlanner.

## Shared topic methods

Published cards can be indexed as topic-based Markdown methods that carry the
card's evidence and layout exposure. The program writer and the `hier` planner
use them as guidance; see [shared methods](METHODS.md).

## ASPIRE source attribution

The workflow adapts ASPIRE's proposal, independent verifier and library-promotion
procedure from `.claude/skills/iterative-debugging/main-agent-prompt.md` and
`verifier-prompt.md` at commit `fa00f0ef2bc1d91d594b9aa502c22133c9f538f7`.

`skills.py` reuses the streaming `sha256_file` implementation from
`src/cap_harness/validation/provenance.py` and the `unguarded_reduction` AST check
from `.claude/skills/iterative-debugging/scripts/lint_skills.py` at that revision.
The hash helper uses a Path annotation. The reduction check emits advisory
messages. ProgramAPI helper validation, bundling, catalog storage, retrieval and
RSI integration are adapted for LoongForge. `methods.py` follows the same
workflow's per-topic Markdown promotion without copying code; see METHODS.md. The Apache-2.0 license is included
in the repository root. NVIDIA's attribution is preserved in `skills.py` and
`ASPIRE_NOTICE.txt`.

Upstream source is available at https://github.com/NVlabs/ASPIRE.
