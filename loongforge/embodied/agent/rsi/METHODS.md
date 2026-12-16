# Shared topic methods

A method is portable procedural guidance derived from a published program skill
card. Each method is one Markdown file under a topic directory of a shared
method library:

```
<library>/<topic>/<sha256>.md
```

Topics are `localize`, `grasp`, `transport`, `manipulation` and `general`. The
file starts with a fenced `json` envelope holding provenance (schema,
compatibility context, topic, revision, `supersedes`, source skill id, name and
card hash, driver hash, evidence reference, skill assessment, verified layouts,
origin, transitive layout exposure, derivation, policy disposition, tags) and
continues with the procedure: `# name`, `## Trigger`, `## Steps`,
`## Failure recovery`, `## Source limits`. The filename is the SHA-256 of the
whole document, so a tampered, truncated or oversized entry is skipped on read.
Entries are written atomically and never modified in place.

Schema 2 methods inherit measured lift evidence and a passed paired target
transfer. Their exposure includes the target transfer layouts. The independent
text-only experiment writes separate reports under `method_test/`.
`policy_disposition` is caller metadata about use with an action policy, for
example `unassessed`.

## Deriving methods

`MethodLibrary.backfill(card_path, llm=..., policy_disposition=...)` indexes one
published card. With an LLM client the model writes a portable procedure from
the card: preconditions, ordered decisions and observable checks, stop and
recovery conditions, without code, helper calls or the helper's numeric tuning.
Without a client, `project()` indexes the card's own trigger and limits.
`rsi.loop` derives a method after paired transfer succeeds. Supply ten
`--skill-verify` layouts, `--skill-library`, `--transfer-task`, five
`--transfer-layouts`, `--method-library` and fresh `--method-verify` layouts.
The model may return `null`. A method library alone enables retrieval.
Legacy schema 1 cards and method files retain their original evidence rules.

During discovery, existing methods for the same helper are sent to the model
so it can retain supported steps and revise or extend them using the new
source. Publishing the same skill name and topic again writes revision `n+1` with
`supersedes` set to the previous entry and inherits its layout exposure.
Republishing identical content returns the existing entry, including under
concurrent writers.

## Retrieval

`retrieve(query, task, reserved, limit)` keeps at most one entry per topic and
skill name. Entries must share the library's compatibility context (adapter,
depth, deployment label, public API fingerprint) and must not have exposed one
of the reserved layouts for this task. Within a topic and skill name the highest
revision wins, preferring an LLM-derived method over a card projection; across
groups the ranking is lexical overlap with the name, trigger, skill name, tags
and topic, excluding common words. `render_prompt` renders whole methods within a
character budget and returns the IDs actually shown.

## Using methods

Program mode shows methods to the program writer as untrusted data. The writer
reports the IDs it used on a `METHODS:` line before the Python block, and
`summary.json` records the retrieved methods and the IDs reported per version.
`--method-top-k 0` keeps the run otherwise identical while withholding methods.

```bash
python -m loongforge.embodied.agent.rsi.loop \
  --task stack_blocks --dev 0-1 --holdout 4-5 --depth \
  --model gpt-6.2-sol --max-asks 0 \
  --method-library runs/shared_methods --method-top-k 3 \
  --experience-context robodojo-arx-rgbd-v1 --out runs/blocks_with_methods
```

Hierarchical mode (Sys2 planner with a Sys1 VLA policy) retrieves methods per
episode with the current layout reserved and shows them in the system prompt.
`vla_act` accepts a shown `method_id` and a budget of up to 200 steps for a
method-guided delegation. The configured VLA receives the task instruction or
a short subgoal chosen by Sys2. The tool returns the policy outcome, the
selected method ID and fresh frames. An unknown ID is rejected without moving.
The episode result records `methods_retrieved` and `methods_used` (IDs on
calls that executed native steps).
`--skill-context` must match the deployment label used at publication.

```bash
python -m loongforge.embodied.agent.run \
  --mode hier --embodiment robodojo --suite generalization --tasks stack_bowls --episodes 0 \
  --depth --vla-endpoint ws://HOST:PORT \
  --method-library runs/shared_methods --method-top-k 3 \
  --skill-context robodojo-arx-rgbd-v1 --out runs/bowls_hier
```

## ASPIRE source attribution

Topic names and the propose, verify, promote shape follow ASPIRE's
`iterative-debugging` workflow (`main-agent-prompt.md` at commit
`fa00f0ef2bc1d91d594b9aa502c22133c9f538f7`). No ASPIRE code is copied into
`methods.py`; see [skill attribution](SKILLS.md) and `ASPIRE_NOTICE.txt`.

The hierarchical feedback loop follows the design in Google Research
[X-as-Policies](https://github.com/google-research/x-as-policies),
`x_harness/program/contract.py` at `c5c8fed`. The high-level planner sees the
result and fresh observations after a bounded action before choosing the next
subgoal. LoongForge sends instructions and observations to the existing VLA
policy through its eval interface.
