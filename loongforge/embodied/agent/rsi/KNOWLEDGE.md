# Knowledge Skills

Inspired by ASPIRE iterative-debugging. Snippets are reference data, never automatically bundled.
Writers can adapt them. Use trusted stores and isolated execution.

```bash
python -m loongforge.embodied.agent.rsi.loop --task stack_blocks --dev 0-9 --knowledge-verify 10-14 --holdout 15-19 --until-knowledge --knowledge-min-rate 0.6 --knowledge-transfer-task stack_blocks_random --knowledge-transfer-layouts 0-9 --depth --model gpt-6.3-astra --api-style responses --knowledge-library runs/knowledge --knowledge-top-k 0 --experience-context arx-v1 --out runs/source01
python -m loongforge.embodied.agent.rsi.loop --task stack_bowls --dev 0-4 --holdout 10-14 --depth --model gpt-6.3-astra --api-style responses --knowledge-library runs/knowledge --knowledge-top-k 3 --experience-context arx-v1 --out runs/target01
```

For hier use --knowledge-library and matching --skill-context. For ablation set top-k to 0.
Use fresh output directories. External seeds must not have seen reserved layouts.
Extraction requires at least ten distinct, fully judged development layouts from the same best program.
The extraction gate (`knowledge_verification/extraction_gate.json`) picks one of two modes:
1. **Whole-task (`mode="whole_task"`)**: development success rate is at least `--knowledge-min-rate` (0.6).
   Proposals become whole-task cards (`kind="task"`).
2. **Process-score sub-skill (`mode="process_score"`)**: below that rate, at least four unassisted development
   layouts must reach a partial official process score (`0 < score < 1`, e.g. `0.15` for two-object stacking).
   Extraction targets the highest such milestone `s*` and proposes only sub-skills (`kind="subskill"`) that earn
   that stage. Otherwise extraction is skipped. The process score comes from the environment
   (RoboDojo `reward_manager.get_score()`); environments that report no partial score only use whole-task mode.

Up to three patterns per run. Each has a topic, trigger, steps, a 1–20 line extract from the selected
program, explanation, limits and recovery. A sub-skill also has `stage` (the task stage it completes)
and `remaining` (the stages still unsolved), plus the verified `milestone_score`. Extraction reads development history only.
Candidates stay in knowledge_verification/. Each first gets a fresh program and at most one rewrite
on five reserved layouts, with zero runtime help and a useful post-execution review for that ID:
a whole-task card needs at least 4/5 whole-task successes; a sub-skill needs at least 4/5 layouts reaching
`score >= s*`. This same-task reproduction is only a screen.

**Every card is judged by iteration speed on a different task.** Publication needs `--knowledge-transfer-task`
and ten fresh `--knowledge-transfer-layouts`; without them a screened card ends as `needs_transfer`. Two fresh
RSI runs develop the target task on those layouts: a control arm with no knowledge and a treatment arm shown
only the candidate. Both write v1 from scratch, run `--knowledge-transfer-rounds` (5) improvement rounds with
the normal accept/rollback gate, and use no runtime model help, memory, demos or seed. After each round the
best version forms one learning-curve point. The rate is the whole-task success rate for a task card and the
fraction of layouts reaching `score >= s*` for a sub-skill (so pick a target task with the same score stages).
Publication requires:

- the treatment reaches `--knowledge-transfer-rate` (0.6) in strictly fewer rounds than the control
  (never reaching it counts as rounds + 1);
- a larger sum of the best version's mean score over all rounds (area under the score curve);
- a final best version with no fewer hits (successes, or milestone layouts for a sub-skill) and a mean score
  no lower than the control's (0.02 tolerance);
- a `useful` post-run review of the card on the treatment's final best version.

The control arm runs once per source run (`OUT/knowledge_transfer_control/`) and is shared by all candidates and
cycles; if it fails, no card from that run can be published. Each treatment lives under
`candidate_N/transfer/knowledge/` with its lineage and `curve.json`; `candidate_N/transfer/control_curve.json`
holds the control curve under that candidate's metric. `candidate_N/transfer.json` records both curves, rounds to
the rate, score areas and the decision. Cost: up to (rounds + 1) program writes and ten-layout evaluations per arm,
plus one review per treatment version. Target results are never supplied to the writer for repairs.
Published Markdown files carry provenance, layout exposure and scores, and are stored by kind:

```text
<library>/<topic>/<document-sha256>.md            # whole-task cards (kind=task)
<library>/subskill/<topic>/<document-sha256>.md   # process-score sub-skills (kind=subskill)
```

Topics: localize, grasp, transport, manipulation, recovery, general, shared by both kinds. Retrieval reads both
trees, skips cards whose `kind` does not match their directory, filters compatibility and exposure and
deduplicates patterns. Prompts label each card with `kind`; sub-skills also show `verified_milestone_score`
and a Stage / Remaining stages section, so writers know which stages they still have to solve.
knowledge_report.json records shown IDs and post-run
grades (useful, misleading, wrong, not-applicable). A separate model call reviews the executed
program, layout results and stdout after each development version shown knowledge, each
verification attempt and each target-arm version shown the card. No holdout is graded.
Inspect review_prompt.json, review_reply.txt and review.json under knowledge_reviews/vNNN
or the corresponding verification/transfer directory. Review with lineage; grades do not
modify the library. Hier reports knowledge_id on delegated actions. Old Method cards are not imported.
`--until-knowledge` overrides the round limit. It checks the best program after the baseline and each
iteration, then continues development until the first publication. Every card needs both transfer
flags to be publishable. Each cycle has its own `knowledge_verification/cycle_NNNN/` directory.
`knowledge_cycles.jsonl` records the best version and outcomes including empty proposals. Development
experience defaults to `OUT/experience`. Repeated validation and transfer on fixed layouts select a
candidate. Use fresh layouts for a final estimate of generalization.
