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
The whole-task success threshold defaults to 0.6 (`mode="whole_task"`). Below this threshold, extraction
automatically checks two partial-evidence tiers in order:
1. **Official process-score milestone (`mode="process_score"`)**: when at least four unassisted development
   layouts reach a partial official transition score (`0 < score < 1`, e.g. `0.15` for two-object stacking),
   extraction targets the highest such milestone `s*` and proposes only sub-skills responsible for that stage.
2. **Measured lift proxy (`mode="grasp_lift"`)**: when no partial process-score milestone qualifies, three
   distinct failed layouts with unassisted measured lifts allow grasp-only proposals, even at zero task successes.
   The trace must show closure from an open gripper (>=0.8, command <=0.02), retained obstruction
   (opening 0.05 to 0.70, drift <=0.08) and a wrist rise of at least 5 cm. This is a proxy,
   not proof of object identity or placement. See `knowledge_verification/extraction_gate.json`.

Up to three patterns per run. Each has a trigger, steps, a 1–20 line extract from the selected
program, explanation, limits and recovery. Extraction reads development history only.
Candidates stay in knowledge_verification/. Each gets a fresh program and at most one rewrite
on five reserved layouts. Publication requires zero runtime help and a useful post-execution review for that ID:
`whole_task` requires at least 4/5 whole-task successes; `process_score` requires at least 4/5 layouts reaching
`score >= s*`; `grasp_lift` requires 4/5 successes with measured lifts. This measures same-task reproduction.
For paired transfer specify a related, different task and ten fresh layouts as above. Each candidate that
passes reproduction gets two fresh target programs, one without memory and one shown only the candidate.
Both run on the same ten layouts with zero runtime help. The post-run review must rate the pattern useful,
win at least eight layouts (on whole-task success or `score >= s*` matching the card's verification mode)
and retain every control hit for publication. A tie can pass but shows no gain.
Check `knowledge_verification/candidate_N/transfer.json` for both reports, gained and lost layouts and the
percentage-point difference. Target results are never supplied to the writer for repairs.
Published Markdown files live under topic/document-sha256.md with provenance, layout exposure and scores.
Topics: localize, grasp, transport, manipulation, recovery, general. Retrieval filters compatibility
and exposure and deduplicates patterns. knowledge_report.json records shown IDs and post-run
grades (useful, misleading, wrong, not-applicable). A separate model call reviews the executed
program, layout results and stdout after each development version shown knowledge, each
verification attempt and each paired treatment (including control results). No holdout is graded.
Inspect review_prompt.json, review_reply.txt and review.json under knowledge_reviews/vNNN
or the corresponding verification/transfer directory. Review with lineage; grades do not
modify the library. Hier reports knowledge_id on delegated actions. Old Method cards are not imported.
`--until-knowledge` overrides the round limit. It checks the best program after the baseline and each
iteration, then continues development until the first publication. Include both transfer flags for paired
target testing before publication. Each cycle has its own `knowledge_verification/cycle_NNNN/` directory.
`knowledge_cycles.jsonl` records the best version and outcomes including empty proposals. Development
experience defaults to `OUT/experience`. Repeated validation and transfer on fixed layouts select a
candidate. Use fresh layouts for a final estimate of generalization.
