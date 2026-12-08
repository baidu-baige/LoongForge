# RSI generality boundary

The RSI loop is benchmark-agnostic at the artifact/protocol layer: every episode is
stored as `result.json`, `program_stdout.txt`, `trace.jsonl`, `transcript.jsonl` and
optional `frames/`; lineage and summary are JSON/JSONL. Those formats are reusable, but
the robot API and task semantics are not universal. A task adapter supplies the task
recipe, program API reference, action bounds, demonstration rendering and execution
command. The built-in `robodojo` adapter preserves the bimanual pose path; new
benchmarks can register an adapter without changing the propose/evaluate/gate loop.

The adapter name and `schema_version` are written to `summary.json`, and each lineage
entry is tied to the same run metadata. `dev` layouts are the only layouts shown to the
program writer for iterative feedback. `holdout` layouts are evaluated only after the
best version is selected. Demonstration layouts are recorded separately in
`demo_layouts` and must not be reported as unseen-layout results.

Run the built-in path with:

```bash
python -m loongforge.embodied.agent.rsi.loop \
  --adapter robodojo --task stack_bowls \
  --dev 0-4 --holdout 5-9 --rounds 2 --preset gpt-6-astra \
  --out runs/rsi_stack_bowls
```

The program API is intentionally not claimed to be a universal robot schema. In
particular, the current bimanual `api.move` dimensions, RGB camera names, SAM3 object
localisation and RoboDojo recipes are semantics of the built-in adapter. A new adapter
must provide its own API documentation and execution metadata, and should version its
feedback schema when those semantics change.

Programs run in the host/runner process. This is an offline benchmark execution path,
not a security sandbox: generated Python is checked for a top-level `run(api)` entry and
import allow-list, but the process still has the permissions of the user launching the
loop. Run untrusted generated programs only in an isolated container or VM.

The runtime model boundary is explicit: `--model` is the requested model and the client
records the model that actually replied. Substitution is refused by default; use
`--allow-model-substitution` only for a deliberate compatibility experiment. A request
that returns no served-model field is treated as unverified and is not promoted as a
successful model-specific result.

The current implementation still requires the SAM3 service for `api.locate` and the
RoboDojo assets/environment for the built-in adapter. RGB-only is the official default;
`--depth` is an explicit non-default experiment. Incomplete evaluations are retried and
cannot be promoted: a candidate or baseline with missing judged layouts is rejected by
the gate rather than compared on a smaller, optimistic subset.
