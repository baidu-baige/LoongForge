# Direct-drive embodied agent

An LLM drives the robot through closed-loop motion primitives, with no VLA in
the loop. The agent core does not depend on the eval harness; embodiments reuse
each benchmark's scene protocol (LIBERO: official init states, `num_steps_wait`
settling, `SUITE_MAX_STEPS`), so results are comparable with VLA evals.

## Modes

| `--mode` | Model output per turn | Observation | Planner |
|-|-|-|-|
| `pose_delta` | one fenced JSON block changing the base-frame pose (cm, rad) and gripper (PEAR protocol) | 2 RGB frames + pose numbers; no depth, no tools, no `finish` | `planners/json_block.py` |
| `pose` | tool calls: `move_to` (world xyz, rpy), `set_gripper`, `pixel_to_world`, `finish` | RGB frames after each motion; depth back-projection on request | `planners/tool_call.py` |

Both modes run the same controller (`embodiments/libero/controller.py`, derived
from PEAR's `MotionController`): PD on the tool pose through robosuite's OSC
until the arm rests at the target or stops short. Only the interface differs.

## Layout

```
core/         types, @tool + Toolkit, Embodiment / BimanualEmbodiment protocols, geometry, perception, Recorder
embodiments/  libero/ (Panda), robodojo/ (dual ARX X5, CuRobo controller, XPolicyLab bridge, Agent Track leaderboard)
toolsets/     pose_delta.py (PEAR protocol), pose.py (single-arm), bimanual_pose.py (dual-arm RoboDojo)
planners/     llm.py (chat + responses API client, model presets), json_block.py, tool_call.py
run.py        CLI over tasks x init states (LIBERO & RoboDojo)
benchmark_robodojo.py  RoboDojo benchmark runner & Agent Track leaderboard comparison CLI
unit_tests/   fake robot + scripted LLM tests; simulator tests skip without LIBERO / RoboDojo
```

## Run

### LIBERO

The LIBERO simulator must be importable (LIBERO + robosuite 1.4 or 1.5); the
agent itself needs only numpy, pydantic, pillow and the `openai` SDK.

```bash
# PEAR-style, e.g. Qwen3.8-27B-PEAR served by vLLM
python -m loongforge.embodied.agent.run --mode pose_delta --suite libero_spatial \
  --tasks 0-9 --episodes 0-9 --model Qwen/Qwen3.8-27B --base-url http://127.0.0.1:8010/v1 \
  --out runs/pose_delta

# absolute pose tools on any OpenAI-compatible endpoint
OPENAI_BASE_URL=... OPENAI_API_KEY=... python -m loongforge.embodied.agent.run --mode pose \
  --suite libero_spatial --tasks 0 --episodes 0-4 --model <model> --max-image-messages 3 --out runs/pose
```

### RoboDojo (Agent Track)

Supports dual-arm ARX X5 (`left`/`right`), RGB-only by default (matching `arx_x5.yml`
and the official `GPT-6 Astra` baseline; pass `--depth` to enable metric depth + `pixel_to_world`),
and built-in model presets for `gpt-6-astra` (Responses API) and `deepseek-v4.1-flash` (Chat Completions API).

```bash
# 1) View the community Agent Track leaderboard snapshot (https://robodojo-benchmark.com/leaderboard#agent)
python -m loongforge.embodied.agent.benchmark_robodojo leaderboard --include-starred

# 2) Run in-process inside a RoboDojo / Isaac Sim Python environment and compare automatically
OPENAI_BASE_URL=... OPENAI_API_KEY=... ROBODOJO_ROOT=/path/to/RoboDojo \
  python -m loongforge.embodied.agent.benchmark_robodojo run \
  --preset gpt-6-astra --suite memory --tasks all --episodes 0-9 --out runs/robodojo_astra

OPENAI_BASE_URL=... OPENAI_API_KEY=... ROBODOJO_ROOT=/path/to/RoboDojo \
  python -m loongforge.embodied.agent.benchmark_robodojo run \
  --preset deepseek-v4.1-flash --suite open --tasks align_blocks,general_pickup --episodes 0-9 \
  --out runs/robodojo_deepseek

# 3) Compare one or more runs (LoongForge results.jsonl OR RoboDojo eval_result/RoboDojo/)
python -m loongforge.embodied.agent.benchmark_robodojo compare \
  --run "LoongForge (GPT-6 Astra)=runs/robodojo_astra" \
  --run "LoongForge (DeepSeek V4.1 Flash)=runs/robodojo_deepseek" \
  --include-starred --out runs/robodojo_comparison.md

# 4) Or plug into RoboDojo's official `robodojo.sh eval` via XPolicyLab
python -m loongforge.embodied.agent.benchmark_robodojo install-xpolicylab \
  --xpolicylab-root /path/to/RoboDojo/XPolicyLab --policy-name LoongForge_Agent
```

Each episode writes `<out>/<suite>/<task>/init<i>/` with `result.json`,
`trace.jsonl` (tool calls or actions), `transcript.jsonl` (LLM messages, images
as frame names) and `frames/`. `<out>/results.jsonl` has one line per episode;
finished episodes are skipped on rerun.

```bash
python -m pytest loongforge/embodied/agent/unit_tests
```

## Not yet included

Code direct drive (`run_program` in a sandbox), offline programs and the RSI
loop, the Sys2 + Sys1 mode (`vla_act` via the eval `PolicyClient`), and parallel
episode launch.
