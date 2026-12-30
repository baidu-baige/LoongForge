# RoboDojo closed-loop evaluation

Run the three processes on the same host with the repository root on `PYTHONPATH`.
Use the training environments for OpenPI and Qwen, and the RoboDojo Isaac Sim
environment for the evaluator. Set `PI05` to the dedicated RoboDojo π0.5 checkpoint
(step 59999, including its normalization assets), `QWEN` to Qwen2.5-VL-3B-Instruct,
`ROBODOJO_ROOT` to the simulator checkout and `SAM3_URL` to the running
[SAM3 service](../../../../loongforge/embodied/agent/services/sam3_server.py).

## Frozen control

In each shell set `N=examples/embodied/hier_distill/native`. Start each command
in its own shell. Select available devices with `CUDA_VISIBLE_DEVICES`.

```bash
python "$N/eval_server.py" sys1 --checkpoint "$PI05"
python "$N/eval_server.py" sys2 --model "$QWEN"
python "$N/evaluate.py" run --sam3-url "$SAM3_URL" --out frozen \
  --tasks insert_tubes,stack_bowls --episodes 1
```

Both models run inference. Qwen chooses when to call Sys1. The planner uses
greedy generation with at most 192 new tokens, keeps the first and latest
three observations, and allows up to 100 motion turns. Sys1 predicts 50
actions and replans every 10 executed steps. Omitting `--sam3-url` disables
SAM3 for all tasks in that run.

## Compare checkpoints

Restart both servers for each run, keeping the same evaluation settings.
Use a fresh `--out` directory per run. `RUN` is the training output directory.

| Policy | Server arguments |
| --- | --- |
| Original Sys1 | `sys1 --checkpoint "$PI05"` |
| Stage 2 or Stage 3 action head | `sys1 --checkpoint "$PI05" --action-head "$RUN/sys1/native.npz"` |
| Full Qwen checkpoint | `sys2 --model "$RUN/sys2/model"` |
| Qwen with LoRA | `sys2 --model "$QWEN" --adapter "$RUN/sys2/adapter"` |

For the 320-episode comparison, use these arguments **for every run**, including
the frozen control. Each task uses layout IDs 0–9 with environment seed 0.

```bash
TASKS=align_blocks,arrange_largest_number,arrange_largest_number_random,build_tower
TASKS+=,classify_objects,classify_objects_by_language,cover_blocks,fold_clothes,fold_clothes_random
TASKS+=,general_pickup,hang_mugs,insert_tubes,make_toast,match_and_pick_from_conveyor,organize_table
TASKS+=,pack_objects_into_box,pick_from_conveyor_by_image,plug_in_charger,pour_balls_into_vase
TASKS+=,pour_liquid_into_cup,pour_liquid_into_cup_random,put_bottles_into_dustbin,solve_equation
TASKS+=,sort_nesting_dolls_by_size,stack_blocks,stack_blocks_by_language,stack_bowls,stack_bowls_random
TASKS+=,store_laptop_and_headphones,store_laptop_and_headphones_random,swap_blocks,sweep_blocks
python "$N/evaluate.py" run --sam3-url "$SAM3_URL" --tasks "$TASKS" --episodes 10 --out "$OUT"
```

After completing `before`, `after` and `control` runs, compare them with

```bash
python "$N/evaluate.py" compare before after control
```

Each run stores server metadata in `config.json`, per-case results in
`results.jsonl`, and traces under each task. Comparison rejects incomplete
or duplicate cases and mismatched instructions or budgets. It reports
success rate (%) and mean score (0–100). `gained` and `lost` count successful
cases added and lost relative to the first run. The task list overlaps
with training demonstrations, so these are in-distribution results.
