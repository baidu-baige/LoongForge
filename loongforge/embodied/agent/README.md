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

### RoboDojo with a VLA policy

`--mode hier` lets the LLM delegate motion to a VLA through `vla_act` while
retaining direct `move_eef` control. Start a compatible joint-space policy
server and pass `--embodiment robodojo --mode hier --vla-endpoint ws://HOST:PORT`
to `loongforge.embodied.agent.run`. The default `--vla-type` is `pi05`.

## Optional program self-improvement

`rsi.loop` evaluates RoboDojo task programs on development layouts, accepts
improvements, and rolls back regressions. It can score the selected program on
separate holdout layouts and reduce runtime model help across accepted versions.

### Program experience and shared skills

- `--experience-dir` saves complete task programs, development scores, and
  acceptance or rollback decisions. A later run of the same task and compatible
  configuration can use these records as examples when writing a new program.
  See [program experience](rsi/EXPERIENCE.md).
- `--skill-library` enables reuse of Python helpers across compatible tasks.
  With ten `--skill-verify` layouts, three independent development layouts
  demonstrating a measured grasp and lift enable extraction. Publication
  requires eight successful lifts on ten fresh layouts with zero runtime
  model calls. See [measurement and transfer rules](rsi/SKILLS.md).
- `--method-library` shares topic-based Markdown methods derived from published
  skill cards. The program writer and the `hier` planner receive them as
  guidance; see [shared methods](rsi/METHODS.md).

For example, use a configured RoboDojo environment, SAM3 service, and model
endpoint to discover skills while solving `stack_blocks`:

```bash
python -m loongforge.embodied.agent.rsi.loop \
  --task stack_blocks --dev 0-4 --skill-verify 5-14 --holdout 15-19 \
  --transfer-task stack_blocks_random --transfer-layouts 0-4 --method-verify 5-9 \
  --env-seed 0 --depth --model gpt-6.3-astra --api-style responses --max-asks 0 \
  --skill-library runs/shared_skills --method-library runs/shared_methods \
  --experience-context robodojo-arx-rgbd-v1 --out runs/stack_blocks_discovery
```

To reuse skills, run a later task with the same `--skill-library` and compatible
`--experience-context`, and choose a fresh `--out`. The loop matches the task
name and recipe against skill names, triggers, and tags. It filters by execution
compatibility and layout exposure before showing the model up to
`--skill-top-k` cards. The runner bundles referenced helpers and records actual
calls in each episode. Direct `run --mode program` can resolve a helper by name
with the same library and `--skill-context`. The `hier` mode delegates to
VLA policies through `vla_act`. Shared skill lookup is available in Program mode.

A 20-run GPT 6.2 Sol RoboDojo batch produced 204 judged episodes with zero
runtime model calls. One `general_pickup` helper passed four of five independent
layouts and was published. A later `stack_blocks` run called it successfully on
one holdout layout, where the overall stacking task failed.
See [skill verification, storage, and reuse](rsi/SKILLS.md).

## Not yet included

Secure code-execution isolation and parallel episode launch.

<details>
<summary>RSI evaluation notes from dev_agent</summary>

<file>
     1→# 一、结论
     2→* **直驱**在布局 0–4 上已经是 **5/5**，每局调用模型 34.2 次、输入约 91 万 token、耗时 7–42 分钟（平均 16 分钟）。
     3→* **接入 RSI 后**，程序写了 8 版：成功数 0/4 → 2/5 → 3/5 → 4/5 →（3/5，回滚）→ 4/5 →（3/5，回滚）→ **5/5**；每局模型调用 34.2 → 17.2 → 4.8 → **0**（第 4 版起一直是 0）。
     4→* 最好的第 8 版是**纯程序**，每局约 2 分钟。它在布局 0–4 上只是**追平**直驱（直驱已满分，没有提升空间），所以 RSI 在这个任务上的价值是"省"：同样 5 局，直驱共 171 次调用、约 455 万输入 token、约 80 分钟；第 8 版 0 次调用、约 10 分钟。
     5→* **但第 8 版在没参与迭代的布局 5–9 上只有 2/5**。失败的 3 局分两类：
     6→    * 布局 6、7：有一块积木在两臂中间（中线）附近，右臂能移到它上方，但最后 1–1.5 cm 的"对准"被运动规划器拒绝；程序在这一步没有后备方案，直接放弃。布局 0–4 里只有布局 2 有中线积木，程序是照着那一局的情况补的方案，换个位置就不适用。
     7→    * 布局 9：三块都放了，程序以为完成并回了原位，但第三块松手时把塔压塌了，程序没有检查。
     8→* **早期版本比直驱差**（第 1 版 0/4）主要有两个原因：每次抓、放都要单独交接给模型，35 次额度两块积木就用掉约 21 次，出一次错就没有余量；程序自己加的"把底座搬到中间再叠"的规则经常够不着。
     9→
    10→实验局限性：
    11→
    12→1. **模型不一致**：请求的是 `gpt-6-astra`。执行时用过模型且有记录的 14 局（第 1–3 版）里，12 局全部由 `gpt-6.1-sol` 应答，1 局全部由 `gpt-6-astra` 应答（第 3 版布局 1），1 局两者都有（第 3 版布局 0）。第 1 版布局 3 因接口报错没有记录。`summary.json` 里还列了 `gpt-6.1-sol-2026-09-29`，各局记录里没有这个名字，来源未核实（写程序的 8 次调用由谁应答没有逐次记录）。直驱那一批请求的也是 `gpt-6-astra`，当时没有记录实际应答的模型。
    13→2. **每格只有 1 局，结果有运气成分**：第 7 版和第 8 版在布局 1 上走的是同一段代码，第 7 版塔塌了、第 8 版没塌（见 6.6）。
    14→3. **直驱没有在布局 5–9 上跑过**，所以"2/5"没有直驱对照，不能说直驱在这 5 个布局上一定更好。
    15→4. 第 1 版有 1 局（布局 3）因接口报错（单次请求图片数超过 50 张）未计入，所以是 0/4 而不是 0/5。
    16→
    17→# 二、任务目标
    18→官方指令原文：
    19→
    20→> Stack the three blocks with different textures.
    21→
    22→桌上有 3 个纹理不同的小积木，机器人要把它们叠成一摞。叠的顺序不限。
    23→
    24→判定成功的条件（来自官方任务代码 `task/RoboDojo/tasks/stack_blocks.py`）：
    25→
    26→* 三块积木**叠在一起**：相邻两块的水平偏差不超过半个积木边长（按积木大小分别是 1.5 / 1.75 / 2.0 cm），且上面一块至少高出 0.5 cm。
    27→* 两只手臂**回到初始位置**（各方向偏差不超过 15 cm，姿态偏差不超过 20 度）。
    28→* 一局最多 **550 个仿真步**，用完即结束。
    29→
    30→官方过程分：
    31→
    32→|得分|条件|
    33→|-|-|
    34→|0|没有叠起任何两块|
    35→|15|任意两块叠在一起，且夹爪已松开|
    36→|100|三块都叠在一起，机器人回到原位|
    37→
    38→这个任务看起来简单，但从后面的结果看，难点有两个：**积木在两臂中间时够不着**，以及**放第三块时不能把塔碰倒**。
    39→
    40→# 三、各个布局的差异
    41→"布局"是官方预先生成的初始摆法，编号就是第几个文件（`Assets/Eval_Layout/RoboDojo/arx_x5/0/stack_blocks_<编号>.json`）。
    42→
    43→我逐项比对了布局 0–9 的文件：桌子、房间、光照完全一样；**不同的是三块积木的位置、纹理和大小**。没有两个布局是完全相同的。
    44→
    45→坐标说明：x 是左右（左臂初始在 x = -0.30，右臂在 x = +0.30，中线是 x = 0）；y 是前后（手臂初始在 y = -0.20，数值越大离机器人越远）。积木边长是我按布局文件推算的（同一布局的三块一样大）。
    46→
    47→|布局|积木边长|三块积木的位置 (x, y)，单位米|分布|
    48→|-|-|-|-|
    49→|0|3.5 cm|(0.24, -0.23)、(0.38, -0.17)、(0.32, -0.05)|全在右边|
    50→|1|3.5 cm|(0.25, -0.07)、(0.19, -0.10)、(0.28, -0.18)|全在右边|
    51→|2|3 cm|(-0.26, -0.01)、(**0.01**, -0.02)、(-0.30, -0.16)|左 2 块，**中线 1 块**且靠前|
    52→|3|3 cm|(0.44, -0.12)、(0.31, -0.13)、(-0.22, -0.15)|右 2 左 1|
    53→|4|3.5 cm|(0.40, -0.14)、(-0.44, -0.06)、(0.16, -0.17)|右 2 左 1|
    54→|5|3.5 cm|(-0.08, -0.00)、(0.17, -0.09)、(-0.26, -0.00)|左 2 右 1，左边一块离中线 8 cm 且靠前|
    55→|6|3.5 cm|(0.30, -0.08)、(**0.03**, -0.06)、(0.14, -0.13)|右 2 块，**中线 1 块**|
    56→|7|3.5 cm|(-0.34, -0.11)、(**-0.02**, -0.07)、(0.26, -0.23)|左、**中线**、右各 1 块|
    57→|8|4 cm|(0.29, -0.04)、(-0.24, -0.12)、(-0.31, -0.04)|右 1 左 2|
    58→|9|3 cm|(-0.14, -0.03)、(0.37, -0.15)、(0.26, -0.14)|左 1 右 2|
    59→
    60→![](img/layouts.jpg)
    61→图：布局 0–9 的开局（头部相机视角）。上排是迭代用的布局 0–4，下排是检验用的布局 5–9。括号里是积木边长。
    62→
    63→由此有三点要注意：
    64→
    65→* **用来迭代的布局 0–4 里，只有布局 2 有一块积木在中线附近**（离中线 1 cm）；而布局 5–9 里有两个（布局 6 离中线 3 cm，布局 7 离中线 2 cm），布局 5 还有一块离中线 8 cm。中线附近正是两只手臂都很难够到的地方。
    66→* 4 cm 的大积木只在布局 8 出现，迭代时没见过。
    67→* 布局差异比较大（位置随机、要不要用两只手都不一样），所以"在 0–4 上 5/5"不代表在别的布局上也行。
    68→
    69→# 四、直驱基线：5/5
    70→做法：模型看着 3 个相机的画面，每次调用决定机械臂下一步移到哪，一步步做完整个任务。
    71→
    72→|布局|结果|得分|模型调用|仿真步|耗时|被拒|过程|
    73→|-|-|-|-|-|-|-|-|
    74→|0|**成功**|100|23|234|7.5 分钟|0|只用右臂，一次做完|
    75→|1|**成功**|100|41|543（上限 550）|14.3 分钟|6|只用右臂。中途一次抓空，手臂卡在关节极限，退回原位重来，最后只剩 7 步|
    76→|2|**成功**|100|40|416|42.0 分钟|6|只用左臂。第一次抓空；中线那块垂直够不着，**把手腕前倾 25 度**才够到；第一次叠歪了，又把底下那块拿起来放到最上面|
    77→|3|**成功**|100|35|406|8.6 分钟|1|两只手同时各抓一块，左手把一块放到中间当底座，右手叠另外两块|
    78→|4|**成功**|100|32|326|7.4 分钟|2|左手拿着积木够不到右边的塔，改成放在中间，右手接过去再叠|
    79→
    80→![](img/direct_final.jpg)
    81→图：直驱 5 局最后存下来的头部相机画面，三块积木都已叠好（部分画面里手臂还在回原位的途中）。
    82→
    83→几点观察：
    84→
    85→* 直驱 5 局全部成功，但过程并不轻松：布局 1 只剩 7 步，布局 1、2 各有 6 次动作被拒，布局 2 靠临时想出“手腕前倾”才够到中线积木。
    86→* 布局 2 耗时 42 分钟，明显比其他局长，原因未核实。
    87→* 这些临场应变（抓空了重来、够不着就换姿态、叠歪了重叠）是直驱成功的关键，也是后面程序最难学到的部分。
    88→
    89→# 五、RSI 是怎么做的
    90→一句话：**让模型把经验写成代码，程序搞不定的地方先请模型帮忙，然后逐轮减少帮忙，直到完全不用模型。**
    91→
    92→1. **提炼第 1 版**：把直驱的 3 局记录（布局 0、3、4，都是成功局）交给模型，让它写出第 1 版程序。注意布局 1、2 的直驱记录没有用到。
    93→2. **执行**：程序在布局 0–4 上各跑 1 局。程序可以把某个小目标“交接”给模型去做，也可以向模型提问（比如“抓住了吗”），但每局有调用次数上限（额度）。程序提前结束而任务没成功、还有额度时，系统会把剩下的任务整个交给模型。
    94→3. **改进**：把这 5 局的日志（失败的优先）交给模型，让它写下一版；上一版被接受时把额度减半左右。
    95→4. **把关**：新版本在同样的 5 个布局上跑，比当前最好的版本好才接受，否则回滚（下一版仍从最好的版本出发）。
    96→5. **检验**：最后拿最好的版本在布局 5–9 上跑一次，结果不再用于改代码。
    97:98→
    98→第 1 版的额度是 35 次，等于用来提炼的 3 局直驱记录里调用最多的那一局。额度变化：35 → 35 → 9 → 0（第 4 版起）。第 8 版在布局 0–4 上全部成功且不用模型，循环提前结束，没有跑第 8 轮。
    99:99→
   100:100→# 六、逐代结果
   101:101→## 6.1 总表
   102:102→✓ 表示成功，✗ 后面的数字是得分，“—”表示这一局因接口报错未计入。
   103:103→
   104:104→|版本|把关|每局额度|布局 0（全右）|布局 1（全右）|布局 2（左 2 + 中线 1）|布局 3（右 2 左 1）|布局 4（右 2 左 1）|成功|每局实际调用|每局耗时|
   105:105→|-|-|-|-|-|-|-|-|-|-|-|
   106:106→|直驱|—|不限|✓|✓|✓|✓|✓|5/5|34.2|16.0 分钟|
   107:107→|第 1 版|基线|35|✗ 15|✗ 15|✗ 15|—|✗ 15|0/4|34.2|8.2 分钟|
   108:108→|第 2 版|接受|35|✓|✓|✗ 0|✗ 15|✗ 15|2/5|17.2|4.2 分钟|
   109:109→|第 3 版|接受|9|✗ 15|✓|✗ 0|✓|✓|3/5|4.8|2.6 分钟|
   110:110→|第 4 版|接受|0|✓|✓|✗ 0|✓|✓|4/5|0|1.7 分钟|
   111:111→|第 5 版|**回滚**|0|✓|✓|✗ 15|✓|✗ 15|3/5|0|1.4 分钟|
   112:112→|第 6 版|接受|0|✓|✓|✗ 15|✓|✓|4/5|0|1.9 分钟|
   113:113→|第 7 版|**回滚**|0|✓|✗ 15|✗ 0|✓|✓|3/5|0|1.9 分钟|
   114:114→|第 8 版|接受|0|✓|✓|✓|✓|✓|**5/5**|**0**|2.0 分钟|
   115:115→
   116:116→说明：
   117:117→
   118:118→* 第 2 版的把关是在两版都有结果的 4 个布局上比的（2/4 对 0/4），因为第 1 版的布局 3 没有结果。
   119:119→* 第 6 版和第 4 版同为 4/5，因为平均得分更高（83 对 80，布局 2 从 0 分变成 15 分）而被接受。
   120:120→* 可以看到**布局 2（中线有积木）从第 1 版一直失败到第 7 版**，第 4 版以后的迭代基本都在解决这一局。
   121:121→
   122:122→每局里“谁在动手”的变化（平均每局；程序动作包含被拒的）：
   123:123→
   124:124→|版本|程序走的动作|其中被拒|模型走的动作|向模型提问|交接给模型的调用|仿真步|
   125:125→|-|-|-|-|-|-|-|
   126:126→|第 1 版|19.8|2.8|29.2|1.25|33.0|407|
   127:127→|第 2 版|42.2|2.4|11.8|4.8|12.4|478|
   128:128→|第 3 版|42.8|2.0|2.6|2.0|2.8|394|
   129:129→|第 4 版|41.8|0.8|0|0|0|290|
   130:130→|第 5 版（回滚）|78.8|1.8|0|0|0|473|
   131:131→|第 6 版|47.0|1.6|0|0|0|323|
   132:132→|第 7 版（回滚）|45.4|2.0|0|0|0|320|
   133:133→|第 8 版|52.6|1.2|0|0|0|351|
   134:134→
   135:135→## 6.2 第 1 版：程序搭骨架，每次抓和放都交接给模型（0/4）
   136:136→**程序自己做的**：问模型一次“三块积木分别叫什么、谁在下面”；用分割模型（SAM3）按名字找到积木、算出位置；把手移到积木或塔的上方；抬起、搬运、回原位。如果积木分布在中线两侧，就先把底座搬到中间位置再叠。
   137:137→
   138:138→**交给模型的**：每一次“对准并抓住”和每一次“放下并松手”，每次交接最多 6 次调用。
   139:139→
   140:140→```python
   141:141→# 第 1 版的“抓积木”：程序只把手移到积木上方，对准、下降、合爪全交接给模型
   142:142→def grasp(block, arm):
   143:143→    ...
   144:144→    approached = travel(label, arm, z=clear_z)
   145:145→    if approached:
   146:146→        approached = travel(label, arm, x=block["x"], y=block["y"])
   147:147→    if not assist(
   148:148→        label,
   149:149→        "With the %s arm, grasp the %s on the table, measured near "
   150:150→        "x=%.4f y=%.4f, top_z approximately %.4f. %s "
   151:151→        "Use the cameras for final alignment, lower the straight-down "
   152:152→        "jaws around its side faces, and close. ..." % (...),
   153:153→        6,                                   # 每次交接最多 6 次调用
   154:154→    ):
   155:155→        return False
   156:156→```
   157:157→**结果 0/4，4 局都是 15 分（只叠起两块），另有 1 局报错未计入。每局调用 34.2 次，和直驱一样多。**
   158:158→
   159:159→* 布局 0：两块积木的抓、放共 4 次交接，用掉 21 次调用，模型报告“已放好”。程序回原位后任务没判成功；系统把剩下的任务交给模型（还剩 13 次），模型看到第三块“在塔旁边而不是塔上”，重叠过程中 13 次用完。
   160:160→* 布局 1：放第三块的那次交接里，模型报告“下降时碰到了塔，塔散了”并放弃；剩下 13 次调用不够重叠。
   161:161→* 布局 2：程序要把底座搬到中间，但左臂的搬运被拒；模型帮忙放好后，程序抬手又被拒 4 次，程序结束。接手的模型叠起了两块，但第三块（中线那块）“两只手的接近都被拒”，主动放弃。
   162:162→* 布局 4：SAM3 找错了两块积木的位置（“gray block”被定位到 (-0.84, 0.61)，得分只有 0.33，而布局文件里它在 (-0.44, -0.06)；另一块的 y 偏了约 29 cm），程序据此算出的叠放点在 y = +0.20，够不着，搬运被拒 4 次。接手的模型用完剩下的 23 次调用，只叠起两块。
   163:163→* 布局 3：程序结束后把任务交给模型时，接口报错“图片数超过 50 张”，这一局没有结果。
   164:164→
   165:165→**为什么反而比直驱差**：
   166:166→
   167:167→* 直驱是一口气做完，没有额度限制（布局 1、2 实际用了 41、40 次）。第 1 版把任务切成一段段交接，每段约 5 次调用，两块积木就用掉 21 次；35 次额度下只要出一次错就没有余量重来。
   168:168→* 程序加了一条直驱没有的规则（积木在两侧时先把底座搬到中间），而程序自己的搬运路线经常被拒，位置测量也会出错。
   169:169→
   170:170→## 6.3 第 2 版：抓和放收归程序，模型只负责“检查”和“补救”（2/5）
   171:171→**改了什么**（模型写新版本时附的说明）：
   172:172→
   173:173→* 常规的抓、抬、下降、松手、撤手都改成程序按测量值自己做。
   174:174→* 记下积木在夹爪里的位置偏差，每放完一块重新测量塔的位置。
   175:175→* 垂直抬手被拒时，先往手臂自己那一侧退，而不是重复同一个动作。
   176:176→* 模型只用来：认积木、检查“抓住了吗 / 叠稳了吗”、补救失败的步骤。
   177:177→
   178:178→```python
   179:179→# 第 2 版：程序自己下降、合爪；抓完问模型“抓住了吗”，没抓住才交接
   180:180→if autonomous:
   181:181→    autonomous = travel(label + " descend", arm, z=grip_z + 0.012)
   182:182→if autonomous:
   183:183→    autonomous = move(label + " close", arm, z=grip_z, gripper=0)
   184:184→...
   185:185→reply = ask('Is the %s securely held above the table by the %s gripper? '
   186:186→            'Return {"held":true} or {"held":false}.' % (...))
   187:187→if reply.get("held") is False:
   188:188→    if not assist("recover grasp",
   189:189→                  "With the %s arm securely grasp and lift the %s. ..." % (...), 8):
   190:190→        return False
   191:191→```
   192:192→**结果 2/5，每局调用从 34.2 降到 17.2。**
   193:193→
   194:194→* 布局 0、1 成功，各用 17 次调用：5 次提问 + 1 次 12 次调用的“修塔”交接（程序放完第二块后问模型“叠稳了吗”，模型答“没有”，于是交接给模型重放。模型这个判断是否属实未核实）。
   195:195→* 布局 2（0 分）：左臂把底座搬到中间后，回原位的平移被拒 3 次；交接和随后的接手共用完 35 次调用，一块也没叠起来。
   195:195→* 布局 3、4（各 15 分）：**仿真步用完**（550 步），不是额度用完。程序自己的动作太费步数（下一版的说明里写的原因是“反复让手臂回原位、重新准备”），叠到第三块时步数没了。这两局分别只用了 6 次、11 次调用。
   196:196→
   197:197→**暴露的问题**：程序动作太费步数；两块叠完后还要靠模型修。
   198:198→
   199:199→## 6.4 第 3 版：省步数，用夹爪开度代替提问（3/5）
   200:200→**改了什么**：
   201:201→
   202:202→* 省步数：积木都在同一侧时底座不动；不再反复回原位。
   203:203→* 用两个相机（头部 + 手腕）测量积木高度，不再用模型估的高度。
   204:204→* 抓没抓住改用**夹爪合拢后的开度**判断，只有不确定时才问模型。
   205:205→
   206:206→```python
   207:207→# 第 3 版：夹爪没完全合拢 = 夹住了东西；不再每次问模型
   208:208→opening = s[arm + "_gripper"]
   209:209→held = opening > 0.07
   210:210→if not held:
   211:211→    reply = ask('Is the %s actually securely held by the %s arm, '
   212:212→                'or still on the table? ...' % (...))
   213:213→    held = reply.get("held", False)
   214:214→if not held:
   215:215→    ...                                      # 张开，夹爪转 90 度再抓一次
   216:216→    if api.state()[arm + "_gripper"] <= 0.07:
   217:217→        if not assist("recover missed grasp", "...", 5):   # 还不行才交接
   218:218→            return False
   219:219→```
   220:220→**结果 3/5，每局调用从 17.2 降到 4.8。**
   221:221→
   222:222→* 布局 1、3、4 成功，每局只问了 2 个问题（开头认积木、结尾问“三块叠好了吗”），模型没有动过手。
   223:223→* 布局 0（15 分）：程序把两块的塔高估成 5 cm（按布局文件推算实际是 7 cm），放第三块时压得过深，最后一步的到位误差 6.9 mm、姿态偏了 1.2 度；松手后分割模型在离塔约 6 cm 的地方找到了这块积木。模型确认“三块并排在桌上”，修复用完了 9 次额度。
   223:223→* 布局 2（0 分）：靠前的积木对准被拒 3 次，交接给模型抓住了；中线那块 5 次接近全被拒，这时只剩 2 次调用，不够。
   224:224→
   225:225→**暴露的问题**：塔的高度估低了会把塔压倒（这个问题到第 8 版也没有根治，见第七节）；中线的积木够不着。
   225:225→
   226:226→## 6.5 第 4 版：去掉所有模型调用（4/5）
   227:227→**改了什么**：
   228:228→
   229:229→* 额度降到 0，**删除全部模型调用**。认积木不再问模型，改成用 19 个固定的名字（“block”、“cube”、“white block”……）逐个让 SAM3 去找，取得分最高的 3 个。
   230:230→* 积木分布在两侧时，统一在靠近机器人的中间位置（y ≈ -0.23）叠，两只手都够得着。
   231:231→* 抓空了由程序自己处理：张开夹爪、重新测量位置、再抓一次。
   232:232→
   233:233→```python
   234:234→# 第 4 版：没有任何模型调用；抓空就重新测量位置再试一次
   235:235→for attempt in range(2):
   236:236→    d = nearby(b, b["h"])                    # 用分割服务重新找这块积木
   237:237→    if d:
   238:238→        b["x"], b["y"] = map(float, d["center"][:2])
   239:239→    ...                                      # 对准、下降
   240:240→    if not move("pick close", arm, z=grip, gripper=0):
   241:241→        return False
   242:242→    ...
   243:243→    if api.state()[arm + "_gripper"] > 0.07: # 夹住了
   244:244→        return True
   245:245→    if not move("missed grasp reopen", arm, gripper=1):
   246:246→        return False
   247:247→    calibrate(arm, [b])
   248:248→return False
   249:249→```
   250:250→**结果 4/5，0 次模型调用。**
   251:251→
   252:252→* 布局 0、1 各约 220 步，布局 3、4 各约 445 步，都留有余量。
   253:253→* 布局 2（0 分）：程序把中线那块（x = 0.007）按“x 大于 0 就归右手”分给了右臂，并选它当底座。右臂去够它，4 次全部被拒，程序在第 65 步放弃并回原位。
   253:253→
   254:254→**暴露的问题**：中线积木归谁、怎么够。之后 4 个版本都在解决这一个问题。
   254:254→
   255:255→## 6.6 第 5–8 版：围绕“中线积木”的四次尝试
   256:256→**第 5 版（回滚，3/5）**：模型认为失败是因为右臂“直接横穿”到中间，于是重写了程序（389 行 → 317 行）：所有情况都在中间叠，所有接近都先绕到靠后的位置（y = -0.15）再过去。结果：
   255:255→
   256:256→* 绕路让动作数几乎翻倍（每局 41.8 → 78.8 个），布局 0 从 220 步涨到 427 步；布局 4 在第三块松手后 550 步用完，没来得及回原位（得 15 分）。
   257:257→* 布局 2 的中线积木仍然分给右臂，仍然被拒 4 次（15 分）。
   258:258→* 比第 4 版差，回滚。
   259:259→
   260:260→**第 6 版（接受，4/5，平均得分 80 → 83）**：从第 4 版出发，只改归属规则——离中线 7.5 cm 以内的积木，归积木多的那一侧的手臂；并增加“压低高度再靠近”“从后方绕过去”两种备选路线。
   261:261→
   262:262→```python
   263:263→# 第 6 版：中线附近的积木归“积木多的那一侧”
   264:264→side_counts = {"left": sum(b["x"] < middle - 0.075 for b in blocks),
   265:265→               "right": sum(b["x"] > middle + 0.075 for b in blocks)}
   266:266→shared_owner = max(("right", "left"), key=lambda a: side_counts[a])
   267:267→for b in blocks:
   268:268→    if abs(b["x"] - middle) <= 0.075:
   269:269→        b["arm"] = shared_owner
   270:270→    else:
   271:271→        b["arm"] = "left" if b["x"] < middle else "right"
   272:272→```
   273:273→布局 2 变成全部由左臂做，不用搬底座：左臂先叠好了两块（15 分），但去够中线那块时，三种路线共被拒 6 次，放弃。
   274:274→
   275:275→**第 7 版（回滚，3/5）**：反过来试——把靠前的中线积木交给对面的手臂，再加一种“夹爪转 90 度”的接近方式。结果：
   275:275→
   276:276→* 布局 2：右臂被拒 10 次，一块没叠（0 分），比第 6 版更差。
   277:277→* 布局 1（15 分）：这一局没有中线积木，走的代码和第 6、8 版相同，三块都放了、手臂也回了原位，但**第三块松手后塔塌了**。这一局程序测到的底座高度是 2.8 cm（第 8 版同一局是 3.0 cm），第三块因此多压了 2 mm，最后一步到位误差 5.7 mm、姿态偏 0.9 度（第 8 版是 3.9 mm、0.6 度）。也就是说，**这一局的失败和这一版的改动无关，是测量波动造成的**。
   278:278→
   279:279→**第 8 版（接受，5/5）**：从第 6 版出发，只加一个后备方案——垂直姿态够不着时，**把夹爪前倾 20 度（不行再试 35 度）伸过去**抓住积木，先放到离自己近的空桌面上，再按正常方式垂直抓起来去叠。
   280:280→
   281:281→```python
   282:282→# 第 8 版：垂直够不着时，前倾夹爪去够，抓回来放到近处，再正常抓
   283:283→def pick(b, arm):
   284:284→    ...
   285:285→    if not pick_view(b, arm):                # 垂直移不到积木上方
   286:286→        if not stage_tilted_retrieval(b, arm):
   287:287→            return False
   288:288→...
   289:289→# stage_tilted_retrieval 里：
   290:290→for pitch in (20, 35):
   291:291→    if not move("tilt reach rotation", arm, pitch_deg=pitch, gripper=1):
   292:292→        continue
   293:293→    if travel("tilt forward reach", arm, x=b["x"], y=b["y"]):
   294:294→        reached = True
   295:295→        break
   296:296→```
   297:297→布局 2 成功：左臂叠好两块后，垂直接近中线积木被拒 6 次，改用前倾 20 度一次够到，抓回、放近、重抓、叠上，共 433 步（上限 550）。其余 4 局和第 6 版基本一样（219–445 步）。
   298:298→
   299:299→![](img/v8_storyboard.jpg)
   300:300→图：第 8 版在布局 2 上的执行过程。1 开局；2 左臂叠好两块；3 夹爪前倾去够中线的积木；4 抓回来放在近处的桌面上；5 重新垂直抓起，放到塔顶；6 完成，手臂回到原位。
   300:300→
   301:301→值得一提的是：**直驱在布局 2 上也是靠“手腕前倾 25 度”够到中线积木的**（见第四节），但那一局的记录没有用来提炼第 1 版；RSI 花了 5 个版本才自己找到同样的办法。
   301:301→
   302:302→# 七、最终检验与成本对比
   303:303→## 7.1 布局 5–9：2/5
   304:304→第 8 版不用模型，所以没有额外的“关掉模型”测试。逐局结果（都是 0 次模型调用）：
   305:305→
   306:306→|布局|结果|得分|仿真步|被拒|过程|
   307:307→|-|-|-|-|-|-|
   308:308→|5|**成功**|100|489|4|右臂把底座搬到中间，左臂叠另外两块。离中线 8 cm 的那块：高处接近被拒 2 次，压低后够到；抬起被拒 2 次，先后退再抬起|
   309:309→|6|失败|15|141|5|右臂叠好两块后去抓中线那块：移到了它上方，但对准被拒 2 次，放弃；回原位也被拒 3 次|
   310:310→|7|失败|15|349|7|左、右臂在中间叠好两块后，右臂去抓中线那块：高处被拒 2 次，压低后移到上方，对准又被拒 2 次，放弃；回原位被拒 3 次|
   311:311→|8|**成功**|100|436|0|4 cm 的大积木，迭代时没见过，一次做完|
   312:312→|9|失败|15|472|0|三块都放了，手臂回了原位，程序打印“完成”；但第三块松手时塔塌了|
   313:313→
   314:314→![](img/holdout_fail.jpg)
   315:315→图：失败的 3 局。上排：布局 6、7 结束时右臂停在中线积木上方回不去；布局 9 叠好两块时。下排：布局 9 第三块压到塔上、松手后塔散开、最后三块并排在桌上。
   315:315→
   316:316→## 7.2 布局 6、7 为什么失败：中线积木“能看到、够不着”
   317:317→**和布局 0–4 的差别**：布局 0–4 里只有布局 2 有中线积木，位置是 (0.01, -0.02)，归左臂；布局 6 的在 (0.03, -0.06)、布局 7 的在 (-0.02, -0.07)，都归右臂，而且离机器人更近一些。
   318:318→
   319:319→**失败过程**（`program_stdout.txt`）：
   320:320→
   321:321→* 布局 6：右臂在 0.875 m 高度移到了 (0.0325, -0.073)，成功。重新测量后要往前挪 1.5 cm 对准到 (0.0328, -0.0584)，`pick alignment` 连续 2 次被拒 → `Pick failed: 2`。
   322:322→* 布局 7：高处接近被拒 2 次，压低到 0.811 m 后移到了 (-0.0216, -0.0701)。重新测量后要再往左挪 1 cm 到 (-0.0314, -0.0648)，`pick alignment` 连续 2 次被拒 → `Pick failed: 1`。
   323:323→* 两局里手臂都已经伸到极限，随后的抬手（`home clearance`）也被拒 3 次，右臂停在原地没有回去。
   324:324→
   325:325→**根本原因在代码结构**：第 8 版的“前倾去够”只挂在“移不到积木上方”这一步后面；而这两局是“移到上方成功、最后 1–1.5 cm 对准失败”，这一步失败后程序直接返回，没有任何后备：
   326:326→
   327:327→```python
   328:328→def pick(b, arm):
   329:329→    ...
   330:330→    if not pick_view(b, arm):                # 只有这一步失败才会用“前倾去够”
   331:331→        if not stage_tilted_retrieval(b, arm):
   332:332→            return False
   333:333→    ...
   334:334→    for attempt in range(2):
   335:335→        ...
   336:336→        if not travel("pick alignment", arm, x=b["x"], y=b["y"]):
   337:337→            return False                     # 对准被拒 → 直接放弃
   338:338→```
   339:339→布局 2 的中线积木更靠前，“移到上方”这一步就被拒了，正好触发后备方案；布局 6、7 的积木刚好在“上方够得到、再挪一点就够不到”的边界上。程序是照着布局 2 这一局的日志补的，只覆盖了它见过的那一种失败方式。
   340:340→
   341:341→## 7.3 布局 9 为什么失败：第三块把塔压塌，程序没有发现
   342:342→**失败过程**：左臂把底座搬到中间，右臂叠上第二块（此时画面里两块叠得很整齐，得 15 分），再把第三块放上去。画面显示第三块压在塔上时塔还是直的，**夹爪一松开塔就散了**；程序没有检查，打印 `Manipulation complete: True`，回原位，还剩 78 步。
   342:342→
   343:343→**依据和推断**：
   344:344→
   345:345→* 程序测到的积木高度普遍偏低。这一局三块实际是 3 cm，程序测到 2.4、2.2、2.4 cm，于是把两块的塔高算成 4.6 cm（实际 6 cm），第三块的松手高度定得偏低，等于把积木往塔里压。
   346:346→* 放第三块最后一步的到位误差（手臂被顶住、没到指定位置）在所有做到这一步的局里，这一局最大：
   347:347→
   348:348→|局|积木边长|程序估的两块塔高|实际|最后一步到位误差|姿态偏差|结果|
   349:349→|-|-|-|-|-|-|-|
   350:350→|第 8 版 布局 5|3.5 cm|5.8 cm|7 cm|3.4 mm|0.5 度|成功|
   351:351→|第 8 版 布局 2|3 cm|5.0 cm|6 cm|3.8 mm|0.6 度|成功|
   352:352→|第 8 版 布局 1|3.5 cm|5.8 cm|7 cm|3.9 mm|0.6 度|成功|
   353:353→|第 8 版 布局 0|3.5 cm|5.8 cm|7 cm|4.0 mm|0.6 度|成功|
   354:354→|第 8 版 布局 4|3.5 cm|5.8 cm|7 cm|5.3 mm|0.7 度|成功|
   355:355→|第 8 版 布局 3|3 cm|4.8 cm|6 cm|5.6 mm|0.7 度|成功|
   356:356→|第 8 版 布局 8|4 cm|6.4 cm|8 cm|5.9 mm|0.8 度|成功|
   357:357→|**第 8 版 布局 9**|3 cm|4.6 cm|6 cm|**6.6 mm**|**0.9 度**|**塔塌**|
   358:358→|第 7 版 布局 1|3.5 cm|5.6 cm|7 cm|5.7 mm|0.9 度|塔塌|
   359:359→|第 3 版 布局 0|3.5 cm|5.0 cm|7 cm|6.9 mm|1.2 度|塔塌|
   360:360→
   361:361→* 3 次塔塌都出现在“压得最深、夹爪被顶歪最多”的局里，所以我认为**最可能的原因是塔高估低、第三块压得过深**。但这是从日志对比得出的推断，没有做对照实验。
   362:362→* **和布局 0–4 的差别**：布局 9 本身并不特殊（和布局 3 同样大小、同样是“左 1 右 2”）。区别在于这一局测到的高度更低一点，落在了成功和失败的分界线另一边。也就是说，这个毛病在布局 0–4 上同样存在（成功的局到位误差也有 3–6 mm），只是那 5 局恰好没塌；第 7 版的布局 1 就塌过一次。
   363:363→* 第 3 版结尾会问模型“三块叠好了吗”，第 4 版去掉模型后这个检查也一起没了，程序没有补上自己的检查。
   364:364→
   365:365→## 7.4 成本对比
   366:366→
   367:367→||直驱|第 8 版程序|
   368:368→|-|-|-|
   369:369→|布局 0–4 成功|5/5|5/5|
   370:370→|布局 5–9 成功|没有跑|2/5|
   371:371→|每局模型调用|34.2 次|0|
   372:372→|每局输入 token|约 91 万|0|
   373:373→|每局耗时|平均 16.0 分钟（7.4–42.0 分钟）|平均 2.0 分钟（1.6–2.7 分钟）|
   374:374→|每局仿真步（布局 0–4）|234–543，平均 385|219–445，平均 351|
   375:375→|每局被拒动作（布局 0–4）|0–6 次|0–6 次（只有布局 2 有 6 次）|
   376:376→
   377:377→得到第 8 版的一次性成本：
   378:378→
   379:379→* 整个循环 172 分钟（其中第 1 版因接口报错跑了两遍，占 69 分钟）。
   380:380→* 写程序调用模型 8 次（输入 14.9 万 token、输出 4.2 万 token）。
   381:381→* 迭代过程中执行时的模型调用共 247 次（第 1–3 版分别 137、86、24 次）。这个数不含第 1 版报错和被重跑覆盖的局，实际略多。
   382:382→* 合计输入约 270 万 token，大约相当于直驱跑 3 局。
   383:383→
   384:384→回答“直驱本来就 5/5，RSI 的价值是什么”：
   385:385→
   386:386→* **省钱省时间**：程序每局不花 token，耗时约为直驱的 1/8；一次性成本约等于直驱 3 局，之后每多跑一局都是净省。
   387:387→* **不再需要模型**：第 4 版起执行时就完全不调用模型。
   388:388→* **可重复**：同一布局在第 4、6、7、8 版上的步数几乎不变（布局 0 都是 220 步，布局 3 都是 445 步）。
   389:389→* **代价是适应性**：直驱遇到抓空、够不着、叠歪都能临场处理；程序只会处理它在布局 0–4 上见过的情况，换到布局 5–9 就掉到 2/5。在这个任务上，RSI 是用“应变能力”换“成本”。
   390:390→
   391:391→# 八、从这个例子能看出什么
   392:392→1. **直驱满分时，RSI 的收益只在成本上。** 成功率没有提升空间，还要先经历几版“比直驱差”的阶段（0/4、2/5、3/5）。
   393:393→2. **早期版本差，是因为“切碎了交给模型”比“让模型一口气做完”更费调用。** 第 1 版每局调用和直驱一样多（34.2 次），却一局没成；到第 3 版程序自己会抓会放之后，调用才降到 4.8 次。
   394:394→3. **程序是照着失败日志一点点补的，补的是“见过的那一种失败”。** 布局 2 的中线积木从第 4 版修到第 8 版才过；而第 8 版的方案只在“移不到上方”时触发，布局 6、7 是“移到上方后对不准”，就漏掉了。
   395:395→4. **用来迭代的布局要覆盖难点。** 布局 0–4 里中线积木只有 1 例，布局 5–9 里有 2–3 例。5 个布局不足以代表这个任务的布局变化。
   396:396→5. **去掉模型的同时，也去掉了模型顺带做的检查。** 第 3 版结尾有“三块叠好了吗”的提问，第 4 版起没有了；布局 9 塔塌了程序完全不知道。
   397:397→6. **把关只看 5 局、每局 1 次，会被运气影响。** 第 7 版被回滚，其中一局失败与它的改动无关；第 8 版的 5/5 里同样的隐患（压得过深）并没有消除。
   398:398→7. **直驱里有用的经验没有全部传下来。** 提炼只用了布局 0、3、4 三局；直驱在布局 2 上的“手腕前倾”没被用上，RSI 到第 8 版才重新发现。
   399:399→
   400:400→# 九、局限
   401:401→* 每个格子只有 1 局，没有重复；“5/5”“2/5”都只是 5 局的结果。
   402:402→* 布局 0–4 既用来改程序，又用来给每一轮打分，所以这 5 个布局上的成绩是偏乐观的；布局 5–9 的 2/5 更接近程序的真实水平。
   403:403→* 直驱没有在布局 5–9 上跑过，缺少对照。
   404:404→* 程序定位物体和量高度依赖 SAM3 分割服务（只用 RGB 图像，没有用深度图），第 8 版量出的积木高度普遍比实际低 4–9 mm，这是塔被压塌的隐患来源。
   405:405→* 布局 9 塔塌的原因是根据日志对比做的推断，没有做对照实验。
   406:406→
   407:407→# 十、数据位置
   408:408→机器上的路径（`/ssd3/xjj_robodojo/loongforge/runs/`）：
   409:409→
   410:410→* 直驱记录：`repro_astra/out/robodojo/cover_blocks/init<布局>/`
   411:411→* 4 个版本的代码：`rsi_fade_sol/cover_blocks/out/programs/v001.py` – `v004.py`
   412:412→* 每一代的说明和把关结论：`rsi_fade_sol/cover_blocks/out/lineage.jsonl`；汇总：`rsi_fade_sol/cover_blocks/out/summary.json`；循环日志：`rsi_fade_sol/cover_blocks/eval.log`
   413:413→* 每一局的日志：`rsi_fade_sol/cover_blocks/out/runs/v00<版本>/robodojo/cover_blocks/init<布局>/`（`result.json`、`program_stdout.txt`、`trace.jsonl`、`frames/`）
   414:414→* 布局 5–9 的结果：`rsi_fade_sol/cover_blocks/out/runs/v004_holdout/robodojo/cover_blocks/init<5–9>/`
   415:415→* 官方任务定义：`~/code/RoboDojo/task/RoboDojo/tasks/cover_blocks.py`；布局文件：`~/code/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0/cover_blocks_<布局>.json`
   416:416→
</file>
<metadata>The file has 428 lines in total.</metadata>

</details>
