# FLORA orchestration adapter

This tool provides the LoongForge-side adapter for
[NVIDIA FLORA](https://github.com/NVlabs/Flora). It normalizes dataset
manifests, plans work, runs stage-cached TempSeg/Captioner annotation, and
invokes the upstream Outcome/Dense Rewarder CLIs. The upstream checkout and
model-loading code remain external and unmodified.

## Layout

```text
flora/
├── adapters/         dataset manifest adapters
├── contracts/        upstream annotation and Rewarder job schemas
├── steps/            configuration, inference, scheduling, validation
├── tests/            CPU-only tests
├── cli.py            command-line entry point
├── pipeline.py       planning and high-level orchestration
└── requirements.txt  local orchestration dependencies
```

## Requirements

The local orchestration layer uses only the Python standard library; no local
third-party packages are listed in `requirements.txt`. The adapter calls
internal upstream functions, so it is pinned to the verified NVlabs/Flora
commit `8a75bf46f9181848ba8c022bcef40eb69e3d5a05`. `doctor`, `run-annotation`
and `run-score --execute` stop when the checkout is at another commit or has
modified tracked files. Install the upstream checkout and its two environments
(they pin different PyTorch/vLLM builds) as upstream `AGENTS.md` describes:

```bash
git clone https://github.com/NVlabs/Flora.git /path/to/flora-workspace/repo
cd /path/to/flora-workspace/repo
git checkout 8a75bf46f9181848ba8c022bcef40eb69e3d5a05
python3.12 -m venv .venv-annotation
.venv-annotation/bin/pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv-annotation/bin/pip install -r captioner/batch_utils/requirements.txt
python3.12 -m venv .venv-rewarder
.venv-rewarder/bin/pip install -r rewarder/batch_utils/requirements.txt
```

The first Rewarder run compiles Triton kernels, which needs a C compiler and
the Python 3.12 headers. Without a full CUDA toolkit, vLLM also fails to build
the FlashInfer sampler during its startup warm-up. Upstream decodes greedily
(temperature 0), which does not use that sampler, so turn it off:

```bash
apt-get install gcc python3.12-dev
export VLLM_USE_FLASHINFER_SAMPLER=0
```

The upstream checkout and model revisions remain owned by NVIDIA FLORA. Models
are downloaded through the upstream Hugging Face integration. Use the standard
`HF_HOME` and `FLORA_MODEL_CACHE` variables to relocate caches; the adapter
does not provide a separate model resolver.

Paths default to the workspace layout above and can be overridden by CLI flags
or environment variables:

| Variable | Default | Purpose |
|----------|---------|---------|
| `FLORA_WORKSPACE` | current directory | workspace root (`--workspace`) |
| `FLORA_REPO` | `<workspace>/repo` | upstream checkout (`--upstream-repo`) |
| `FLORA_ANNOTATION_PYTHON` | current interpreter | annotation venv Python |
| `FLORA_REWARDER_PYTHON` | `<repo>/.venv-rewarder/bin/python` | Rewarder venv Python |
| `FLORA_REWARDER_REPO` | `nvidia/Flora-Rewarder` | Rewarder `--model` (Hub id or local snapshot) |
| `FLORA_OFFLINE` | `0` | `1` sets Hugging Face offline mode (`--offline`) |

## Check and test

`doctor` checks the pinned upstream commit, the upstream functions the adapter
calls, and interpreter separation. It does not download or load model weights,
run inference, or reserve a GPU.

```bash
python3 -B tools/flora/cli.py doctor \
  --workspace /path/to/flora-workspace \
  --annotation-python /path/to/repo/.venv-annotation/bin/python \
  --rewarder-python /path/to/repo/.venv-rewarder/bin/python
python3 -B -m unittest discover -s tools/flora/tests -p 'test_*.py'
```

## Plan and run

Annotation first runs TempSeg for every job, then Captioner for every job, so
each model is loaded once per stage. Every input video is probed before the
first model load. Stage results are stored separately so a completed stage can
be reused when resuming. `run-annotation` imports the upstream pipeline
in-process: run it with the annotation interpreter.

```bash
/path/to/repo/.venv-annotation/bin/python -B tools/flora/cli.py run-annotation \
  --workspace /path/to/flora-workspace --dataset robotwin \
  --manifest /path/to/robotwin.jsonl --output-dir /path/to/outputs/robotwin
```

Outcome/Dense scoring writes per-shard job files and a `plan.json` first. Add
`--execute` to start one upstream Rewarder process per shard.

```bash
python3 -B tools/flora/cli.py run-score \
  --workspace /path/to/flora-workspace --mode outcome --dataset libero_long \
  --manifest /path/to/libero.jsonl --output-dir /path/to/outputs/libero_outcome \
  --shards 4 --gpu-ids 0,1,2,3 --with-rationale --execute
```

Upstream places TempSeg on the first visible GPU and spreads the Captioner over
all visible GPUs, assuming each one is idle; `run-annotation` therefore refuses
to load a model when a visible GPU is shared, so set `CUDA_VISIBLE_DEVICES` to
idle GPUs. With more than one shard, `--gpu-ids` must give one distinct GPU per
shard.
`plan --kind outcome|dense` writes the same Rewarder job files and `plan.json`
without running anything. `plan --kind annotation` writes per-shard inputs for
the upstream CLI (`captioner/infer.py --input-jsonl`); `run-annotation` reads
the manifest directly and does not use them. Records carry the adapter name (for example `libero_long`)
as `dataset`; a row's own `dataset` field is kept as source metadata.

## Reuse and output checks

Existing results are reused by default; `--overwrite` recomputes them. A result
is reused only when it was produced from the current inputs, otherwise the run
stops and asks for `--overwrite`:

- TempSeg and annotation records: same episode id and dataset, the same camera
  videos by SHA-256 content (upstream `input_sha256`), profile, `yam32` and
  instruction. Captions must also keep the current TempSeg boundaries.
- Rewarder shards: each output has a `<output>.inputs.json` record of the
  upstream command (model and flags), the job file's SHA-256 and every input
  video's SHA-256. Changing any of them, or an output without that record,
  prevents reuse.

Rewarder outputs, new or reused, are checked against the upstream output
protocol: one record per planned job with its id and task; Outcome `score`
1–5, `probabilities` P(1..5), `expected_score`, `progress` and, with
`--with-rationale`, a rationale; Dense scores on the 1–3 scale, `per_second`,
`segments`, `clips`, an `invalid_clips` count that matches the clips and, with
`--frame-scores`, one score per frame. Upstream writes no per-episode failure
records (an unparsable Outcome answer stops the run), so a record that breaks
the protocol fails the shard. Dense clips whose answer upstream could not parse
are scored normal; the episodes concerned are returned as `degraded` and logged
instead of being hidden.

## Camera layouts

Manifest rows name cameras by role: `video` (main view), plus either
`left_wrist` and `right_wrist` (bimanual) or `wrist` (single arm). A Rewarder
`videos` list is also accepted and passed through in its given order. The
adapter maps roles to the two upstream protocols:

| Row cameras | Annotation (TempSeg/Captioner) | Rewarder `videos` |
|-------------|--------------------------------|-------------------|
| `video` | main | `[main]` |
| `video` + `wrist` | main; `wrist` recorded as `unused_camera_roles` | `[main, wrist]` |
| `video` + `left_wrist` + `right_wrist` | main + both wrists (not `human`) | `[left_wrist, main, right_wrist]` |

Upstream annotation accepts one view or all three, so a single wrist view is
never duplicated or substituted for a missing wrist. Rewarder orders follow the
upstream README (two views: exterior, wrist; three views: left, center, right).
All rows in one manifest must share a layout. Other layouts, such as two
exterior cameras plus a wrist or four views, are scored through an explicit
`videos` list in the upstream order and annotated with one `video` per row.

For LIBERO, use `agentview_rgb` as `video` and `eye_in_hand_rgb` as `wrist`;
the `libero_long` adapter annotates with the `yam` (parallel-gripper) profile.

## Use with the Ego2Robot pipelines

The Ego2Robot tools (`tools/ego2gripper`, `tools/ego2dex`) turn egocentric
human video into LeRobot v3.0 robot data; `ego2gripper` currently writes one
task text per episode (from the source annotation) and per-episode geometric
quality labels under `meta/gripper_quality/`. FLORA works on RGB video only and
fits at two points:

- Source video, before `load`: annotate EgoVerse/Human-1M episodes with the
  `human` profile to get timestamped instructions (TempSeg segments, one
  Captioner instruction each) that can replace the single episode task, and
  score source episodes with Outcome/Dense to select them before the
  expensive mask/inpaint/retarget steps.
- Generated robot video, after `lerobot`: score the composited
  `observation.images.ego` (plus wrist) videos with Outcome/Dense as a
  behavioral check next to the geometric `gripper_quality` labels. The
  Rewarder was trained on real robot video; its use on composited video has
  not been validated yet.

Input protocol: one manifest row per episode video, as described above.
Output protocol: TempSeg/annotation records (`tempseg/<id>.json`,
`annotations/<id>.json`) give `segments` with `start_s`/`end_s` in seconds from
the first frame of the input video (`source_clock`), plus `source_start_s`, the
clip's offset in the source episode; Rewarder JSONL gives the upstream
per-episode fields. A LeRobot frame of an episode recorded at `fps` frames per
second maps to source time `frame_index / fps`, so a segment covers frames
`round((source_start_s + start_s) * fps)` to `round((source_start_s + end_s) * fps)`.

Not implemented yet: writing these labels into a LeRobot dataset (sub-task
annotations, episode filtering by reward) and a training run of a LoongForge
embodied model on that dataset. They are planned as a follow-up.

## Scope and limitations

- The adapter consumes prepared video paths and JSONL manifests; it does not
  read source datasets or download/convert media.
- Dataset adapters normalize manifest fields. They do not imply native support
  for every version or layout of a dataset.
- Only fields accepted by upstream FLORA are written to upstream job files.
  Source identity and timing metadata remain in local plans and result files.
- Annotation and Rewarder scoring are independent workflows. Outcome/Dense do
  not consume TempSeg or Captioner results.
- Export to LoongForge/LeRobot and joining scoring sidecars remain outside the
  current implementation (see above).
