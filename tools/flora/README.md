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
third-party packages are listed in `requirements.txt`. Install the upstream
dependencies in two separate environments because annotation and Rewarder
pin different PyTorch/vLLM builds:

- Annotation: `repo/.venv-annotation`, following the upstream Captioner and
  TempSeg installation instructions.
- Rewarder: `repo/.venv-rewarder`, following the upstream Rewarder instructions.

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

`doctor` checks the external checkout, the upstream functions the adapter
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
shard. A finished Rewarder shard is reused only when its ids, model and flags
match the current plan.
`plan --kind outcome|dense` writes the same Rewarder job files and `plan.json`
without running anything. `plan --kind annotation` writes per-shard inputs for
the upstream CLI (`captioner/infer.py --input-jsonl`); `run-annotation` reads
the manifest directly and does not use them. Existing valid results are reused
by default; `--overwrite` recomputes them. Records carry the adapter name (for example `libero_long`)
as `dataset`; a row's own `dataset` field is kept as source metadata.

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
  current implementation.
