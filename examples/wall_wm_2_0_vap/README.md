# WALL-WM 2.0 VAP training

The official `optimized_infra` recipe uses the standard embodied finetuning
trainer through `loongforge/train.py --model-name wall_wm_2_0_vap --training-phase sft`.
The catalog selects [the training configuration](../../configs/models/wall_wm_2_0_vap/composable/wall_wm_2_0_vap.yaml).
Use a CUDA build with FSDP2, FlexAttention and DMuon with structured parameter
policies (tested with DMuon 0.2.0). Run the commands below from the LoongForge root.

## Start with one GPU

The synthetic backend generates deterministic pixel windows and text features.
Use a joint VAP checkpoint to load the published core and frozen Wan VAE.

```bash
export PRETRAINED_CHECKPOINT=/path/to/vap
export DATA_BACKEND=synthetic_wall_wm_2_0_vap
export GPUS_PER_NODE=1 PER_DEVICE_BATCH_SIZE=1 TRAIN_ITERS=1 NUM_WORKERS=0
export COMPILE_BLOCKS=false
bash examples/wall_wm_2_0_vap/finetuning/composable/run_wall_wm_2_0_vap_fsdp_train.sh --preflight
bash examples/wall_wm_2_0_vap/finetuning/composable/run_wall_wm_2_0_vap_fsdp_train.sh
```

Preflight resolves the training arguments, model spec and mesh. For indexed
x2robot inputs it builds the dataset index and checks camera files, action
statistics and static VG instructions without decoding video. Dynamic text
is checked during cache lookup before feature transfer.
Preflight reads all features once on CPU and verifies their content
against both cache IDs. It reports the file size and elapsed time. Online
preflight checks the local asset hashes, model config and tokenizer without
constructing the text tower. Synthetic runs need neither.

The launcher starts torchrun even for a single process and omits the HSDP
flag for one GPU.

## Train with the official VAP recipe

Make WALL-X, x2robot_dataset_v2 and x2robot_utils importable. Point
`DATASET_PATH` at the indexed x2robot dataset YAML or at the upstream
`configs/models/vap/optimized_infra.yaml`. The latter resolves
`data.dataset_config_path` relative to the training YAML. Set `VAP_DATA_CONFIG`
when that field references the environment variable.

```bash
export DATA_BACKEND=x2robot_v2
export PRETRAINED_CHECKPOINT=/path/to/vap
export DATASET_PATH=/path/to/indexed-dataset.yaml
export NORM_STATS_PATH="$PRETRAINED_CHECKPOINT/normalizer_action.pth"
export TEXT_FEATURE_CACHE_PATH=/path/to/text_features.pt
export OUTPUT_DIR=/path/to/training-run
export GPUS_PER_NODE=8 HSDP_SHARD_SIZE=8
bash examples/wall_wm_2_0_vap/finetuning/composable/run_wall_wm_2_0_vap_fsdp_train.sh --preflight
bash examples/wall_wm_2_0_vap/finetuning/composable/run_wall_wm_2_0_vap_fsdp_train.sh
```

For a custom cache, also set its verified `TEXT_FEATURE_CACHE_ID`. For online
text, set `QWEN35_MODEL_PATH` to the local Qwen3.5 checkpoint matching the
configured identity. Online text takes precedence over a cache path.
The rank-local text tower and its tokenizer must be available again on resume.

## Eight-GPU regression

The P-chip regression runs five steps from the published weights on deterministic
synthetic windows. It uses one sample per GPU, disables block compilation and
does not need a dataset or Qwen checkpoint. Point the regression at a local
checkpoint directory if it is outside the shared artifact root.

```bash
export EMBODIED_WALL_WM_2_0_VAP_FSDP_PRETRAINED_CHECKPOINT=/path/to/vap
bash tests/embodied/run.sh --chip p --models wall_wm_2_0_vap_fsdp --dry_run
bash tests/embodied/run.sh --chip p --models wall_wm_2_0_vap_fsdp
```

## CPU parity with WALL-X

The parity suite always checks the recorded visibility graph with and without
Robust A0. To also compare against the [WALL-X reference](https://github.com/X-Square-Robot/wall-wm-2.0/tree/65eeef572a41cdfe7b48dc072eec4b90d68e1daa),
point `WALL_X_ROOT` at that checkout. Run from the LoongForge root.

```bash
WALL_X_ROOT=/path/to/wall-wm-2.0 PYTHONPATH=. python -m pytest -q -rs \
    tests/embodied/unit/test_composable_wall_wm_2_0_vap_parity.py
```

The suite checks strict weight loading, eight full-size attention layouts and
two-layer training on encoded inputs, including history and prefix warmup.
It compares the entry, every joint layer, the engine exit, both heads, seven
losses and RNG state exactly. Only gradients affected by different reduction
orders use an absolute tolerance of `1e-7`. The all-valid text case must
match WALL-X and change both predictions. No pretrained weights or dataset
are required.

## Data conventions

Use sample-relative, 20-dimensional actions starting at the next frame.
The VGA epilogue retains physical commands in `unnorm_action`. LoongForge
rebases the second chunk against the end of the first chunk before
normalization. The preprocessor combines the per-dimension DOF mask with
`action_valid_mask` when present. The resulting `action_dof_mask` selects
elements for the action loss and optional A0 prefix noise. Finite padded
commands remain available as conditioning inputs. The model replaces
nonfinite values in masked positions with zero.

For x2robot the launcher drops incomplete rank-local batches by default,
matching the upstream indexed loader. When resuming a run that kept partial
batches, pass `--no-batch-drop-last` to preserve the original epoch boundaries.
The final `data.backend` override takes precedence over `DATA_BACKEND`.
Synthetic runs keep the framework default.

The indexed sampler inherits the training seed unless `dataset.sampler.seed`
is set. Zero is valid. Omit the key to inherit the seed.

The indexed reader passes individual samples to the LoongForge preprocessor,
which runs the x2robot VGA epilogue once per batch. With
`dataset.bad_sample_tolerance.enabled=true`, use `partial_batch_policy: substitute`
and `all_bad_batch_policy: raise` (the defaults). The upstream reader retries
bad samples before collation. If retries leave a short batch, training fails
with an explicit error. Streaming refill and synchronized batch skipping
are unavailable on this path. A regular final batch kept with
`--no-batch-drop-last` can still be smaller than the configured batch size.

The normalization file must cover the source names in the manifest. By default
the launcher uses the checkpoint's sibling normalizer_action.pth. Override
`NORM_STATS_PATH` to use a separate checkpoint or action statistics JSON.

## Training and recovery

Both optimizer groups use a peak learning rate of `1e-5`, 1,000 warmup
steps and a 300,000-step cosine schedule. Block compilation is on by default.
The launcher saves every 5,000 steps for real data and defaults to eight
samples per device. Adjust `PER_DEVICE_BATCH_SIZE` to the available memory.
`TRAIN_ITERS` limits the run without changing the schedule. `COMPILE_BLOCKS` controls the
projection and FFN graphs. FlexAttention uses a compiled kernel in both modes.
Set `CHECKPOINT_MIXED_ATTN=false` to disable activation checkpointing.
TensorBoard writes to `TENSORBOARD_DIR` or `$OUTPUT_DIR/tensorboard` by default.
The launcher accepts training flags and model or data overrides together,
for example `--preflight --train-iters 10 model.compile_blocks=false`.

Each step clips FSDP and dedicated Muon gradients separately. The training
metrics include `fsdp_norm` and `dmuon_norm` before clipping.

Set `SAVE_INTERVAL` to change the checkpoint cadence. A positive interval
also saves the final step. Zero disables all saves and is the synthetic default.

**Checkpoint compatibility.** DMuon `32e97c90` can silently restore the
wrong weights and optimizer moments when FSDP shards have different sizes.
This affects the 20-element action bias and 4,779-element FFN biases with
eight shards. Avoid `--resume` on that combination. Loading published
weights for a fresh run does not restore optimizer shards.

With a DMuon build verified for your shard layout, pass `--resume` with the
same output directory, topology, batch size and source settings. Use
safetensors or pt for DMuon training checkpoints. The trainer rejects DCP
with this optimizer.

For upstream export, all ranks must first call `dmuon.get_model_state_dict`
with CPU offload and `rank0_only=True`. On rank zero, pass the resulting
mapping and the output filename to `export_to_upstream_safetensors` in
`loongforge.models.embodied.composable.factory.wall_wm_2_0_vap`. Supply the matching
config, normalizer and text assets alongside the exported weights.
Before writing, the exporter checks the complete key set and shapes. For a VAP
shell it rebuilds the configured core and the standard VAE on meta. Mappings
and other modules use the published topology by default. For a custom mapping
or an injected tower, pass an independent, intact `reference=unsharded_model`
matching that topology.

To initialize a new run from a LoongForge checkpoint, convert the
consolidated model weights to the upstream key layout first. For example,
run the following from the repository root with a safetensors checkpoint.

```python
from safetensors.torch import load_file
from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap import export_to_upstream_safetensors

state = load_file("outputs/pretrain/checkpoints/steps_5000/model.safetensors")
export_to_upstream_safetensors(state, "vap_init.safetensors")
```

Set `PRETRAINED_CHECKPOINT` to that file and `NORM_STATS_PATH` to the action
statistics. This starts a new run with fresh optimizer, scheduler and data
cursor state.
