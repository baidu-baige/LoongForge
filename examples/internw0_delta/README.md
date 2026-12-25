# InternW0-Delta training

The pretraining and posttraining examples use the native LeRobot data strategy
and the standard LoongForge embodied trainer. The model shell encodes online
RynnBrain features using the Transformers Qwen backbone and the weights at
`VLM_MODEL_PATH`. Each training rank loads its frozen encoder once during
model construction, even when the first batch is fully cached. Only rows
missing VLM features run through the encoder. The encoder weights stay out of
training checkpoints. For recipes that support cached features exclusively,
set `data.require_vlm_cache=true` to skip loading the encoder.

## Window geometry

`model.geometry.num_frames` counts RGB frames in the VAE window. For the
Base recipe set it to 9, matching `data.num_video_frames`. Migrate earlier
InternW0 configs that used the equivalent aggregate count of 17. The two
independently encoded memory frames are supplied by the provider and must
not be added to the window length. The VAE cache still holds one anchor,
one recent frame and a three-frame latent window. The full video stream
still contains five latent frames.

## Prepare pretraining data

The source manifest contains the local LeRobot roots, physical camera order,
canonical action projections, group normalization statistics, text-cache paths,
and resolved source sampling weights. The sampled manifest and statistics are
provided as a separate data artifact. Place the manifest and its normalization
files under `$LOCAL_VLA_ARTIFACTS_ROOT/internw0_delta/datasets/pretrain/native/`
and point the source roots to the local dataset installation.

Before training, precompute the text contexts with the shared Wan T5 encoder.
Set `DIFFSYNTH_MODEL_BASE_PATH` to the local Wan model assets.

```bash
DATASET_PATH=/data/internw0_delta/native/local_manifest.yaml \
bash examples/internw0_delta/finetuning/composable/precompute_text_embeds.sh
```

Pass `--check-only` to count missing text caches without loading the encoder.
For a posttraining recipe, set `RECIPE` to the recipe name and provide
`DATASET_PATH` and `TEXT_EMBEDDING_CACHE_DIR`. Multiple roots are comma-separated.

## Train

Download the official Base checkpoint and RynnBrain weights to the local
artifact root, or provide their paths explicitly. Set `VAE_WEIGHT_PATH` to the
Wan2.2 VAE weights.

```bash
RECIPE=pretrain \
DATASET_PATH=/data/internw0_delta/native/local_manifest.yaml \
PRETRAINED_CHECKPOINT=/data/models/pretrain.pt \
VAE_WEIGHT_PATH=/data/models/Wan2.2_VAE.safetensors \
VLM_MODEL_PATH=/data/models/RynnBrain1.1-2B \
bash examples/internw0_delta/finetuning/composable/run_internw0_delta_ddp_zero1_train.sh
```

The launcher exposes `GPUS_PER_NODE`, `NNODES`, `NODE_RANK`, `MASTER_ADDR`,
`MASTER_PORT`, `PER_DEVICE_BATCH_SIZE`, `GRADIENT_ACCUMULATION_STEPS`,
`TRAIN_ITERS`, `LR_DECAY_ITERS`, `LR_WARMUP_ITERS`, `NUM_WORKERS`, `SAVE_INTERVAL`,
and the usual model/data dotlist overrides. `--preflight` parses the full
configuration without launching GPU workers.

When invoking `loongforge/train.py` directly, pass
`--dataset-format lerobot_datasets --dataset-strategy internw0_delta` to select
the InternW0 reader. The launcher supplies these options.

`CHECKPOINT_MIXED_ATTN` controls joint-attention and post-attention activation
recomputation. It defaults to enabled for pretraining, LIBERO, RoboTwin and
RoboDojo, matching their reference recipes.

| `RECIPE` | Default microbatch | Default accumulation | Additional input |
| --- | ---: | ---: | --- |
| `pretrain` | 8 | 2 | Native source manifest |
| `libero` | 16 | 1 | LeRobot roots, text cache |
| `robotwin` | 16 | 2 | LeRobot roots, recipe stats, text cache |
| `robodojo` | 8 | 4 | LeRobot roots, recipe stats, text cache |
| `ebench` | 8 | 16 | Comma-separated LeRobot roots, recipe stats, text cache |
| `ebench_joint_ee` | 8 | 2 | Comma-separated LeRobot roots, recipe stats, text cache |

The EBench and mixed pretraining defaults reduce the per-device batch while
preserving the reference effective global batch on eight GPUs. Adjust the
microbatch and accumulation to available memory. For RoboTwin data that has
already been filtered to clean episodes, set `ROBOTWIN_CLEAN_EPISODES=0`.
Posttraining statistics are supplied through `NORM_STATS_PATH`. The LIBERO
launcher defaults to `$LOCAL_VLA_ARTIFACTS_ROOT/internw0_delta/datasets/libero/norm_stats.json`.
Place the official statistics with the downloaded datasets or set `NORM_STATS_PATH`
to their local path. To resume a long run with a matching learning-rate
curve, keep `LR_DECAY_ITERS` and `LR_WARMUP_ITERS` equal to the original recipe.
