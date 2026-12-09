# Quick Start: Cosmos3-Nano Training

This guide walks you through launching an SFT (supervised fine-tuning) job for **Cosmos3-Nano** in the LoongForge framework. Example: DROID Action-Policy SFT, using FSDP2 full shard and bf16 training, aligned with the `launch_sft_action_policy_droid` recipe of the official cosmos-framework. See the corresponding open-source framework training doc: [cosmos-framework action_policy_droid_posttrain.md](https://github.com/NVIDIA/cosmos-framework/blob/main/docs/action_policy_droid_posttrain.md).

## 0. Resource Preparation

Cosmos3-Nano is an action-policy model with joint vision-language modeling. Training depends on three kinds of external resources: main backbone weights (Cosmos3-Nano + Wan2.2 VAE encoder), the Qwen3-VL tokenizer / processor, and the DROID post-training dataset. Each is described in turn below.

### 0.1 Model Weights

The main weights come from `nvidia/Cosmos3-Nano` on HuggingFace. **The Cosmos3 training pipeline uses the DCP (Distributed Checkpoint) format**, so the downloaded raw HF safetensors weights need a one-off offline conversion. The conversion steps refer to the official framework doc [training.md Step 2](https://github.com/NVIDIA/cosmos-framework/blob/main/docs/training.md#step-2--prepare-checkpoint). The converted DCP weights directory is loaded via `--pretrained-checkpoint`:

```bash
--pretrained-checkpoint $CHECKPOINT_PATH   # Converted DCP weights directory
--init-on-meta                             # Defer weight loading until after FSDP wrap, reducing peak init memory
```

In addition to the main weights, the video branch also requires a VAE encoder. Cosmos3-Nano reuses `Wan2.2_VAE.pth` from Wan2.2-TI2V-5B; its path comes from `VAE_PATH` in the launch script:

- Main weights: [nvidia/Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano/tree/main)
- VAE: [Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/resolve/main/Wan2.2_VAE.pth?download=true)

### 0.2 Tokenizer

Cosmos3-Nano's language path is based on Qwen3-VL-8B-Instruct. The tokenizer / processor reuses its HuggingFace directory directly, loaded via `--tokenizer-path`:

```bash
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir /workspace/ckpt/Qwen3-VL-8B-Instruct
export TOKENIZER_PATH=/workspace/ckpt/Qwen3-VL-8B-Instruct
```

### 0.3 Dataset

The example uses the officially released DROID post-training subset from NVIDIA, [nvidia/Cosmos3-DROID](https://huggingface.co/datasets/nvidia/Cosmos3-DROID/tree/main/success) (the `success/` branch, LeRobot format). Download to local:

```bash
hf download nvidia/Cosmos3-DROID --repo-type dataset --local-dir /workspace/data/Cosmos3-DROID
export DATASET_PATH=/workspace/data/Cosmos3-DROID/success
```

## 1. Data Configuration

DROID data requires no extra offline preprocessing. Frame stitching, image augmentation, and action alignment are performed online at training time via the built-in `cosmos3_droid` processing strategy. Enabled via the following paired arguments:

```bash
--dataset-format lerobot_datasets    # Dataset format: LeRobot
--dataset-strategy cosmos3_droid     # Official Cosmos3 DROID data-processing strategy
```

Remaining settings like target resolution, action chunk length, CFG dropout are already set in the data section of `configs/models/embodied/cosmos3/nano.yaml` (defaults: `target_h/target_w=480`, `action_chunk_length=32`, `action_fps=15.0`), and generally don't need overriding.

Data behaviour that matches the official cosmos-framework (all enabled by default, no extra arguments needed):

- Action targets are frames t..t+31, and the initial state is frame t;
- Training order is an episode-shuffled stream that reads each episode sequentially (`episode_stream=true`), and 3% of episodes, chosen by `randperm(N, seed=42)`, are held out from training (`split_val_ratio=0.03`).

The action prompt format is controlled by `data.format_prompt_as_json`:

- Default `false` (plain text): matches the official policy server's default when the checkpoint carries no training config; evaluating the open weights `nvidia/Cosmos3-Nano-Policy-DROID` with the official Quickstart uses plain text;
- `true`: the JSON prompt (with `idle_frame`) used by the official DROID training recipe. Checkpoints trained this way need `--format-prompt-as-json` when served by the official policy server.

## 2. Launch Training

Launch script: `examples/embodied/cosmos3/run_cosmos3_nano_droid_fsdp_finetune.sh`. Defaults to single-node 8-GPU FSDP2, bf16 compute + fp32 master weights, trains for 50 steps, per-device batch=2.

### 2.1 Environment Variables

Every path below has a default in the script and can be overridden individually:

```bash
cd /workspace/LoongForge

export LOONGFORGE_PATH=/workspace/LoongForge
export TOKENIZER_PATH=/workspace/ckpt/Qwen3-VL-8B-Instruct
export CHECKPOINT_PATH=/workspace/ckpt/Cosmos3-Nano-DCP   # Converted DCP weights directory
export VAE_PATH=/workspace/ckpt/Wan2.2_VAE/Wan2.2_VAE.pth # Wan2.2 VAE encoder weights
export DATA_PATH=/workspace/data/Cosmos3-DROID/success
export OUTPUT_DIR=/workspace/outputs/cosmos3_nano_droid
```

### 2.2 Launch Script

Single-node 8-GPU FSDP2 SFT:

```bash
bash examples/embodied/cosmos3/run_cosmos3_nano_droid_fsdp_finetune.sh
```

### 2.3 Key Arguments

Arguments in the script are grouped by purpose as follows:

**Model and Distributed:**

```bash
--model-name cosmos3_nano            # Mapped to the Cosmos3-Nano DROID recipe via config_map
--distributed-strategy fsdp          # Distributed strategy: FSDP2 full shard
--dtype bfloat16                     # Training precision: bf16
--fsdp-reduce-dtype bf16             # Reduce-scatter gradients in bf16
--fsdp-wrap-modules MoTDecoderLayer  # Wrap one FSDP group per MoT decoder layer
--fsdp-original-param-dtype fp32     # Store parameters in fp32 (fp32 master); all-gathered to bf16 for compute
--no-fsdp-cast-forward-inputs        # Do not cast inputs to bf16 at the FSDP entry; keeps action targets in fp32
--init-on-meta                       # Reduce peak init memory via meta device
```

**Data:**

```bash
--dataset-format lerobot_datasets    # Dataset format: LeRobot
--dataset-strategy cosmos3_droid     # Official DROID data-processing strategy (frame stitching, image augmentation, etc.)
--dataset-path $DATA_PATH            # DROID data directory
--tokenizer-path $TOKENIZER_PATH     # Qwen3-VL tokenizer / processor directory
--num-workers 8                      # DataLoader worker count
```

**Training and Optimizer:**

```bash
--trainer-type FinetuneTrainer
--train-iters 50                     # Total training steps
--per-device-batch-size 2            # Per-device batch
--gradient-accumulation-steps 1
--disable-tf32                       # Disable TF32 to match numerical precision of the reference implementation
--pretrained-checkpoint $CHECKPOINT_PATH
--save-interval 0                    # 0 = never checkpoint; set a positive value to save
--seed 42
--set-seed-by-rank                   # Offset the seed per rank
```

**Parameter-group LR and Optimizer:**

Cosmos3-Nano's action head (`action2llm` / `llm2action` / `action_modality_embed`) requires a higher learning rate than the vision-language backbone, so the script uses `--lr-group` to group by parameter-name prefix:

```bash
--lr-group net.action2llm=1e-3,net.llm2action=1e-3,net.action_modality_embed=1e-3,net=2e-4
                                     # Action heads at 1e-3, other net params at 2e-4
--lr-decay-style lambda_linear       # Learning-rate decay: linear
--lambda-cycle-length 100000         # Linear cycle length, matching the official cycle_lengths=[100000]
--lr-warmup-iters 0
--optimizer TEFusedAdamW
--optimizer-capturable              # TE capturable fused kernel (matches the official run)
--clip-grad 1.0
--weight-decay 0.05
--adam-beta1 0.9
--adam-beta2 0.99
--adam-eps 1e-8
```

`TorchFusedAdamW` can also be used when bit-for-bit agreement with the official run is not required; the two differ only in last-bit rounding.

**The `TEFusedAdamW` optimizer (capturable mode):**

`TEFusedAdamW` wraps NVIDIA Transformer Engine's `FusedAdam`. With `--optimizer-capturable` it calls the `multi_tensor_adam_capturable` kernel, the same numerical path as the official cosmos-framework capturable FusedAdam (`--optimizer TEFusedAdamW --optimizer-capturable`).

- **What it does**: it fuses the first/second-moment updates, bias correction, weight decay and the parameter update into one kernel, and submits all parameters of a group in a single multi-tensor apply, reducing the optimizer step's kernel launches from "one per tensor" to "one per group". `lr` and the per-group `step` are stored as device tensors, so the whole update is CUDA-graph capturable.
- **Constraints**: it requires Transformer Engine and a GPU, and is unavailable without them. Bit-for-bit agreement with the official run needs `--optimizer-capturable` and fp32 parameter storage (`--fsdp-original-param-dtype fp32`); without the flag TE uses its non-capturable kernel and the numerics differ in the last bits.
- **When to use it**: the recommended choice for Cosmos3 SFT, especially when you need bit-for-bit agreement with the official cosmos-framework (`optimizer_type="FusedAdam"`), or when you want the optimizer step to be CUDA-graph capturable to cut launch overhead.
- **Resume semantics**: in capturable mode, restoring from a checkpoint re-places `lr`/`step` on the parameters' device and broadcasts each group's `step` from rank 0, so a divergent step on a multi-GPU resume cannot skew the Adam bias correction.

`TorchFusedAdamW` is torch's built-in fused AdamW: it does not use the TE capturable kernel, so it is only a lightweight alternative when bit-for-bit agreement with the official run is not required.

To adjust for actual training scale, the common approach is to:

- Override `--train-iters` and `--save-interval` to control training duration and checkpoint frequency
- Override `--per-device-batch-size` and `--gradient-accumulation-steps` to adjust the global batch
- Override the `net=` entry in `--lr-group` to tune the backbone LR

### 2.4 Performance Switches

Data switches are set in the launch script, or appended on the command line:

```bash
# Run the augmentation tail on the model device instead of the dataloader worker
bash examples/embodied/cosmos3/run_cosmos3_nano_droid_fsdp_finetune.sh data.colorjitter_on_gpu=true
```

- `data.colorjitter_on_gpu` (default `false`) — when on, the worker only decodes video and ColorJitter plus everything after it runs on the GPU.
- `--disable-tf32` — set by the script to match the reference implementation; drop it when optimizing for throughput.
- `--per-device-batch-size` / `--num-workers` / `--gradient-accumulation-steps` — the usual throughput knobs.

### 2.5 Correctness Verification

With identical data, weights and training configuration, the loss was compared step by step in deterministic mode against the official cosmos-framework `action_policy_droid_nano` configuration (8 GPUs, per-device batch=2, grad accum=1): over 100 steps the max error of the rank-averaged loss is total 2.9e-6, vision 5.0e-8, action 3.6e-7 (plain-text prompt; 1.7e-6 / 4.8e-8 / 3.7e-7 with the JSON prompt), within the printing precision of the logs.

![cosmos3-nano loss alignment](../../assets/images/precision/cosmos3.png)

To reproduce the comparison, in addition to the fp32 master, `--no-fsdp-cast-forward-inputs`, `TEFusedAdamW --optimizer-capturable` and `--lambda-cycle-length 100000` from section 2.3, LoongForge also needs:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# Use NATTEN for varlen attention, the backend the official framework actually uses on sm80 GPUs
export COSMOS3_VARLEN_ATTN=${COSMOS3_VARLEN_ATTN:-natten}

--seed 42                            # same seed
--set-seed-by-rank                   # per-rank seed offset, matching the reference behaviour
--dtype bfloat16                     # bf16 training precision
--fsdp-reduce-dtype bf16             # gradient reduce-scatter precision
--fsdp-wrap-modules MoTDecoderLayer  # FSDP grouping granularity
--disable-tf32                       # TF32 off
--deterministic-mode                 # deterministic kernels
model.compile_model=false            # the official --deterministic disables model compilation
data.use_image_augmentation=false    # the two frameworks consume augmentation RNG differently; off for the comparison
data.colorjitter_on_gpu=false
```

- `COSMOS3_VARLEN_ATTN` defaults to `flash2`. To match the official loss it must be set to `natten`, with NATTEN installed (e.g. `pip install --no-deps --target <dir>`, then add `<dir>` to `PYTHONPATH`, leaving the existing environment untouched).
- The official side must match: `--deterministic`, `PYTHONHASHSEED=42`, cfg dropout set to 0, image augmentation off, `checkpoint.keys_to_skip_loading=[net_ema.]` (action heads also loaded from the checkpoint), `trainer.callbacks.compile_tokenizer.enabled=False`

`GPUS_PER_NODE`, `--per-device-batch-size` and `--gradient-accumulation-steps` determine the global batch and sampler sharding — do not change them midway through an alignment experiment.
