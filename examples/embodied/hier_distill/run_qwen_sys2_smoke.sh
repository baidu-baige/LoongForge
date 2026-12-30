#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

# Run inside a LoongForge GPU training environment. Relative paths are resolved from the caller's directory.
set -euo pipefail
repo=${1:?LoongForge checkout}
model=${2:?Qwen2.5-VL-3B-Instruct directory}
data=${3:?Directory containing decisions.jsonl and frames}
repo=$(cd -- "$repo" && pwd -P)
model=$(cd -- "$model" && pwd -P)
data=$(cd -- "$data" && pwd -P)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
export LOONGFORGE_PATH="$repo"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled
jq -c 'select(.meta.turn_index == 1 and (.meta.skip_sys2 != true)) | .messages |= map(if (.content|type)=="array" then .content |= (map(if .type=="image" then "<image>" elif .type=="text" then .text else error("unsupported content") end)|join("\n")) else . end)' \
  "$data/decisions.jsonl" > "$scratch/decisions.jsonl"
if [[ ! -s "$scratch/decisions.jsonl" ]]; then
    echo "The insert_tubes smoke test requires a supervised second decision" >&2
    exit 1
fi
python "$repo/tools/vlm_data_preprocess/convert_to_webdataset.py" \
  --json_file "$scratch/decisions.jsonl" --image_dir "$data" \
  --output_dir "$scratch/wds" --media image --sample_type chat_mix
torchrun --standalone --nproc-per-node=1 --no-python python -B -c '
import os, runpy, sys
from pathlib import Path
from loongforge.data.chat_template import ChatTemplate
from loongforge.train.pretrain import pretrain_vlm
from transformers import AutoTokenizer
if os.environ.get("DISTILL_VISION_SDPA") == "1":
    import torch
    import torch.nn.functional as F
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    te_forward = TEDotProductAttention.forward
    def with_vision_fallback(self, q, k, v, mask, *args, **kwargs):
        try:
            return te_forward(self, q, k, v, mask, *args, **kwargs)
        except ValueError as exc:
            packed = kwargs.get("packed_seq_params")
            mask_type = kwargs.get("attn_mask_type")
            if ("No dot product attention backend" not in str(exc) or packed is None
                    or packed.qkv_format != "thd" or q.ndim != 3 or mask is not None
                    or getattr(mask_type, "name", "") != "no_mask"
                    or kwargs.get("attention_bias") is not None or q.shape != k.shape or k.shape != v.shape):
                raise
            bounds = packed.cu_seqlens_q.tolist()
            assert bounds == packed.cu_seqlens_kv.tolist() and bounds[-1] == len(q)
            return torch.cat([
                F.scaled_dot_product_attention(
                    q[a:b].transpose(0, 1), k[a:b].transpose(0, 1), v[a:b].transpose(0, 1),
                ).transpose(0, 1) for a, b in zip(bounds, bounds[1:])
            ])
    TEDotProductAttention.forward = with_vision_fallback
root = Path(os.environ["LOONGFORGE_PATH"])
ChatTemplate.from_name("qwen2.5-vl-hf").chat_template = (
    root / "loongforge/data/chat_templates/qwen3_vl_hf_training.jinja"
).read_text()
native_get_batch = pretrain_vlm.get_batch
def checked_batch(iterator):
    batch = native_get_batch(iterator)
    path = sys.argv[sys.argv.index("--hf-tokenizer-path") + 1]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    target = tokenizer.decode(batch["labels"][batch["loss_mask"].bool()].tolist())
    assert len(batch["image_grid_thw"]) == 6, batch["image_grid_thw"]
    assert "vla_act" in target and "180" in target and "160" not in target, "Unexpected supervision for the insert_tubes fixture"
    print("DISTILL_NATIVE_BATCH", tuple(batch["tokens"].shape), "target_chars", len(target), flush=True)
    return batch
pretrain_vlm.get_batch = checked_batch
runpy.run_path(str(root / "loongforge/train.py"), run_name="__main__")
' --config-file "$repo/configs/models/qwen2.5vl/qwen2_5_vl_3b.yaml" \
  --training-phase sft --tokenizer-type HFTokenizer --hf-tokenizer-path "$model" \
  --load "$model" --no-load-optim --no-load-rng --data-path "$scratch/wds" \
  --dataloader-type external --split 100,0,0 --num-workers 0 \
  --chat-template qwen2.5-vl-hf --history-mask-loss --enable-discard-sample \
  --seq-length 4096 --max-position-embeddings 8192 --max-pixels 50176 \
  --micro-batch-size 1 --global-batch-size 1 --train-iters 1 --eval-iters 0 \
  --lr 1e-5 --norm-epsilon 1e-6 --bf16 --log-interval 1 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --attention-backend "${DISTILL_ATTN_BACKEND:-auto}" +model.image_encoder.freeze=True
