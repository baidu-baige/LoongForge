# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Serve one native RoboDojo policy or Qwen planner over LoongForge's local RPC."""

import argparse
import json
import re
from pathlib import Path
from threading import Lock


def tool_reply(raw, turn):
    """Return planner calls. Malformed generations consume a turn like any other no-call response."""
    calls = []
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", raw, flags=re.S)
    for block in blocks or [raw]:
        try:
            call = json.loads(block)
            args = call["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            if isinstance(args, dict) and isinstance(call["name"], str):
                calls.append(dict(id=f"call_{turn}_{len(calls)}", name=call["name"], arguments=json.dumps(args)))
        except (ValueError, KeyError, TypeError):
            continue
    return dict(content="" if calls else raw, reasoning=None, tool_calls=calls)


class Qwen:
    def __init__(self, args):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        import torch

        if (args.model / "adapter_config.json").exists():
            raise ValueError("Pass the full checkpoint as --model and LoRA weights as --adapter")
        self.processor = AutoProcessor.from_pretrained(
            args.processor or args.model, max_pixels=args.max_pixels, local_files_only=True
        )
        template = Path(__file__).resolve().parents[4] / "loongforge/data/chat_templates/qwen3_vl_hf_training.jinja"
        self.processor.chat_template = self.processor.tokenizer.chat_template = template.read_text()
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).to("cuda")
        if args.adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(
                self.model, str(args.adapter), is_trainable=False, local_files_only=True
            )
        self.model.requires_grad_(False).eval()

    def predict_action(self, messages, tools):
        import torch
        from PIL import Image

        # RPC unpacking gave us a private copy. Convert the planner history to SFT format.
        images = []
        for msg in messages:
            # The planner records an empty generation as None before asking Qwen to retry.
            if msg.get("role") == "assistant" and msg.get("content") is None:
                msg["content"] = ""
            if msg.get("tool_calls"):
                msg["content"] = ""
                for call in msg["tool_calls"]:
                    fn = call["function"]
                    if isinstance(fn["arguments"], str):
                        fn["arguments"] = json.loads(fn["arguments"])
            if isinstance(msg.get("content"), list):
                for part in msg["content"]:
                    if part["type"] == "image":
                        images.append(Image.fromarray(part["image"]).convert("RGB"))
                        part["image"] = f"image{len(images)}"
        prompt = self.processor.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
        batch = self.processor(text=[prompt], images=images or None, return_tensors="pt", add_special_tokens=False)
        start = batch.input_ids.shape[1]
        tokenizer = self.processor.tokenizer
        with torch.inference_mode():
            output = self.model.generate(
                **batch.to("cuda"),
                do_sample=False,
                use_cache=True,
                max_new_tokens=192,
                eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
            )[0, start:]
        raw = tokenizer.decode(output, skip_special_tokens=False).removesuffix("<|im_end|>").strip()
        return dict(reply=tool_reply(raw, len(messages)), prompt_tokens=start, completion_tokens=len(output))


class OpenPI:
    def __init__(self, args):
        import jax

        if __package__:
            from .sys1 import load_policy
        else:
            from sys1 import load_policy

        self.policy = load_policy(args.checkpoint, args.config, args.action_head)
        self.policy._rng = jax.random.key(0)

    def predict_action(self, images, state, instruction):
        import numpy as np
        from XPolicyLab.policy.Pi_05.model import encode_obs

        cameras = dict(zip(("cam_high", "cam_left_wrist", "cam_right_wrist"), images, strict=True))
        obs = encode_obs(dict(images=cameras, state=state, instruction=instruction), "joint", None)
        actions = np.array(self.policy.infer(obs)["actions"], dtype=np.float32, copy=True)
        if actions.shape != (50, 14) or not np.isfinite(actions).all():
            raise ValueError("Expected a finite 50 x 14 native action chunk")
        actions[:, [6, 13]] = actions[:, [6, 13]].clip(0, 1)
        return {"actions": actions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sides = parser.add_subparsers(dest="side", required=True)
    pi = sides.add_parser("sys1")
    pi.add_argument("--checkpoint", required=True, type=Path)
    pi.add_argument("--config", default="pi05_base_aloha_full_sim_arx-x5_seed_0")
    pi.add_argument("--action-head", type=Path)
    pi.add_argument("--port", type=int, default=18001)
    qwen = sides.add_parser("sys2")
    qwen.add_argument("--model", required=True, type=Path)
    qwen.add_argument("--adapter", type=Path)
    qwen.add_argument("--processor", type=Path)
    qwen.add_argument("--max-pixels", type=int, default=50176)
    qwen.add_argument("--port", type=int, default=18002)
    args = parser.parse_args()

    from loongforge.embodied.eval.transport.rpc_server import PolicyServer

    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve(strict=True))
    policy = OpenPI(args) if args.side == "sys1" else Qwen(args)
    lock = Lock()

    class Serialized:
        def predict_action(self, **kwargs):
            with lock:
                return policy.predict_action(**kwargs)

    meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "port"}
    PolicyServer(Serialized(), host="127.0.0.1", port=args.port, metadata=meta).serve_forever()


if __name__ == "__main__":
    main()
