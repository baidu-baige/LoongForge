# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run direct-drive agent episodes.

Example (PEAR-style incremental pose on a local vLLM)::

    python -m loongforge.embodied.agent.run --mode pose_delta \\
        --suite libero_spatial --tasks 0 --episodes 0-4 \\
        --model Qwen/Qwen3.8-27B --base-url http://127.0.0.1:8010/v1 --out runs/pear

Each episode writes ``<out>/<suite>/task<k>/init<i>/`` (result.json, trace.jsonl,
transcript.jsonl, frames/); ``<out>/results.jsonl`` collects one line per
episode, and episodes that already have result.json are skipped.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import List

from loongforge.embodied.agent.core.recorder import Recorder
from loongforge.embodied.agent.core.types import EpisodeResult, EpisodeSpec
from loongforge.embodied.agent.planners.json_block import JsonBlockPlanner
from loongforge.embodied.agent.planners.llm import MODEL_PRESETS, LLMClient, LLMConfig
from loongforge.embodied.agent.planners.tool_call import ToolCallPlanner

PLANNERS = {"pose_delta": JsonBlockPlanner, "pose": ToolCallPlanner}
logger = logging.getLogger("loongforge.embodied.agent")


def parse_range(text: str) -> List[int]:
    """'0-2,5' -> [0, 1, 2, 5]."""
    values: List[int] = []
    for part in text.split(","):
        if "-" in part:
            low, high = part.split("-")
            values.extend(range(int(low), int(high) + 1))
        elif part:
            values.append(int(part))
    return values


def build_embodiment(args: argparse.Namespace):
    """The embodiment named by ``--embodiment``."""
    if args.embodiment == "libero":
        from loongforge.embodied.agent.embodiments.libero.env import LiberoEmbodiment

        return LiberoEmbodiment(resolution=args.resolution, seed=args.env_seed)
    if args.embodiment == "robodojo":
        from loongforge.embodied.agent.embodiments.robodojo.env import RoboDojoEmbodiment

        return RoboDojoEmbodiment(
            robodojo_root=args.robodojo_root,
            env_cfg_type=args.robodojo_cfg,
            device_id=args.device_id,
            seed=args.env_seed,
            enable_depth=args.depth,
        )
    raise ValueError(f"unknown embodiment {args.embodiment!r}")


def resolve_llm_config(args: argparse.Namespace) -> LLMConfig:
    """Resolve CLI flags + optional ``--preset`` into an :class:`LLMConfig`."""
    preset = dict(MODEL_PRESETS.get(args.preset or "", {}))
    model = args.model or preset.get("model")
    if not model:
        raise SystemExit("error: --model is required unless --preset is specified")
    api_style = args.api_style or preset.get("api_style", "chat")
    reasoning_effort = args.reasoning_effort if args.reasoning_effort is not None else preset.get("reasoning_effort")
    max_image_messages = (
        args.max_image_messages
        if args.max_image_messages is not None
        else int(preset.get("max_image_messages", 0))
    )
    extra_body = {"reasoning_effort": reasoning_effort} if (reasoning_effort and api_style == "chat") else {}
    return LLMConfig(
        model=model,
        base_url=args.base_url,
        api_key=os.environ.get(args.api_key_env),
        api_style=api_style,
        reasoning_effort=reasoning_effort,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_image_messages=max_image_messages,
        extra_body=extra_body,
    )


def resolve_specs(args: argparse.Namespace) -> List[EpisodeSpec]:
    """Expand ``--suite``, ``--tasks`` and ``--episodes`` into episode specs."""
    episodes = parse_range(args.episodes)
    if args.embodiment == "robodojo":
        from loongforge.embodied.agent.embodiments.robodojo.tasks import resolve_task_selection

        suite = "robodojo" if args.suite == "libero_spatial" else args.suite
        tasks = resolve_task_selection(suite, args.tasks, include_random=not args.no_random)
        return [EpisodeSpec(suite, task_name, init_idx) for task_name in tasks for init_idx in episodes]
    return [EpisodeSpec(args.suite, task_id, init_idx) for task_id in parse_range(args.tasks) for init_idx in episodes]


def build_parser() -> argparse.ArgumentParser:
    """CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=sorted(PLANNERS), default="pose")
    parser.add_argument("--embodiment", choices=("libero", "robodojo"), default="libero")
    parser.add_argument("--suite", default="libero_spatial", help="LIBERO suite or RoboDojo dimension/suite")
    parser.add_argument("--tasks", default="0", help="LIBERO task ids (e.g. 0-9) or RoboDojo task names / 'all'")
    parser.add_argument("--episodes", default="0", help="init-state / layout indices, e.g. 0-9")
    parser.add_argument("--out", required=True)
    parser.add_argument("--preset", choices=sorted(MODEL_PRESETS), default=None, help="model preset (e.g. gpt-6-astra)")
    parser.add_argument("--model", default=None, help="model id; defaults to --preset's model")
    parser.add_argument("--api-style", choices=("chat", "responses"), default=None, help="OpenAI API surface")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint; default $OPENAI_BASE_URL")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="environment variable holding the API key")
    parser.add_argument("--max-turns", type=int, default=100, help="LLM calls per episode")
    parser.add_argument(
        "--max-image-messages",
        type=int,
        default=None,
        help="image-bearing messages kept in requests; 0 keeps all (preset default if omitted)",
    )
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--reasoning-effort", default=None, help="sent as reasoning.effort or extra_body.reasoning_effort")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--env-seed", type=int, default=7)
    parser.add_argument("--robodojo-root", default=None, help="path to RoboDojo checkout (or $ROBODOJO_ROOT)")
    parser.add_argument("--robodojo-cfg", default="arx_x5", help="RoboDojo env_cfg name (default arx_x5)")
    parser.add_argument("--device-id", type=int, default=0, help="GPU device id for RoboDojo Isaac Sim")
    parser.add_argument("--depth", action="store_true", help="enable metric depth & pixel_to_world on RoboDojo")
    parser.add_argument("--no-random", action="store_true", help="exclude *_random variants when expanding RoboDojo suites")
    return parser


def main(argv=None) -> None:
    """Run every (task, episode) pair serially."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    llm_cfg = resolve_llm_config(args)
    specs = resolve_specs(args)
    embodiment = build_embodiment(args)
    try:
        for spec in specs:
            episode_dir = out / spec.tag
            if (episode_dir / "result.json").exists():
                logger.info("skip %s (done)", spec.tag)
                continue
            recorder = Recorder(episode_dir)
            llm = LLMClient(llm_cfg)
            planner = PLANNERS[args.mode](llm, max_turns=args.max_turns)
            try:
                result = planner.run(embodiment, spec, recorder)
            except Exception as exc:  # keep the batch going; the episode records the failure
                logger.exception("episode %s failed", spec.tag)
                result = EpisodeResult(
                    spec, False, "error", 0, llm.usage.calls, error=f"{type(exc).__name__}: {exc}"
                )
            record = result.to_dict()
            recorder.result(record)
            with open(out / "results.jsonl", "a") as handle:
                handle.write(json.dumps(record) + "\n")
            logger.info(
                "%s success=%s score=%s end=%s steps=%d turns=%d",
                spec.tag,
                result.success,
                result.score,
                result.end_reason,
                result.steps,
                result.llm_turns,
            )
    finally:
        embodiment.close()


if __name__ == "__main__":
    main()
