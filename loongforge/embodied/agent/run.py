# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run direct-drive agent episodes.

Example (PEAR-style incremental pose on a local vLLM)::

    python -m loongforge.embodied.agent.run --mode pose_delta \\
        --suite libero_spatial --tasks 0 --episodes 0-4 \\
        --model Qwen/Qwen3.8-27B --base-url http://127.0.0.1:8010/v1 --out runs/pear

Each episode writes ``<out>/<suite>/task<k>/init<i>/`` (result.json, trace.jsonl,
transcript.jsonl, frames/); ``<out>/results.jsonl`` collects one line per
episode. Episodes that already have result.json are skipped, except those that
ended in an infrastructure failure (``error`` / ``llm_error``), which are rerun.

Offline task program instead of an LLM (see ``toolsets/code.py``)::

    python -m loongforge.embodied.agent.run --mode program --program stack_bowls.py \\
        --embodiment robodojo --suite robodojo --tasks stack_bowls --episodes 0-4 \\
        --env-seed 0 --depth --out runs/program
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import List

from loongforge.embodied.agent.core.recorder import Recorder
from loongforge.embodied.agent.core.segmenter import SegmenterClient
from loongforge.embodied.agent.core.types import EpisodeResult, EpisodeSpec
from loongforge.embodied.agent.planners.goal_spec import GOAL_SPEC_CAMERAS_MODES, GoalSpecifier
from loongforge.embodied.agent.planners.json_block import JsonBlockPlanner
from loongforge.embodied.agent.planners.llm import MODEL_PRESETS, LLMClient, LLMConfig
from loongforge.embodied.agent.planners.tool_call import ToolCallPlanner

PLANNERS = {"pose_delta": JsonBlockPlanner, "pose": ToolCallPlanner, "hier": ToolCallPlanner}
PROGRAM_MODE = "program"
# Endings that say nothing about the policy; such episodes are rerun instead of skipped.
INFRA_END_REASONS = ("error", "llm_error")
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
        image_evict_batch=int(getattr(args, "image_evict_batch", 1) or 1),
        reasoning_history=str(getattr(args, "reasoning_history", "all") or "all"),
        image_jpeg_quality=int(getattr(args, "image_jpeg_quality", 95) or 95),
        extra_body=extra_body,
        stream=args.stream,
        require_served_model=not args.allow_model_substitution,
        substitution_wait_s=args.substitution_wait,
    )


def resolve_goal_spec_llm_config(args: argparse.Namespace, main_cfg: LLMConfig) -> LLMConfig:
    """Resolve an isolated :class:`LLMConfig` for Turn-(-1) Goal Step anchoring."""
    model = getattr(args, "goal_spec_model", None) or main_cfg.model
    max_tokens_override = getattr(args, "goal_spec_max_tokens", None)
    max_tokens = main_cfg.max_tokens if max_tokens_override is None else max_tokens_override
    effort_override = getattr(args, "goal_spec_reasoning_effort", None)
    if effort_override is None:
        reasoning_effort = main_cfg.reasoning_effort
    else:
        reasoning_effort = effort_override or None
    extra_body = dict(main_cfg.extra_body)
    if main_cfg.api_style == "chat":
        if reasoning_effort:
            extra_body["reasoning_effort"] = reasoning_effort
        else:
            extra_body.pop("reasoning_effort", None)
    return replace(
        main_cfg,
        model=model,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        max_image_messages=0,
        image_evict_batch=1,
        reasoning_history="none",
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


def _already_done(episode_dir: Path) -> bool:
    """Whether an episode has a usable result; one that ended in an infrastructure failure is cleared for a rerun."""
    result_file = episode_dir / "result.json"
    if not result_file.exists():
        return False
    try:
        end_reason = json.loads(result_file.read_text()).get("end_reason")
    except (OSError, ValueError):
        end_reason = "error"
    if end_reason not in INFRA_END_REASONS:
        return True
    logger.info("rerun %s (previous run ended with %s)", episode_dir, end_reason)
    shutil.rmtree(episode_dir)
    return False


def add_vla_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared hierarchical policy options."""
    from loongforge.embodied.agent.vla.executor import DEFAULT_REPLAN_EVERY

    parser.add_argument("--vla-endpoint", help="eval WebSocket endpoint (ws://host:port or host:port)")
    parser.add_argument("--vla-type", default="pi05", help="joint-space eval policy model type")
    parser.add_argument("--replan-every", type=int, default=DEFAULT_REPLAN_EVERY, help="native steps per VLA chunk")


def build_parser() -> argparse.ArgumentParser:
    """CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=sorted([*PLANNERS, PROGRAM_MODE]), default="pose")
    add_vla_arguments(parser)
    parser.add_argument(
        "--sam3-endpoint", default=None,
        help="SAM3 HTTP segmentation endpoint (e.g. http://127.0.0.1:8791) to expose the read-only locate tool",
    )
    parser.add_argument("--program", default=None, help="task program file (required by --mode program)")
    parser.add_argument("--program-timeout", type=float, default=600.0, help="wall-clock seconds per program episode")
    parser.add_argument(
        "--max-asks",
        type=int,
        default=0,
        help="program mode: questions per episode the program may put to the model (api.ask); 0 disables",
    )
    parser.add_argument(
        "--max-help",
        type=int,
        default=0,
        help="program mode: model calls per episode shared by api.ask and api.assist (hand-overs); 0 disables api.assist",
    )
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
    parser.add_argument(
        "--image-evict-batch",
        type=int,
        default=1,
        help="batch size for monotonic watermark image eviction (1: sliding window; >1 preserves KV prefix between batches)",
    )
    parser.add_argument(
        "--reasoning-history",
        choices=("all", "current_turn", "none"),
        default="all",
        help="which assistant turns replay reasoning_content (default: all)",
    )
    parser.add_argument(
        "--image-jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality used when encoding cached camera frames for the LLM (default: 95)",
    )
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--reasoning-effort", default=None, help="sent as reasoning.effort or extra_body.reasoning_effort")
    parser.add_argument(
        "--stream", action="store_true", help="stream chat completions (for gateways that drop slow idle requests)"
    )
    parser.add_argument(
        "--allow-model-substitution",
        action="store_true",
        help="accept replies whose `model` field names another model than the one requested (default: refuse them)",
    )
    parser.add_argument(
        "--substitution-wait",
        type=float,
        default=0.0,
        help="seconds to keep re-asking when the endpoint answers with another model, before giving the call up",
    )
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--env-seed", type=int, default=7)
    parser.add_argument("--robodojo-root", default=None, help="path to RoboDojo checkout (or $ROBODOJO_ROOT)")
    parser.add_argument("--robodojo-cfg", default="arx_x5", help="RoboDojo env_cfg name (default arx_x5)")
    parser.add_argument("--device-id", type=int, default=0, help="GPU device id for RoboDojo Isaac Sim")
    parser.add_argument("--depth", action="store_true", help="enable metric depth & pixel_to_world on RoboDojo")
    parser.add_argument(
        "--enable-goal-spec",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="run an isolated Turn-(-1) initial-frame visual goal anchor before turn 0 (pose/hier modes)",
    )
    parser.add_argument(
        "--goal-spec-cameras",
        choices=GOAL_SPEC_CAMERAS_MODES,
        default="all",
        help="cameras passed to Turn-(-1) Goal Step (all: all initial views; head: overview camera only)",
    )
    parser.add_argument(
        "--goal-spec-model",
        default=None,
        help="optional model override for Turn-(-1) Goal Step (defaults to --model)",
    )
    parser.add_argument(
        "--goal-spec-max-tokens",
        type=int,
        default=None,
        help="optional max_tokens override for Turn-(-1) Goal Step (defaults to --max-tokens)",
    )
    parser.add_argument(
        "--goal-spec-reasoning-effort",
        default=None,
        help="optional reasoning_effort override for Turn-(-1) Goal Step (defaults to --reasoning-effort)",
    )
    parser.add_argument("--no-random", action="store_true", help="exclude *_random variants when expanding RoboDojo suites")
    parser.add_argument(
        "--record-sys1",
        action="store_true",
        help="record 25 Hz native Sys1 step trajectories (steps.parquet + camera MP4s) under sys1/",
    )
    return parser


def main(argv=None) -> None:
    """Run every (task, episode) pair serially."""
    parser = build_parser()
    args = parser.parse_args(argv)
    segmenter = None
    if args.sam3_endpoint and args.mode in ("pose", "hier", PROGRAM_MODE):
        segmenter = SegmenterClient(args.sam3_endpoint)
        if args.mode in ("pose", "hier") and not segmenter.healthy():
            raise SystemExit(f"error: SAM3 service unreachable at {segmenter.endpoint}")
    policy = None
    planner_options = {}
    if args.mode == "hier":
        from loongforge.embodied.agent.toolsets.hier import HierBimanualToolset
        from loongforge.embodied.agent.vla import VLAPolicyClient

        if args.embodiment != "robodojo":
            parser.error("--mode hier requires --embodiment robodojo")
        if not args.vla_endpoint or args.replan_every < 1:
            parser.error("--mode hier requires --vla-endpoint and a positive --replan-every")
        policy = VLAPolicyClient(args.vla_endpoint, args.vla_type)
        planner_options = {
            "vla_policies": policy,
            "toolset_factory": partial(HierBimanualToolset, replan_every=args.replan_every),
        }
    if args.mode in ("pose", "hier"):
        if segmenter is not None:
            planner_options["segmenter"] = segmenter
    elif getattr(args, "enable_goal_spec", False):
        parser.error("--enable-goal-spec requires --mode pose or --mode hier")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    program_planner = None
    if args.mode == PROGRAM_MODE:
        if not args.program:
            raise SystemExit("error: --mode program requires --program <file>")
        from loongforge.embodied.agent.planners.program import ProgramPlanner

        ask_config = None
        if args.max_asks > 0 or args.max_help > 0:
            # the model the program calls at run time (questions and hand-overs), streamed
            ask_config = resolve_llm_config(args)
            ask_config.stream = True
            # a hand-over lost to a busy gateway costs the whole episode a rerun: outlast overload bursts
            ask_config.max_retries = max(ask_config.max_retries, 12)
        program_planner = ProgramPlanner(
            args.program, timeout_s=args.program_timeout, ask_config=ask_config, max_asks=args.max_asks,
            max_help=args.max_help, segmenter=segmenter,
        )  # fmt: skip
    llm_cfg = None if program_planner else resolve_llm_config(args)
    goal_spec_cfg = (
        resolve_goal_spec_llm_config(args, llm_cfg)
        if (llm_cfg is not None and getattr(args, "enable_goal_spec", False))
        else None
    )
    specs = resolve_specs(args)
    embodiment = build_embodiment(args)
    try:
        for spec in specs:
            episode_dir = out / spec.tag
            if _already_done(episode_dir):
                logger.info("skip %s (done)", spec.tag)
                continue
            recorder = Recorder(episode_dir, record_sys1=args.record_sys1)
            llm = None if program_planner else LLMClient(llm_cfg)
            ep_planner_options = dict(planner_options)
            if goal_spec_cfg is not None:
                ep_planner_options["goal_spec"] = GoalSpecifier(
                    LLMClient(goal_spec_cfg),
                    cameras=args.goal_spec_cameras,
                )
            planner = program_planner or PLANNERS[args.mode](llm, max_turns=args.max_turns, **ep_planner_options)
            try:
                result = planner.run(embodiment, spec, recorder)
            except Exception as exc:  # keep the batch going; the episode records the failure
                logger.exception("episode %s failed", spec.tag)
                result = EpisodeResult(
                    spec, False, "error", 0, llm.usage.calls if llm else 0, error=f"{type(exc).__name__}: {exc}"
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
        try:
            embodiment.close()
        finally:
            if policy is not None:
                policy.close()


if __name__ == "__main__":
    main()
