# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Episode-level self-triage and one-way reasoning-effort escalation.

Before the main episode loop starts, runs one isolated 1-shot triage call
(outside the main message history so the episode Prefix KV-Cache stays clean)
to choose both:
  1. ``tier`` / ``reasoning_effort`` locked for the episode, and
  2. ``start_mode`` (``vla_first`` | ``vla_probe`` | ``direct_eef``).

During execution, an optional one-way escalation hook upgrades the active
effort tier to ``high`` at most once if a low/medium episode hits an anomaly
or switches from VLA delegation to geometric takeover.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from loongforge.embodied.agent.core.types import Obs
from loongforge.embodied.agent.planners.llm import LLMClient, image_part, text_part

logger = logging.getLogger(__name__)

VALID_TIERS = ("low", "medium", "high")
VALID_START_MODES = ("vla_first", "vla_probe", "direct_eef")

_DEFAULT_POLICY_PROFILES: Dict[str, str] = {
    "pi05": (
        "Policy `pi05` (single-frame reactive visuomotor VLA): "
        "Reliable on standard in-distribution visible manipulation where remaining work is unambiguous from the "
        "current frame alone (grasping, placing, stacking, pouring, folding, packing, basic visual sorting, insertion). "
        "Temporal memory: NONE — cannot recall occluded/hidden past state, ended demonstrations, exact action/press "
        "counts, or staged multi-move / staging-spot / button-confirmation protocols. "
        "Spatial & geometric limits: weak on tight-tolerance 2D planar pushing/rotation alignment to an arbitrary "
        "target silhouette or orientation. "
        "Language & symbolic reasoning: CLOSED-SET / NARROW — weak on math equations, digits/symbols, strategy games, "
        "and arbitrary open-vocabulary or cross-mapped language pairings (novel object-to-container or source-to-target rules)."
    ),
    "vpp2": (
        "Policy `vpp2` (video-conditioned world action model, called in segmented chunks): "
        "Strong on dexterous grasping, precision assembly/insertion, multi-step visible manipulation, and standard "
        "in-distribution visual sorting whenever remaining work is directly unambiguous from the current frame. "
        "Temporal memory under segmented `vla_act` calls: VERY SHORT / REACTIVE ONLY — tracks continuous motion inside "
        "an active chunk, NOT ended demonstrations, occluded/hidden past state, exact press counts, or staged "
        "multi-move / staging-spot / button-confirmation protocols. "
        "Spatial & geometric limits: weak on tight-tolerance 2D planar pushing/rotation alignment to an arbitrary "
        "target silhouette or swapped orientation. "
        "Language & symbolic reasoning: CLOSED-SET / NARROW — weak on math equations, digits/symbols, strategy games, "
        "and arbitrary open-vocabulary or cross-mapped language pairings (novel object-to-container or source-to-target rules)."
    ),
    "xvla": (
        "Policy `xvla` (single-frame end-effector visuomotor VLA): "
        "Handles standard in-distribution visible grasping, placing, stacking, and basic assembly when remaining work "
        "is unambiguous from the current frame. "
        "Temporal memory: NONE — cannot track occluded state, ended demonstrations, exact counts, or staged multi-move "
        "protocols. "
        "Spatial & symbolic limits: weak on tight planar pushing/silhouette alignment, math/digits/symbols, strategy "
        "games, and arbitrary open-vocabulary or cross-mapped language rules."
    ),
    "fastwam": (
        "Policy `fastwam` (lightweight video world action model, called in segmented chunks): "
        "Limited to simple familiar visible pick/place/manipulation; narrow generalization and lower contact precision. "
        "Temporal memory under segmented `vla_act` calls: VERY SHORT / REACTIVE ONLY (no occluded state, ended "
        "demonstrations, exact counts, or staged protocols). "
        "Language & symbolic reasoning: CLOSED-SET / NARROW — weak on tight planar alignment, math/digits/symbols, "
        "strategy games, and arbitrary open-vocabulary mappings."
    ),
}

_GENERIC_POLICY_PROFILE = (
    "Policy `{name}` (visuomotor VLA): "
    "Handles closed-loop visible manipulation within its fixed training distribution. "
    "Assume NO cross-chunk temporal/occluded memory, weak tight planar silhouette alignment, and CLOSED-SET / NARROW "
    "symbolic or open-vocabulary language reasoning unless explicitly stated otherwise."
)

_TRIAGE_SYSTEM_PROMPT_HIER = """You are the Episode Triage planner for a hierarchical bimanual robot (Sys2 VLM + Sys1 VLA).
Before an episode starts, inspect the task instruction and initial camera image, and select BOTH:

1. `effort` — the Sys2 reasoning_effort tier locked for this episode (judge by Sys2's cognitive burden, NOT how many steps Sys1 will take):
   - "low": Standard in-distribution visible manipulation where Sys1 can execute directly and Sys2 mainly monitors visual completion (even across repeated pick/place/stack/fold/sort steps, as long as remaining work is directly visible).
   - "medium": Tight-tolerance precision alignment/insertion, delicate contact/tool control, or uncertain open-vocabulary probe episodes where Sys2 may need careful spatial checks or geometric recovery.
   - "high": Heavy Sys2 cognitive/spatial reasoning required — occluded/hidden memory, ended-demonstration replay, staged multi-move or confirmation-button protocols, tight planar pushing/rotation alignment to a target outline, reading digits/equations/symbols, exact counting, game strategy, arbitrary cross-mapped language rules, or any `direct_eef` episode requiring multi-step geometric planning.

2. `start_mode` — how Sys2 starts Turn 0:
   - "vla_first": Default for standard in-distribution visible physical manipulation within Sys1's declared capabilities (delegate directly to `vla_act`; do NOT downgrade standard visible sorting/stacking/assembly to `vla_probe`).
   - "vla_probe": ONLY for open-world / free-form language tasks (novel object attributes, novel category-to-container mappings, or arbitrary cross-mapped pairings) where Sys1 might or might not understand the instruction — run one exploratory `vla_act(max_steps=80)` probe to verify progress before committing or taking over.
   - "direct_eef": Whenever the core bottleneck exceeds Sys1's declared capabilities at Turn 0 — occluded/hidden state memory, ended-demonstration replay, staged multi-move / staging-spot / button-confirmation protocols, tight 2D planar pushing/silhouette alignment, reading digits/equations/symbols, exact counting, game strategy, or explicit symbolic target selection — start directly with Sys2 (`locate` + `move_eef`).

Mounted Sys1 capability profile(s):
{profiles}

Respond with ONLY one compact JSON object (no markdown fences):
{{"effort": "low"|"medium"|"high", "start_mode": "vla_first"|"vla_probe"|"direct_eef", "reason": "<under 25 words>"}}"""

_TRIAGE_SYSTEM_PROMPT_POSE = """You are the Episode Triage planner for a bimanual pose-controlled robot.
Before an episode starts, inspect the task instruction and initial camera image, and select `effort` (the reasoning_effort tier locked for this episode):
- "low": Simple single-object grasp/place or straightforward visible motion.
- "medium": Multi-step manipulation or precision geometric alignment requiring spatial checks.
- "high": Occluded/hidden memory, reading numbers/equations/symbols, exact counting, game strategy, or complex multi-target reasoning.

Respond with ONLY one compact JSON object (no markdown fences):
{{"effort": "low"|"medium"|"high", "start_mode": "direct_eef", "reason": "<under 25 words>"}}"""


def policy_capability_profile(model_type: str, custom_profile: Optional[str] = None) -> str:
    """Return an objective, task-agnostic capability summary for a mounted VLA policy."""
    if custom_profile and custom_profile.strip():
        return custom_profile.strip()
    key = (model_type or "").strip().lower()
    return _DEFAULT_POLICY_PROFILES.get(key, _GENERIC_POLICY_PROFILE.format(name=model_type or "vla"))


def format_policy_profiles(policies: Mapping[str, Any]) -> str:
    """Format capability profiles for all policies configured in a hierarchical toolset."""
    lines: List[str] = []
    for name, client in policies.items():
        mtype = getattr(client, "model_type", name)
        custom = getattr(client, "capability_profile", None)
        lines.append(f"- {policy_capability_profile(mtype, custom)}")
    return "\n".join(lines)


@dataclass
class EpisodeTriageDecision:
    """Result of the pre-episode 1-shot triage step."""

    tier: str
    reasoning_effort: str
    start_mode: str
    reason: str
    triage_seconds: float = 0.0
    triage_prompt_tokens: int = 0
    triage_completion_tokens: int = 0
    fallback: bool = False
    escalations: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _extract_json_object(raw: str) -> Optional[Dict[str, Any]]:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _select_triage_camera(obs: Obs) -> Optional[tuple[str, Any]]:
    if not obs.cameras:
        return None
    for preferred in ("cam_head", "head", "agentview"):
        if preferred in obs.cameras:
            return preferred, obs.cameras[preferred]
    first_key = next(iter(obs.cameras))
    return first_key, obs.cameras[first_key]


class EpisodeTriagePolicy:
    """Pluggable pre-episode triage + one-way anomaly escalation policy."""

    def __init__(
        self,
        *,
        triage_effort: str = "low",
        low_effort: str = "low",
        medium_effort: str = "medium",
        high_effort: str = "",
        triage_max_tokens: int = 2048,
        escalate_on_anomaly: bool = True,
        default_tier: str = "medium",
    ) -> None:
        if default_tier not in VALID_TIERS:
            raise ValueError(f"default_tier must be one of {VALID_TIERS}, got {default_tier!r}")
        self.triage_effort = triage_effort
        self._effort_map: Dict[str, str] = {
            "low": low_effort,
            "medium": medium_effort,
            "high": high_effort,
        }
        self.triage_max_tokens = max(256, int(triage_max_tokens))
        self.escalate_on_anomaly = bool(escalate_on_anomaly)
        self.default_tier = default_tier

    def effort_for_tier(self, tier: str) -> str:
        """Map a semantic difficulty tier (low/medium/high) to the concrete API reasoning_effort."""
        return self._effort_map.get(tier, self._effort_map[self.default_tier])

    def run_triage(
        self,
        llm: LLMClient,
        obs: Obs,
        *,
        policies: Optional[Mapping[str, Any]] = None,
    ) -> EpisodeTriageDecision:
        """Run one isolated 1-shot classification on the initial observation."""
        has_vla = bool(policies)
        if has_vla:
            sys_prompt = _TRIAGE_SYSTEM_PROMPT_HIER.format(profiles=format_policy_profiles(policies or {}))
        else:
            sys_prompt = _TRIAGE_SYSTEM_PROMPT_POSE

        user_parts: List[Dict[str, Any]] = [
            text_part(
                f"Task instruction: {(obs.instruction or '').strip()}\n"
                "Output one compact JSON object with effort, start_mode, and reason."
            )
        ]
        cam = _select_triage_camera(obs)
        if cam is not None:
            cam_name, frame = cam
            user_parts.append(text_part(f"[{cam_name}]"))
            user_parts.append(image_part(frame.rgb, f"triage:{cam_name}"))

        triage_messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_parts},
        ]

        prompt_before = int(getattr(llm.usage, "prompt_tokens", 0))
        comp_before = int(getattr(llm.usage, "completion_tokens", 0))
        started = time.perf_counter()

        parsed: Optional[Dict[str, Any]] = None
        fallback_reason = ""
        api_style = getattr(getattr(llm, "config", None), "api_style", "chat")
        triage_temp = None if api_style == "responses" else 0.0
        try:
            reply = llm.chat(
                triage_messages,
                tools=None,
                reasoning_effort=self.triage_effort,
                max_tokens=self.triage_max_tokens,
                temperature=triage_temp,
            )
            parsed = _extract_json_object(reply.get("content") or "")
            if parsed is None and self.triage_effort != "none" and api_style != "responses":
                # Some chat-style reasoning models exhaust max_tokens inside CoT and emit empty content;
                # best-effort retry once with thinking disabled so triage stays fast and reliable.
                try:
                    retry_reply = llm.chat(
                        triage_messages,
                        tools=None,
                        reasoning_effort="none",
                        max_tokens=512,
                        temperature=triage_temp,
                    )
                    parsed = _extract_json_object(retry_reply.get("content") or "")
                except Exception as retry_exc:
                    logger.debug("triage non-thinking retry failed (%s)", retry_exc)
            if parsed is None:
                fallback_reason = "unparseable_triage_json"
        except Exception as exc:
            logger.warning("episode triage failed (%s); falling back to default tier", exc)
            fallback_reason = f"triage_error:{type(exc).__name__}"

        elapsed = round(time.perf_counter() - started, 3)
        prompt_delta = int(getattr(llm.usage, "prompt_tokens", 0)) - prompt_before
        comp_delta = int(getattr(llm.usage, "completion_tokens", 0)) - comp_before

        default_mode = "vla_first" if has_vla else "direct_eef"
        if parsed is None:
            return EpisodeTriageDecision(
                tier=self.default_tier,
                reasoning_effort=self.effort_for_tier(self.default_tier),
                start_mode=default_mode,
                reason=fallback_reason or "fallback",
                triage_seconds=elapsed,
                triage_prompt_tokens=prompt_delta,
                triage_completion_tokens=comp_delta,
                fallback=True,
            )

        raw_tier = str(parsed.get("effort") or "").strip().lower()
        tier = raw_tier if raw_tier in VALID_TIERS else self.default_tier

        raw_mode = str(parsed.get("start_mode") or "").strip().lower()
        if not has_vla:
            start_mode = "direct_eef"
        else:
            start_mode = raw_mode if raw_mode in VALID_START_MODES else default_mode

        reason = str(parsed.get("reason") or "").strip()[:240]
        return EpisodeTriageDecision(
            tier=tier,
            reasoning_effort=self.effort_for_tier(tier),
            start_mode=start_mode,
            reason=reason,
            triage_seconds=elapsed,
            triage_prompt_tokens=prompt_delta,
            triage_completion_tokens=comp_delta,
            fallback=(raw_tier not in VALID_TIERS) or (has_vla and raw_mode not in VALID_START_MODES),
        )

    @staticmethod
    def format_initial_guidance(
        decision: EpisodeTriageDecision,
        *,
        has_vla: bool = True,
        has_locate: bool = True,
    ) -> str:
        """Concise turn-0 routing directive attached only when overriding the default vla_first path."""
        if not has_vla:
            return ""
        if decision.start_mode == "vla_probe":
            return (
                "Turn-0 routing: start with one exploratory vla_act(max_steps=80) probe "
                "and commit or switch to move_eef based on visual progress."
            )
        if decision.start_mode == "direct_eef":
            tools_phrase = "locate and move_eef" if has_locate else "move_eef"
            return (
                f"Routing for this episode: use {tools_phrase} throughout; "
                "do not delegate to vla_act."
            )
        return ""

    def should_escalate(
        self,
        current_tier: str,
        start_mode: str,
        tool_name: str,
        result_data: Mapping[str, Any],
    ) -> Optional[str]:
        """Return an escalation trigger label if the episode should one-way upgrade to ``high``."""
        if not self.escalate_on_anomaly or current_tier == "high":
            return None
        outcome = str(result_data.get("outcome") or "").strip().lower()
        if tool_name == "vla_act":
            if outcome in ("contact_stall", "no_progress", "policy_error"):
                return f"vla_{outcome}"
            return None
        if tool_name in ("move_eef", "locate"):
            if current_tier in ("low", "medium") and start_mode != "direct_eef":
                return "geometric_takeover"
            if tool_name == "move_eef" and (
                "error" in result_data or outcome in ("refused", "localization_failed")
            ):
                return f"move_eef_{outcome or 'error'}"
            if tool_name == "locate" and result_data.get("found") is False:
                return "locate_empty"
        return None
